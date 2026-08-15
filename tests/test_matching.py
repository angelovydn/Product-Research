import socket
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from product_research.matching import (
    MatchFeature,
    MatchingPolicy,
    SignalStatus,
    select_candidates,
)
from product_research.models import (
    CandidateListing,
    EvidenceRef,
    EvidenceSourceKind,
    ProductQuery,
    ReasonCode,
    VisitDecision,
)
from product_research.persistence import AuditStore

OBSERVED_AT = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)


def target_query() -> ProductQuery:
    return ProductQuery(
        raw_query="Lenovo ThinkPad T14 Gen 2, 16 GB RAM, 512 GB SSD",
        brand="Lenovo",
        family="ThinkPad T14",
        model="T14",
        generation="Gen 2",
        ram_gb=16,
        storage_gb=512,
    )


def candidate(title: str, identity: str) -> CandidateListing:
    url = f"https://shop.example/{identity}"
    return CandidateListing(
        source="fixture-shop",
        url=url,
        listing_title=title,
        parent_evidence=(
            EvidenceRef(
                id=f"ev-{identity}",
                page_url="https://shop.example/thinkpads",
                source_kind=EvidenceSourceKind.LISTING_CARD,
                selector_or_path=f"article#{identity} h3",
                raw_text=title,
                normalized_text=title,
                visible=True,
            ),
        ),
    )


def signal(result, feature: MatchFeature):
    return next(item for item in result.ranked[0].signals if item.feature is feature)


@pytest.mark.parametrize("generation", ["Gen 2", "Gen2", "G2", "g2"])
def test_common_generation_capacity_and_case_forms_normalize(generation: str) -> None:
    listing = candidate(
        f"LENOVO thinkpad T14 {generation} 16GB RAM 512 GB SSD",
        "normalized",
    )

    result = select_candidates(target_query(), (listing,))

    assert result.ranked[0].score == 1.0
    assert all(item.status is SignalStatus.EXACT for item in result.ranked[0].signals)
    assert signal(result, MatchFeature.RAM).candidate_value == "16"
    assert signal(result, MatchFeature.STORAGE).candidate_value == "512"


@pytest.mark.parametrize(
    ("model", "expected_status"),
    [
        ("T14", SignalStatus.EXACT),
        ("T14s", SignalStatus.RELATED),
        ("T480", SignalStatus.CONFLICT),
        ("L14", SignalStatus.CONFLICT),
    ],
)
def test_model_identity_uses_token_boundaries(model: str, expected_status: SignalStatus) -> None:
    listing = candidate(
        f"Lenovo ThinkPad {model} Gen 2 16GB RAM 512GB SSD",
        model.lower(),
    )

    result = select_candidates(target_query(), (listing,))

    assert signal(result, MatchFeature.MODEL).status is expected_status


def test_missing_generation_scores_above_explicit_generation_conflict() -> None:
    missing = candidate("Lenovo ThinkPad T14 16GB RAM 512GB SSD", "missing-generation")
    conflicting = candidate(
        "Lenovo ThinkPad T14 Gen 1 16GB RAM 512GB SSD",
        "wrong-generation",
    )

    missing_result = select_candidates(target_query(), (missing,))
    conflict_result = select_candidates(target_query(), (conflicting,))

    missing_signal = signal(missing_result, MatchFeature.GENERATION)
    conflict_signal = signal(conflict_result, MatchFeature.GENERATION)
    assert missing_signal.status is SignalStatus.MISSING
    assert missing_signal.contribution == 0.08
    assert conflict_signal.status is SignalStatus.CONFLICT
    assert conflict_signal.contribution == 0.0
    assert missing_result.ranked[0].score > conflict_result.ranked[0].score


def test_missing_storage_scores_above_explicit_storage_conflict() -> None:
    missing = candidate("Lenovo ThinkPad T14 Gen 2 16GB RAM", "missing-storage")
    conflicting = candidate(
        "Lenovo ThinkPad T14 Gen 2 16GB RAM 256GB SSD",
        "wrong-storage",
    )

    missing_result = select_candidates(target_query(), (missing,))
    conflict_result = select_candidates(target_query(), (conflicting,))

    assert signal(missing_result, MatchFeature.STORAGE).status is SignalStatus.MISSING
    assert signal(missing_result, MatchFeature.STORAGE).contribution == 0.05
    assert signal(conflict_result, MatchFeature.STORAGE).status is SignalStatus.CONFLICT
    assert signal(conflict_result, MatchFeature.STORAGE).contribution == 0.0
    assert missing_result.ranked[0].score > conflict_result.ranked[0].score


def ranking_fixture() -> tuple[CandidateListing, ...]:
    return (
        candidate("Lenovo ThinkPad T14 Gen 2 16GB RAM 512GB SSD", "exact"),
        candidate("Lenovo ThinkPad T14 16GB RAM 512GB SSD", "missing-generation"),
        candidate("Lenovo ThinkPad T14 Gen 1 16GB RAM 512GB SSD", "older-t14"),
        candidate("Lenovo ThinkPad T14s Gen 2 16GB RAM 512GB SSD", "t14s"),
        candidate("Lenovo ThinkPad L14 Gen 2 16GB RAM 512GB SSD", "l14"),
        candidate("Lenovo ThinkPad T480 Gen 2 16GB RAM 512GB SSD", "t480"),
        candidate("Dell Latitude 7420 16GB RAM 512GB SSD", "latitude"),
    )


def test_identity_first_ranking_and_default_visit_budget_are_deterministic() -> None:
    result = select_candidates(target_query(), ranking_fixture())

    assert [item.candidate.url.rsplit("/", maxsplit=1)[-1] for item in result.ranked] == [
        "exact",
        "missing-generation",
        "older-t14",
        "t14s",
        "l14",
        "t480",
        "latitude",
    ]
    assert [item.score for item in result.ranked] == [1.0, 0.88, 0.8, 0.79, 0.65, 0.65, 0.33]
    assert [item.candidate.visit_decision for item in result.ranked] == [
        VisitDecision.VISIT,
        VisitDecision.VISIT,
        VisitDecision.VISIT,
        VisitDecision.REJECT,
        VisitDecision.REJECT,
        VisitDecision.REJECT,
        VisitDecision.REJECT,
    ]
    assert result.ranked[3].candidate.visit_reasons == (
        ReasonCode.SIMILARITY_THRESHOLD_MET,
        ReasonCode.VISIT_BUDGET_EXCEEDED,
    )
    assert result.ranked[4].candidate.visit_reasons == (
        ReasonCode.MODEL_MISMATCH,
        ReasonCode.SIMILARITY_BELOW_THRESHOLD,
    )


def test_threshold_and_zero_visit_budget_remain_configurable() -> None:
    policy = MatchingPolicy(minimum_similarity=0.95, maximum_visits=0)
    result = select_candidates(target_query(), ranking_fixture()[:2], policy=policy)

    assert result.ranked[0].candidate.visit_decision is VisitDecision.REJECT
    assert ReasonCode.VISIT_BUDGET_EXCEEDED in result.ranked[0].candidate.visit_reasons
    assert result.ranked[1].candidate.visit_reasons == (ReasonCode.SIMILARITY_BELOW_THRESHOLD,)


def test_equal_scores_preserve_discovery_order() -> None:
    first = candidate("Lenovo ThinkPad T14 Gen 2 16GB RAM 512GB SSD", "first")
    second = candidate("Lenovo ThinkPad T14 Gen 2 16GB RAM 512GB SSD", "second")
    result = select_candidates(
        target_query(),
        (first, second),
        policy=MatchingPolicy(maximum_visits=1),
    )

    assert [item.discovery_index for item in result.ranked] == [0, 1]
    assert result.ranked[0].candidate.visit_decision is VisitDecision.VISIT
    assert result.ranked[1].candidate.visit_decision is VisitDecision.REJECT
    assert ReasonCode.VISIT_BUDGET_EXCEEDED in result.ranked[1].candidate.visit_reasons


def test_evaluation_preserves_originals_evidence_and_immutability() -> None:
    original = candidate("Lenovo ThinkPad T14 Gen 2 16GB RAM 512GB SSD", "immutable")
    result = select_candidates(target_query(), (original,))
    evaluated = result.ranked[0].candidate

    assert original.visit_decision is VisitDecision.NOT_EVALUATED
    assert original.similarity_score is None
    assert evaluated is not original
    assert evaluated.parent_evidence == original.parent_evidence
    assert evaluated.url == original.url
    assert 0.0 <= result.ranked[0].score <= 1.0
    assert evaluated.visit_decision in {VisitDecision.VISIT, VisitDecision.REJECT}
    assert evaluated.visit_reasons
    with pytest.raises(FrozenInstanceError):
        evaluated.similarity_score = 0.0  # type: ignore[misc]


def test_selection_uses_only_in_memory_models(monkeypatch) -> None:
    def reject_network(*args, **kwargs):
        raise AssertionError(f"unexpected network access: {args!r} {kwargs!r}")

    monkeypatch.setattr(socket, "getaddrinfo", reject_network)
    result = select_candidates(target_query(), ranking_fixture())

    assert result.ranked


def test_visit_and_reject_decisions_round_trip_through_existing_store(tmp_path) -> None:
    result = select_candidates(target_query(), ranking_fixture()[:5])

    with AuditStore(tmp_path / "audit.sqlite3") as store:
        run_id = store.create_run(target_query(), OBSERVED_AT, run_id="run-ranked")
        page_ids = tuple(
            store.record_candidate(run_id, item.candidate, OBSERVED_AT) for item in result.ranked
        )
        loaded = tuple(store.load_candidate(page_id).candidate for page_id in page_ids)

    assert loaded == result.candidates
    assert any(item.visit_decision is VisitDecision.VISIT for item in loaded)
    assert any(item.visit_decision is VisitDecision.REJECT for item in loaded)
