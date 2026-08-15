from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from product_research.models import (
    CandidateListing,
    DecisionStatus,
    EvidenceRef,
    EvidenceSourceKind,
    FieldCandidate,
    FieldDecision,
    Money,
    ProductField,
    ProductQuery,
    ProductRecord,
    ReasonCode,
    VisitDecision,
)


def listing_evidence() -> EvidenceRef:
    return EvidenceRef(
        id="ev-listing-title",
        page_url="https://shop.example/search?q=thinkpad",
        source_kind=EvidenceSourceKind.LISTING_CARD,
        selector_or_path="article.result h2",
        raw_text="Lenovo ThinkPad T14 Gen 2",
        normalized_text="Lenovo ThinkPad T14 Gen 2",
        visible=True,
    )


def test_core_models_capture_a_valid_product_decision() -> None:
    query = ProductQuery(
        raw_query="Lenovo ThinkPad T14 Gen 2, 16 GB RAM, 512 GB SSD",
        brand="Lenovo",
        family="ThinkPad T14",
        model="T14",
        generation="Gen 2",
        ram_gb=16,
        storage_gb=512,
        condition_preferences=("refurbished", "used"),
    )
    price = Money(amount=Decimal("599.99"), currency="gbp")
    candidate = CandidateListing(
        source="example-shop",
        url="https://shop.example/products/t14-gen-2",
        listing_title="Lenovo ThinkPad T14 Gen 2",
        listing_price=price,
        listing_condition="Refurbished",
        listing_specs={"RAM": "16 GB", "Storage": "512 GB SSD"},
        similarity_score=0.95,
        visit_decision=VisitDecision.VISIT,
        visit_reasons=(ReasonCode.SIMILARITY_THRESHOLD_MET,),
        parent_evidence=(listing_evidence(),),
    )

    assert query.ram_gb == 16
    assert price.currency == "GBP"
    assert candidate.visit_decision is VisitDecision.VISIT
    assert candidate.listing_specs["RAM"] == "16 GB"

    with pytest.raises(TypeError):
        candidate.listing_specs["RAM"] = "8 GB"  # type: ignore[index]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"amount": Decimal("NaN"), "currency": "GBP"}, ValueError),
        ({"amount": Decimal("-0.01"), "currency": "GBP"}, ValueError),
        ({"amount": 19.99, "currency": "GBP"}, TypeError),
        ({"amount": Decimal("19.99"), "currency": "£"}, ValueError),
    ],
)
def test_money_rejects_malformed_values(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        Money(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"raw_query": "   "},
        {"raw_query": "ThinkPad", "ram_gb": 0},
        {"raw_query": "ThinkPad", "storage_gb": True},
        {"raw_query": "ThinkPad", "condition_preferences": ("",)},
        {"raw_query": "ThinkPad", "condition_preferences": ["used"]},
    ],
)
def test_product_query_rejects_malformed_values(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        ProductQuery(**kwargs)  # type: ignore[arg-type]


def test_evidence_visibility_must_match_its_provenance_kind() -> None:
    with pytest.raises(ValueError, match="visible must agree"):
        EvidenceRef(
            id="ev-hidden-price",
            page_url="https://shop.example/products/t14",
            source_kind=EvidenceSourceKind.HIDDEN_DOM,
            selector_or_path="[hidden] .price",
            raw_text="£1",
            normalized_text="£1",
            visible=True,
        )


def test_evidence_rejects_non_web_page_urls_and_string_enum_values() -> None:
    with pytest.raises(ValueError, match="absolute HTTP"):
        EvidenceRef(
            id="ev-file",
            page_url="file:///etc/passwd",
            source_kind=EvidenceSourceKind.VISIBLE_DOM,
            selector_or_path="body",
            raw_text="data",
            normalized_text="data",
            visible=True,
        )

    with pytest.raises(TypeError, match="source_kind"):
        EvidenceRef(
            id="ev-string-kind",
            page_url="https://shop.example/product",
            source_kind="visible_dom",  # type: ignore[arg-type]
            selector_or_path="body",
            raw_text="data",
            normalized_text="data",
            visible=True,
        )


def test_candidate_decision_state_is_consistent() -> None:
    base = {
        "source": "example-shop",
        "url": "https://shop.example/products/t14",
        "listing_title": "ThinkPad T14",
        "parent_evidence": (listing_evidence(),),
    }

    with pytest.raises(ValueError, match="must have a similarity_score"):
        CandidateListing(
            **base,
            visit_decision=VisitDecision.VISIT,
            visit_reasons=(ReasonCode.SIMILARITY_THRESHOLD_MET,),
        )

    with pytest.raises(ValueError, match="unevaluated candidate"):
        CandidateListing(**base, similarity_score=0.8)

    with pytest.raises(ValueError, match="listing-card evidence"):
        CandidateListing(
            **{
                **base,
                "parent_evidence": (
                    EvidenceRef(
                        id="ev-detail",
                        page_url="https://shop.example/products/t14",
                        source_kind=EvidenceSourceKind.VISIBLE_DOM,
                        selector_or_path="h1",
                        raw_text="ThinkPad T14",
                        normalized_text="ThinkPad T14",
                        visible=True,
                    ),
                ),
            }
        )


def test_field_candidate_requires_the_normalized_type_and_evidence() -> None:
    with pytest.raises(TypeError, match="value must be int"):
        FieldCandidate(
            field_name=ProductField.RAM_GB,
            value="16",
            evidence_ids=("ev-ram",),
        )

    with pytest.raises(ValueError, match="at least one"):
        FieldCandidate(field_name=ProductField.TITLE, value="ThinkPad T14", evidence_ids=())


def test_field_decision_accepts_only_a_supported_candidate_value() -> None:
    candidate = FieldCandidate(
        field_name=ProductField.RAM_GB,
        value=16,
        evidence_ids=("ev-visible-ram",),
    )
    decision = FieldDecision(
        field_name=ProductField.RAM_GB,
        candidate_values=(candidate,),
        accepted_value=16,
        confidence=0.9,
        status=DecisionStatus.ACCEPTED,
        evidence_ids=("ev-visible-ram",),
    )

    assert decision.accepted_value == 16

    with pytest.raises(ValueError, match="one of the candidate values"):
        FieldDecision(
            field_name=ProductField.RAM_GB,
            candidate_values=(candidate,),
            accepted_value=32,
            confidence=0.9,
            status=DecisionStatus.ACCEPTED,
            evidence_ids=("ev-visible-ram",),
        )

    with pytest.raises(ValueError, match="candidate evidence"):
        FieldDecision(
            field_name=ProductField.RAM_GB,
            candidate_values=(candidate,),
            accepted_value=16,
            confidence=0.9,
            status=DecisionStatus.ACCEPTED,
            evidence_ids=("ev-invented",),
        )


def test_rejected_field_decision_preserves_a_machine_readable_reason() -> None:
    decision = FieldDecision(
        field_name=ProductField.MODEL,
        candidate_values=(),
        accepted_value=None,
        confidence=0.0,
        status=DecisionStatus.REJECTED,
        reason_codes=(ReasonCode.MISSING_REQUIRED_FIELD,),
    )

    assert decision.reason_codes == (ReasonCode.MISSING_REQUIRED_FIELD,)


def test_product_record_requires_a_valid_timestamp_price_and_rejection_state() -> None:
    record = ProductRecord(
        source="example-shop",
        source_url="https://shop.example/products/t14",
        fetched_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC),
        title="Lenovo ThinkPad T14 Gen 2",
        price=Money(Decimal("599.99"), "GBP"),
        confidence=0.91,
        status=DecisionStatus.ACCEPTED,
        ram_gb=16,
        storage_gb=512,
        screen_inches=Decimal("14.0"),
    )

    assert record.currency == "GBP"
    with pytest.raises(FrozenInstanceError):
        record.title = "changed"  # type: ignore[misc]

    with pytest.raises(ValueError, match="timezone-aware"):
        ProductRecord(
            source="example-shop",
            source_url="https://shop.example/products/t14",
            fetched_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC).replace(tzinfo=None),
            title="Lenovo ThinkPad T14 Gen 2",
            price=Money(Decimal("599.99"), "GBP"),
            confidence=0.91,
            status=DecisionStatus.ACCEPTED,
        )

    with pytest.raises(ValueError, match="rejection reason"):
        ProductRecord(
            source="example-shop",
            source_url="https://shop.example/products/t14",
            fetched_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC),
            title="Lenovo ThinkPad T14 Gen 2",
            price=Money(Decimal("599.99"), "GBP"),
            confidence=0.2,
            status=DecisionStatus.REJECTED,
        )


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), 1, "0.9"])
def test_confidence_is_a_strict_finite_float(confidence: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        ProductRecord(
            source="example-shop",
            source_url="https://shop.example/products/t14",
            fetched_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC),
            title="Lenovo ThinkPad T14 Gen 2",
            price=Money(Decimal("599.99"), "GBP"),
            confidence=confidence,  # type: ignore[arg-type]
            status=DecisionStatus.ACCEPTED,
        )
