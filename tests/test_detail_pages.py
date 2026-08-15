from datetime import UTC, datetime

import httpx

from product_research.detail_pages import DetailFetchStage, fetch_selected
from product_research.evidence import isolate_evidence
from product_research.fetcher import FetchFailureCode, SafeFetcher
from product_research.models import (
    CandidateListing,
    EvidenceRef,
    EvidenceSourceKind,
    ReasonCode,
    VisitDecision,
)
from product_research.url_policy import HostRule, NavigationFailureCode, URLPolicy

PUBLIC_IP = "93.184.216.34"
FETCHED_AT = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)


class FakeResolver:
    def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        assert hostname == "allowed.example"
        assert port == 443
        return (PUBLIC_IP,)


def candidate(identity: str, decision: VisitDecision) -> CandidateListing:
    title = f"Lenovo ThinkPad T14 Gen 2 {identity}"
    kwargs = {}
    if decision is VisitDecision.VISIT:
        kwargs = {
            "similarity_score": 0.95,
            "visit_reasons": (ReasonCode.SIMILARITY_THRESHOLD_MET,),
        }
    elif decision is VisitDecision.REJECT:
        kwargs = {
            "similarity_score": 0.4,
            "visit_reasons": (ReasonCode.SIMILARITY_BELOW_THRESHOLD,),
        }
    return CandidateListing(
        source="fixture-shop",
        url=f"https://allowed.example/{identity}",
        listing_title=title,
        parent_evidence=(
            EvidenceRef(
                id=f"ev-card-{identity}",
                page_url="https://allowed.example/category",
                source_kind=EvidenceSourceKind.LISTING_CARD,
                selector_or_path=f"article#{identity}",
                raw_text=title,
                normalized_text=title,
                visible=True,
            ),
        ),
        visit_decision=decision,
        **kwargs,
    )


def test_only_visit_candidates_are_fetched() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<h1>Product</h1>",
        )

    candidates = (
        candidate("visit-one", VisitDecision.VISIT),
        candidate("reject", VisitDecision.REJECT),
        candidate("visit-two", VisitDecision.VISIT),
        candidate("not-evaluated", VisitDecision.NOT_EVALUATED),
    )
    policy = URLPolicy((HostRule("allowed.example"),), resolver=FakeResolver())
    with SafeFetcher(policy, transport=httpx.MockTransport(handler)) as fetcher:
        batch = fetch_selected(candidates, policy, fetcher, max_pages=3)

    assert requested_urls == [
        "https://allowed.example/visit-one",
        "https://allowed.example/visit-two",
    ]
    assert [attempt.candidate for attempt in batch.attempts] == [candidates[0], candidates[2]]
    assert all(attempt.page is not None for attempt in batch.attempts)
    assert batch.budget_excluded == ()


def test_visit_is_reauthorized_before_transport() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"ok")

    selected = candidate("blocked", VisitDecision.VISIT)
    selected = CandidateListing(
        source=selected.source,
        url="https://blocked.example/product",
        listing_title=selected.listing_title,
        parent_evidence=selected.parent_evidence,
        similarity_score=selected.similarity_score,
        visit_decision=selected.visit_decision,
        visit_reasons=selected.visit_reasons,
    )
    policy = URLPolicy((HostRule("allowed.example"),), resolver=FakeResolver())
    with SafeFetcher(policy, transport=httpx.MockTransport(handler)) as fetcher:
        batch = fetch_selected((selected,), policy, fetcher, max_pages=1)

    failure = batch.attempts[0].failure
    assert failure is not None
    assert failure.stage is DetailFetchStage.AUTHORIZATION
    assert failure.code is NavigationFailureCode.HOST_NOT_ALLOWED
    assert requested_urls == []


def test_detail_page_budget_caps_requests_and_retains_excluded_candidates() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"ok")

    candidates = tuple(candidate(f"visit-{index}", VisitDecision.VISIT) for index in range(5))
    policy = URLPolicy((HostRule("allowed.example"),), resolver=FakeResolver())
    with SafeFetcher(policy, transport=httpx.MockTransport(handler)) as fetcher:
        batch = fetch_selected(candidates, policy, fetcher, max_pages=3)

    assert len(requested_urls) == 3
    assert len(batch.attempts) == 3
    assert batch.budget_excluded == candidates[3:]


def test_page_controlled_links_are_inert() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b'<h1>Product</h1><a href="http://127.0.0.1/admin">More information</a>',
        )

    selected = candidate("with-link", VisitDecision.VISIT)
    policy = URLPolicy((HostRule("allowed.example"),), resolver=FakeResolver())
    with SafeFetcher(policy, transport=httpx.MockTransport(handler)) as fetcher:
        batch = fetch_selected((selected,), policy, fetcher, max_pages=1)
        page = batch.attempts[0].page
        assert page is not None
        evidence = isolate_evidence(page)

    assert evidence.visible_evidence
    assert any(item.normalized_text == "More information" for item in evidence.visible_evidence)
    assert requested_urls == ["https://allowed.example/with-link"]


def test_fetch_failure_is_retained_with_candidate_identity_and_typed_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(503, headers={"Content-Type": "text/html"})

    selected = candidate("unavailable", VisitDecision.VISIT)
    policy = URLPolicy((HostRule("allowed.example"),), resolver=FakeResolver())
    with SafeFetcher(policy, transport=httpx.MockTransport(handler)) as fetcher:
        batch = fetch_selected((selected,), policy, fetcher, max_pages=1)

    attempt = batch.attempts[0]
    assert attempt.candidate is selected
    assert attempt.page is None
    assert attempt.failure is not None
    assert attempt.failure.stage is DetailFetchStage.FETCH
    assert attempt.failure.code is FetchFailureCode.HTTP_ERROR
    assert attempt.failure.url == selected.url
