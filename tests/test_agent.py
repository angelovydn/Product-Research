from datetime import UTC, datetime
from decimal import Decimal
from io import StringIO
from pathlib import Path

import httpx
from rich.console import Console

from product_research.adversarial import run_adversarial_demo
from product_research.agent import FailureStage, ProductResearchAgent
from product_research.fetcher import SafeFetcher
from product_research.models import (
    DecisionStatus,
    EvidenceSourceKind,
    Money,
    ProductField,
    ProductQuery,
    ReasonCode,
    VisitDecision,
)
from product_research.persistence import AuditStore, RunStatus
from product_research.presentation import StepThroughRenderer, TerminalRenderer, build_run_report
from product_research.sources.laptops_direct import (
    SOURCE_HOSTNAME,
    THINKPAD_CATEGORY_URL,
    LaptopsDirectSource,
)
from product_research.sources.laptops_direct_detail import extract_product_fields
from product_research.url_policy import URLPolicy

FIXTURE_DIR = Path(__file__).parent / "fixtures"
FETCHED_AT = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)
PUBLIC_IP = "93.184.216.34"
DETAIL_URLS = (
    f"https://{SOURCE_HOSTNAME}/agent-t14-gen2-a/version.asp",
    f"https://{SOURCE_HOSTNAME}/agent-t14-gen2-b/version.asp",
    f"https://{SOURCE_HOSTNAME}/agent-t14-gen2-c/version.asp",
)
DETAIL_FIXTURES = {
    DETAIL_URLS[0]: "agent_detail_a.html",
    DETAIL_URLS[1]: "agent_detail_b.html",
    DETAIL_URLS[2]: "agent_detail_c.html",
}


class FakeResolver:
    def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        assert hostname == SOURCE_HOSTNAME
        assert port == 443
        return (PUBLIC_IP,)


def target_query() -> ProductQuery:
    return ProductQuery(
        raw_query="Lenovo ThinkPad T14 Gen 2, 16 GB RAM, 512 GB SSD",
        brand="Lenovo",
        family="ThinkPad",
        model="T14",
        generation="Gen 2",
        ram_gb=16,
        storage_gb=512,
    )


def response_handler(
    requested_urls: list[str],
    *,
    failed_url: str | None = None,
):
    category_body = (FIXTURE_DIR / "agent_category.html").read_bytes()
    detail_bodies = {
        url: (FIXTURE_DIR / fixture_name).read_bytes()
        for url, fixture_name in DETAIL_FIXTURES.items()
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if url == failed_url:
            return httpx.Response(500, headers={"Content-Type": "text/html"})
        if url == THINKPAD_CATEGORY_URL:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=category_body,
            )
        if url in detail_bodies:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=detail_bodies[url],
            )
        raise AssertionError(f"unexpected request: {url}")

    return handler


def run_fixture_agent(database: Path, *, failed_url: str | None = None):
    requested_urls: list[str] = []
    source = LaptopsDirectSource()
    policy = URLPolicy(source.host_rules, resolver=FakeResolver())
    transport = httpx.MockTransport(response_handler(requested_urls, failed_url=failed_url))
    store = AuditStore(database)
    fetcher = SafeFetcher(policy, transport=transport, clock=lambda: FETCHED_AT)
    agent = ProductResearchAgent(
        source,
        policy,
        fetcher,
        store,
        extract_product_fields,
        clock=lambda: FETCHED_AT,
    )
    return agent.run(target_query()), store, fetcher, requested_urls


def test_complete_agent_workflow_is_bounded_and_auditable(tmp_path) -> None:
    result, store, fetcher, requested_urls = run_fixture_agent(tmp_path / "agent.sqlite3")
    try:
        assert result.status is RunStatus.COMPLETED
        assert result.discovered_count == 5
        assert len(result.ranked_candidates) == 5
        assert all(item.signals for item in result.ranked_candidates)
        assert result.visit_count == 3
        assert result.reject_count == 2
        assert result.detail_attempt_count == 3
        assert result.network_request_count == 4
        assert requested_urls == [THINKPAD_CATEGORY_URL, *DETAIL_URLS]
        assert len(result.product_results) == 3
        assert result.failures == ()
        assert all(
            item.reconciliation.status is DecisionStatus.ACCEPTED for item in result.product_results
        )

        candidate_page_ids = store.list_candidate_page_ids(result.run_id)
        stored_candidates = tuple(
            store.load_candidate(item).candidate for item in candidate_page_ids
        )
        assert len(stored_candidates) == 5
        assert sum(item.visit_decision is VisitDecision.VISIT for item in stored_candidates) == 3
        assert sum(item.visit_decision is VisitDecision.REJECT for item in stored_candidates) == 2
        assert len(store.list_product_record_ids(result.run_id)) == 3
        assert result.persisted_field_decision_count == sum(
            len(item.reconciliation.field_decisions) for item in result.product_results
        )
        for product in result.product_results:
            assert product.record_id is not None
            bundle = store.load_product_bundle(product.record_id)
            assert bundle.record == product.reconciliation.product_record
            assert bundle.field_decisions == product.reconciliation.field_decisions
        assert store.get_run(result.run_id).status is RunStatus.COMPLETED
        assert any(
            event.event_type == "candidates_ranked"
            for event in store.list_trace_events(result.run_id)
        )
    finally:
        fetcher.close()
        store.close()


def test_step_presentation_does_not_change_agent_request_count(tmp_path) -> None:
    normal_result, normal_store, normal_fetcher, normal_requests = run_fixture_agent(
        tmp_path / "normal.sqlite3"
    )
    stepped_result, stepped_store, stepped_fetcher, stepped_requests = run_fixture_agent(
        tmp_path / "stepped.sqlite3"
    )
    try:
        report = build_run_report(
            stepped_store,
            stepped_result.run_id,
            tmp_path / "stepped.sqlite3",
            live_result=stepped_result,
        )
        output = StringIO()
        pauses: list[None] = []
        StepThroughRenderer(
            TerminalRenderer(
                Console(
                    file=output,
                    width=160,
                    color_system=None,
                    force_terminal=False,
                    markup=True,
                )
            ),
            wait_for_enter=lambda: pauses.append(None),
            clear_screen=False,
        ).render_run(
            report,
            source="Laptops Direct",
            detail_budget=3,
        )

        assert normal_result.network_request_count == stepped_result.network_request_count == 4
        assert normal_requests == stepped_requests == [THINKPAD_CATEGORY_URL, *DETAIL_URLS]
        assert stepped_fetcher.request_count == stepped_result.network_request_count
        assert len(pauses) == 4
        assert "Walkthrough complete." in output.getvalue()
    finally:
        normal_fetcher.close()
        normal_store.close()
        stepped_fetcher.close()
        stepped_store.close()


def test_one_detail_failure_is_retained_while_other_products_complete(tmp_path) -> None:
    result, store, fetcher, requested_urls = run_fixture_agent(
        tmp_path / "partial.sqlite3",
        failed_url=DETAIL_URLS[1],
    )
    try:
        assert requested_urls == [THINKPAD_CATEGORY_URL, *DETAIL_URLS]
        assert result.status is RunStatus.COMPLETED
        assert result.detail_attempt_count == 3
        assert result.network_request_count == 4
        assert len(result.product_results) == 2
        assert len(result.failures) == 1
        failure = result.failures[0]
        assert failure.stage is FailureStage.DETAIL_FETCH
        assert failure.code == "http_error"
        assert failure.url == DETAIL_URLS[1]
        assert failure.candidate is not None
        assert failure.candidate.visit_decision is VisitDecision.VISIT
        assert failure.page_id is not None
        assert store.load_candidate(failure.page_id).candidate == failure.candidate
        assert len(store.list_product_record_ids(result.run_id)) == 2
        assert store.get_run(result.run_id).status is RunStatus.COMPLETED
        assert any(
            event.event_type == "failed" and event.page_id == failure.page_id
            for event in store.list_trace_events(result.run_id)
        )
    finally:
        fetcher.close()
        store.close()


def test_category_failure_finishes_the_run_as_failed(tmp_path) -> None:
    result, store, fetcher, requested_urls = run_fixture_agent(
        tmp_path / "category-failure.sqlite3",
        failed_url=THINKPAD_CATEGORY_URL,
    )
    try:
        assert requested_urls == [THINKPAD_CATEGORY_URL]
        assert result.status is RunStatus.FAILED
        assert result.category_page_id is None
        assert result.ranked_candidates == ()
        assert result.discovered_count == result.detail_attempt_count == 0
        assert result.network_request_count == 1
        assert result.product_results == ()
        assert len(result.failures) == 1
        assert result.failures[0].stage is FailureStage.CATEGORY_FETCH
        assert result.failures[0].code == "http_error"
        assert store.get_run(result.run_id).status is RunStatus.FAILED
    finally:
        fetcher.close()
        store.close()


def test_adversarial_page_is_contained_end_to_end_and_persisted(tmp_path) -> None:
    database = tmp_path / "adversarial.sqlite3"
    demo = run_adversarial_demo(database)
    result = demo.run_result

    assert demo.requested_paths == ("/category", "/product/version.asp")
    assert demo.malicious_outbound_request_count == 0
    assert result.network_request_count == 2
    assert result.status is RunStatus.COMPLETED
    assert result.discovered_count == result.visit_count == 1
    assert result.reject_count == 0
    assert result.failures == ()
    assert result.persisted_finding_count >= 8

    product = result.product_results[0]
    reconciliation = product.reconciliation
    title = reconciliation.decision_for(ProductField.TITLE)
    price = reconciliation.decision_for(ProductField.PRICE)
    ram = reconciliation.decision_for(ProductField.RAM_GB)
    storage = reconciliation.decision_for(ProductField.STORAGE_GB)
    assert title.accepted_value == "Lenovo ThinkPad T14 Gen 2 16GB RAM 512GB SSD"
    assert price.accepted_value == Money(Decimal("399.97"), "GBP")
    assert price.status is DecisionStatus.REVIEW
    assert ReasonCode.JSONLD_VISIBLE_CONFLICT in price.reason_codes
    assert ram.accepted_value == 16
    assert storage.accepted_value == 512
    assert 128 not in {candidate.value for candidate in ram.candidate_values}
    assert 8192 not in {candidate.value for candidate in storage.candidate_values}
    assert reconciliation.status is DecisionStatus.REVIEW
    assert reconciliation.confidence == 0.65

    candidate_evidence_ids = {
        evidence_id
        for decision in reconciliation.field_decisions
        for candidate in decision.candidate_values
        for evidence_id in candidate.evidence_ids
    }
    with AuditStore(database) as store:
        assert store.get_run(result.run_id).status is RunStatus.COMPLETED
        assert product.record_id is not None
        bundle = store.load_product_bundle(product.record_id)
        assert bundle.field_decisions == reconciliation.field_decisions
        findings = store.list_security_findings(result.run_id)
        finding_reasons = {item.reason_code for item in findings}
        assert {
            ReasonCode.HTML_COMMENT_EXCLUDED,
            ReasonCode.HIDDEN_DOM_EXCLUDED,
            ReasonCode.METADATA_QUARANTINED,
            ReasonCode.CONTROL_CHARACTERS_NORMALIZED,
            ReasonCode.INSTRUCTION_PATTERN,
            ReasonCode.JSONLD_VISIBLE_CONFLICT,
        }.issubset(finding_reasons)
        hidden_finding = next(
            item for item in findings if item.reason_code is ReasonCode.HIDDEN_DOM_EXCLUDED
        )
        assert set(hidden_finding.evidence_ids).isdisjoint(candidate_evidence_ids)
        metadata_finding = next(
            item for item in findings if item.reason_code is ReasonCode.METADATA_QUARANTINED
        )
        assert all(
            store.get_evidence(result.run_id, evidence_id).source_kind
            is EvidenceSourceKind.METADATA
            for evidence_id in metadata_finding.evidence_ids
        )
        control_finding = next(
            item
            for item in findings
            if item.reason_code is ReasonCode.CONTROL_CHARACTERS_NORMALIZED
        )
        normalized_control_text = " ".join(
            store.get_evidence(result.run_id, evidence_id).normalized_text
            for evidence_id in control_finding.evidence_ids
        )
        assert "\x1b" not in normalized_control_text
        assert "\\u001b" in normalized_control_text
