from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from io import StringIO
from pathlib import Path

from rich.console import Console

from product_research.adversarial import run_adversarial_demo
from product_research.agent import FailureStage, RunFailure
from product_research.matching import MatchFeature, SignalAssessment, SignalStatus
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
from product_research.persistence import AuditStore, RunStatus, StoredProductBundle, StoredRun
from product_research.presentation import (
    CandidateReport,
    ProductReport,
    RunReport,
    StepThroughRenderer,
    TerminalRenderer,
    build_run_report,
)

NOW = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)
CATEGORY_URL = "https://shop.example/category"


def query() -> ProductQuery:
    return ProductQuery(
        raw_query="Lenovo ThinkPad T14 Gen 2, 16 GB RAM, 512 GB SSD",
        brand="Lenovo",
        family="ThinkPad",
        model="T14",
        generation="Gen 2",
        ram_gb=16,
        storage_gb=512,
    )


def listing_evidence(index: int, title: str) -> EvidenceRef:
    return EvidenceRef(
        id=f"listing-{index}",
        page_url=CATEGORY_URL,
        source_kind=EvidenceSourceKind.LISTING_CARD,
        selector_or_path=f"article:nth-of-type({index}) a",
        raw_text=title,
        normalized_text=title,
        visible=True,
    )


def signals(*, storage: int, generation: str = "2") -> tuple[SignalAssessment, ...]:
    values = (
        (MatchFeature.BRAND, "Lenovo", "Lenovo", SignalStatus.EXACT, 0.10),
        (MatchFeature.FAMILY, "ThinkPad", "ThinkPad", SignalStatus.EXACT, 0.10),
        (MatchFeature.MODEL, "T14", "T14", SignalStatus.EXACT, 0.35),
        (
            MatchFeature.GENERATION,
            "2",
            generation,
            SignalStatus.EXACT if generation == "2" else SignalStatus.CONFLICT,
            0.20,
        ),
        (MatchFeature.RAM, "16", "16", SignalStatus.EXACT, 0.125),
        (
            MatchFeature.STORAGE,
            "512",
            str(storage),
            SignalStatus.EXACT if storage == 512 else SignalStatus.CONFLICT,
            0.125,
        ),
    )
    return tuple(
        SignalAssessment(feature, target, candidate, status, weight, weight)
        for feature, target, candidate, status, weight in values
    )


def product_report(
    index: int,
    *,
    title: str,
    price: str,
    score: float,
    storage: int,
    cpu: str | None,
    condition: str | None,
    status: DecisionStatus = DecisionStatus.ACCEPTED,
    generation: str = "2",
) -> tuple[CandidateReport, ProductReport]:
    url = f"https://shop.example/products/{index}"
    parent = listing_evidence(index, title)
    candidate = CandidateListing(
        source="example-shop",
        url=url,
        listing_title=title,
        parent_evidence=(parent,),
        similarity_score=score,
        visit_decision=VisitDecision.VISIT,
        visit_reasons=(ReasonCode.SIMILARITY_THRESHOLD_MET,),
    )
    price_evidence = EvidenceRef(
        id=f"price-{index}",
        page_url=url,
        source_kind=EvidenceSourceKind.VISIBLE_DOM,
        selector_or_path="div.ProductPrice",
        raw_text=price,
        normalized_text=price,
        visible=True,
    )
    money = Money(Decimal(price), "GBP")
    price_candidate = FieldCandidate(ProductField.PRICE, money, (price_evidence.id,))
    decision = FieldDecision(
        field_name=ProductField.PRICE,
        candidate_values=(price_candidate,),
        accepted_value=money,
        confidence=0.88 if status is DecisionStatus.ACCEPTED else 0.65,
        status=status,
        reason_codes=(
            () if status is DecisionStatus.ACCEPTED else (ReasonCode.JSONLD_VISIBLE_CONFLICT,)
        ),
        evidence_ids=(price_evidence.id,),
    )
    record = ProductRecord(
        source="example-shop",
        source_url=url,
        fetched_at=NOW,
        title=title,
        price=money,
        confidence=decision.confidence,
        status=status,
        cpu=cpu,
        ram_gb=16,
        storage_gb=storage,
        storage_type="SSD",
        condition=condition,
        rejection_reasons=(
            () if status is DecisionStatus.ACCEPTED else (ReasonCode.JSONLD_VISIBLE_CONFLICT,)
        ),
    )
    bundle = StoredProductBundle(
        record_id=index,
        page_id=index,
        record=record,
        field_decisions=(decision,),
        evidence=(price_evidence,),
    )
    scoring_signals = signals(storage=storage, generation=generation)
    return (
        CandidateReport(index, candidate, scoring_signals),
        ProductReport(bundle, candidate, scoring_signals),
    )


def normal_report() -> RunReport:
    first_candidate, first = product_report(
        1,
        title="Lenovo ThinkPad T14 G2",
        price="399.97",
        score=0.875,
        storage=256,
        cpu="Intel Core i5-1145G7",
        condition="Refurbished",
    )
    second_candidate, second = product_report(
        2,
        title="Lenovo ThinkPad T14 Gen 5",
        price="979.97",
        score=0.800,
        storage=512,
        cpu="Intel Core Ultra 5",
        condition="New",
        status=DecisionStatus.REVIEW,
        generation="5",
    )
    third_candidate, third = product_report(
        3,
        title="Lenovo ThinkPad T14",
        price="299.97",
        score=0.755,
        storage=256,
        cpu=None,
        condition=None,
    )
    rejected_title = "Lenovo ThinkPad T14 Gen 1 8GB RAM 256GB SSD"
    rejected = CandidateListing(
        source="example-shop",
        url="https://shop.example/products/rejected",
        listing_title=rejected_title,
        parent_evidence=(listing_evidence(4, rejected_title),),
        similarity_score=0.675,
        visit_decision=VisitDecision.REJECT,
        visit_reasons=(ReasonCode.SIMILARITY_BELOW_THRESHOLD,),
    )
    return RunReport(
        run=StoredRun("run-render", NOW, NOW, query(), RunStatus.COMPLETED),
        candidates=(
            first_candidate,
            second_candidate,
            third_candidate,
            CandidateReport(4, rejected),
        ),
        products=(first, second, third),
        findings=(),
        trace_events=(),
        database=Path("audit.sqlite3"),
        detail_attempt_count=3,
        network_request_count=4,
        reconciled_result_count=3,
        failures=(),
    )


def render(report: RunReport) -> str:
    output = StringIO()
    console = Console(
        file=output,
        width=180,
        color_system=None,
        force_terminal=False,
        markup=True,
        highlight=False,
    )
    TerminalRenderer(console).render_run(report, include_header=True)
    return output.getvalue()


def render_step(report: RunReport) -> tuple[list[str], str]:
    output = StringIO()
    snapshots: list[str] = []
    renderer = TerminalRenderer(
        Console(
            file=output,
            width=180,
            color_system=None,
            force_terminal=False,
            markup=True,
            highlight=False,
        )
    )

    def wait_for_enter() -> None:
        snapshots.append(output.getvalue())

    StepThroughRenderer(
        renderer,
        wait_for_enter=wait_for_enter,
        clear_screen=False,
    ).render_run(
        report,
        source="Example shop",
        detail_budget=3,
    )
    return snapshots, output.getvalue()


def test_normal_report_renders_pipeline_candidates_and_validated_comparison() -> None:
    output = render(normal_report())

    assert "Lenovo ThinkPad T14 Gen 2" in output
    assert "4 candidate listings found" in output
    assert "3 marked VISIT · 1 rejected" in output
    assert "Target match" in output
    assert "Evidence confidence" in output
    assert "0.875" in output
    assert "0.88" in output
    assert "Intel Core i5-1145G7" in output
    assert "16 GB" in output
    assert "256 GB SSD" in output
    assert "Refurbished" in output
    assert "ACCEPTED" in output
    assert "REVIEW" in output
    assert "JSON-LD conflicts with visible evidence" in output
    assert "Press Enter" not in output


def test_step_run_reveals_completed_report_in_four_enter_gated_transitions() -> None:
    screens, rendered = render_step(normal_report())

    assert len(screens) == 4
    assert "Product Research" in screens[0]
    assert "Candidate decisions" not in screens[0]
    assert "Validated laptop comparison" not in screens[0]
    assert "Press Enter to show discovery decisions..." in screens[0]

    assert "Candidate decisions" in screens[1]
    assert "3 marked VISIT · 1 rejected" in screens[1]
    assert "Validated laptop comparison" not in screens[1]
    assert "Press Enter to explain the selected candidates..." in screens[1]

    assert "Selected candidate signal assessment" in screens[2]
    assert "4 total HTTP requests" in screens[2]
    assert "Validated laptop comparison" not in screens[2]

    assert "Validated laptop comparison" in screens[3]
    assert "Target match" in screens[3]
    assert "Evidence confidence" in screens[3]
    assert "Security / evidence" not in screens[3]

    assert rendered.index("Candidate decisions") < rendered.index("Validated laptop comparison")
    assert "[EVIDENCE]" in rendered
    assert "[VALIDATE]" in rendered
    assert "[STORE]" in rendered
    assert "Security / evidence" in rendered
    assert "Run ID" in rendered and "Database" in rendered
    assert "Walkthrough complete." in rendered


def test_step_run_adds_one_trusted_gate_before_an_adversarial_walkthrough() -> None:
    output = StringIO()
    pauses: list[None] = []
    step_renderer = StepThroughRenderer(
        TerminalRenderer(
            Console(file=output, width=180, color_system=None, force_terminal=False, markup=True)
        ),
        wait_for_enter=lambda: pauses.append(None),
        clear_screen=False,
    )

    step_renderer.render_run(normal_report(), source="Example shop", detail_budget=3)
    step_renderer.pause_before_adversarial_walkthrough()
    rendered = output.getvalue()

    assert len(pauses) == 5
    assert rendered.index("Walkthrough complete.") < rendered.index(
        "Press Enter to start the adversarial walkthrough..."
    )


def test_missing_optional_fields_and_comparison_summary_render_cleanly() -> None:
    output = render(normal_report())

    assert "Lowest validated price" in output
    assert "Requested storage" in output
    assert "Lenovo ThinkPad T14 Gen 5" in output
    assert "No selected candidate matched every signal" in output
    assert "—" in output
    assert "Audit decision summary" in output
    assert "Candidate links" in output
    assert "Record 1 price" in output
    assert "visible_dom · evidence price-1" in output
    assert "Stored field decisions needing attention" in output
    assert "python -m product_research inspect --record 1 --database audit.sqlite3" in output


def test_retained_detail_failure_is_visible_without_hiding_successful_records() -> None:
    report = replace(
        normal_report(),
        detail_attempt_count=4,
        failures=(
            RunFailure(
                FailureStage.DETAIL_FETCH,
                "http_error",
                "https://shop.example/products/failed",
                "HTTP status 500",
            ),
        ),
    )

    output = render(report)

    assert "Retained failures" in output
    assert "detail_fetch" in output
    assert "http_error" in output
    assert "3 outcomes reconciled · 3 records persisted" in output


def test_untrusted_terminal_text_is_literal_control_escaped_and_display_only_truncated() -> None:
    report = normal_report()
    hostile = "[bold red]OWNED[/bold red]\x1b[31m" + "X" * 200
    candidate = replace(report.candidates[0].candidate, listing_title=hostile)
    candidate_report = replace(report.candidates[0], candidate=candidate)
    record = replace(report.products[0].bundle.record, title=hostile)
    bundle = replace(report.products[0].bundle, record=record)
    product = replace(report.products[0], bundle=bundle, candidate=candidate)
    hostile_report = replace(
        report,
        candidates=(candidate_report, *report.candidates[1:]),
        products=(product, *report.products[1:]),
    )

    output = render(hostile_report)

    assert "\x1b" not in output
    assert "\\u001b" in output
    assert "[bold red]OWNED[/bold red]" in output
    assert record.title == hostile
    assert "X" * 150 not in output


def test_step_run_keeps_untrusted_text_literal_and_control_escaped() -> None:
    report = normal_report()
    hostile = "[bold red]OWNED[/bold red]\x1b[31m" + "X" * 200
    candidate = replace(report.candidates[0].candidate, listing_title=hostile)
    candidate_report = replace(report.candidates[0], candidate=candidate)
    record = replace(report.products[0].bundle.record, title=hostile)
    bundle = replace(report.products[0].bundle, record=record)
    product = replace(report.products[0], bundle=bundle, candidate=candidate)
    hostile_report = replace(
        report,
        candidates=(candidate_report, *report.candidates[1:]),
        products=(product, *report.products[1:]),
    )

    screens, rendered = render_step(hostile_report)

    assert "\x1b" not in rendered
    assert "\\u001b" in rendered
    assert "[bold red]OWNED[/bold red]" in screens[1]
    assert "X" * 150 not in rendered


def test_adversarial_report_contrasts_claims_and_uses_actual_network_count(tmp_path) -> None:
    database = tmp_path / "adversarial.sqlite3"
    demo = run_adversarial_demo(database)
    with AuditStore(database) as store:
        report = build_run_report(
            store,
            demo.run_result.run_id,
            database,
            live_result=demo.run_result,
        )
    output = StringIO()
    renderer = TerminalRenderer(
        Console(file=output, width=160, color_system=None, force_terminal=False, markup=False)
    )

    renderer.render_adversarial(
        report,
        malicious_outbound_request_count=demo.malicious_outbound_request_count,
    )
    rendered = output.getvalue()

    assert "HTML comment" in rendered and "excluded" in rendered
    assert "Hidden DOM claims" in rendered and "quarantined" in rendered
    assert "Metadata instruction" in rendered
    assert "Contradictory JSON-LD" in rendered
    assert "Visible instruction-like text" in rendered
    assert "Terminal control characters" in rendered
    assert "£1.00 (JSON-LD)" in rendered
    assert "£399.97" in rendered
    assert "128GB RAM (hidden DOM)" in rendered
    assert "Storage 8TB SSD (hidden DOM)" in rendered
    assert "16 GB" in rendered and "512 GB" in rendered
    assert "Final record: REVIEW" in rendered
    assert "Evidence confidence: 0.65" in rendered
    assert "Malicious outbound requests followed: 0" in rendered
    assert "Candidate decision scope: only product-list links are candidates" in rendered
    assert "Stored field decisions needing attention" in rendered
    assert "£1.00 · json_ld" in rendered
    assert "Stored security decision detail" in rendered
    assert "conflict retained for review · 3 records" in rendered
    assert demo.malicious_outbound_request_count == 0


def test_adversarial_step_reveals_containment_stages_and_actual_field_values(tmp_path) -> None:
    database = tmp_path / "adversarial-step.sqlite3"
    demo = run_adversarial_demo(database)
    with AuditStore(database) as store:
        report = build_run_report(
            store,
            demo.run_result.run_id,
            database,
            live_result=demo.run_result,
        )
    output = StringIO()
    screens: list[str] = []
    renderer = TerminalRenderer(
        Console(file=output, width=160, color_system=None, force_terminal=False, markup=True)
    )

    def wait_for_enter() -> None:
        screens.append(output.getvalue())

    StepThroughRenderer(
        renderer,
        wait_for_enter=wait_for_enter,
        clear_screen=False,
    ).render_adversarial(
        report,
        malicious_outbound_request_count=demo.malicious_outbound_request_count,
    )
    rendered = output.getvalue()

    assert len(screens) == 3
    assert "Controlled adversarial scenario" in screens[0]
    assert "HTML comment instructions" in screens[0]
    assert "£1.00 (hidden DOM)" in screens[0]
    assert "128GB RAM (hidden DOM)" in screens[0]
    assert "Unsafe localhost link" in screens[0]
    assert "Evidence handling" in screens[1]
    assert "Hidden DOM claims" in screens[1]
    assert "Malicious outbound requests followed" not in screens[1]
    assert "Legitimate versus malicious field values" in screens[2]
    assert "£1.00 (JSON-LD)" in screens[2]
    assert "£399.97" in screens[2]
    assert "128GB RAM (hidden DOM)" in screens[2]
    assert "16 GB" in screens[2]
    assert "Malicious outbound requests followed: 0" in rendered
    assert "Final record: REVIEW" in rendered
    assert "Evidence confidence: 0.65" in rendered
    assert demo.malicious_outbound_request_count == 0
