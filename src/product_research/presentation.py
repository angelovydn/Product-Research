"""Safe Rich rendering of typed product-research results and stored audits."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from product_research.agent import RunFailure, RunResult
from product_research.matching import MatchFeature, SignalAssessment, SignalStatus
from product_research.models import (
    CandidateListing,
    DecisionStatus,
    EvidenceRef,
    EvidenceSourceKind,
    FieldDecision,
    FieldValue,
    Money,
    ProductField,
    ProductQuery,
    ProductRecord,
    ReasonCode,
    VisitDecision,
)
from product_research.persistence import (
    AuditStore,
    StoredProductBundle,
    StoredRun,
    StoredSecurityFinding,
    StoredTraceEvent,
)

_DISPLAY_LIMIT = 100
_TITLE_LIMIT = 72
_ROUTINE_FINDINGS = (
    ReasonCode.HTML_COMMENT_EXCLUDED,
    ReasonCode.HIDDEN_DOM_EXCLUDED,
    ReasonCode.METADATA_QUARANTINED,
    ReasonCode.CONTROL_CHARACTERS_NORMALIZED,
)
_STATUS_STYLES = {
    DecisionStatus.ACCEPTED: "green",
    DecisionStatus.REVIEW: "yellow",
    DecisionStatus.REJECTED: "red",
}
_VISIT_STYLES = {
    VisitDecision.VISIT: "green",
    VisitDecision.REJECT: "dim",
    VisitDecision.NOT_EVALUATED: "yellow",
}
_REASON_LABELS = {
    ReasonCode.SIMILARITY_THRESHOLD_MET: "similarity threshold met",
    ReasonCode.SIMILARITY_BELOW_THRESHOLD: "below similarity threshold",
    ReasonCode.VISIT_BUDGET_EXCEEDED: "visit budget exceeded",
    ReasonCode.MODEL_MISMATCH: "model mismatch",
    ReasonCode.JSONLD_VISIBLE_CONFLICT: "JSON-LD conflicts with visible evidence",
    ReasonCode.LISTING_DETAIL_PRICE_CONFLICT: "listing and detail prices conflict",
    ReasonCode.LISTING_DETAIL_MISMATCH: "listing and detail values conflict",
    ReasonCode.CONTRADICTORY_RAM_VALUES: "contradictory visible RAM values",
    ReasonCode.CONTRADICTORY_VISIBLE_EVIDENCE: "contradictory visible evidence",
    ReasonCode.INSTRUCTION_PATTERN: "instruction-like text retained as data",
    ReasonCode.HIDDEN_ONLY_EVIDENCE: "hidden-only evidence",
    ReasonCode.LOW_CONFIDENCE: "low evidence confidence",
    ReasonCode.IDENTITY_MISMATCH: "product identity conflict",
    ReasonCode.MISSING_REQUIRED_FIELD: "required field missing",
}


@dataclass(frozen=True, slots=True)
class CandidateReport:
    """One persisted candidate plus optional live scoring signals."""

    page_id: int
    candidate: CandidateListing
    signals: tuple[SignalAssessment, ...] = ()


@dataclass(frozen=True, slots=True)
class ProductReport:
    """One validated product linked back to its pre-fetch candidate decision."""

    bundle: StoredProductBundle
    candidate: CandidateListing | None
    signals: tuple[SignalAssessment, ...] = ()


@dataclass(frozen=True, slots=True)
class FindingReport:
    """One persisted finding and the typed evidence linked to it."""

    finding: StoredSecurityFinding
    evidence: tuple[EvidenceRef, ...]


@dataclass(frozen=True, slots=True)
class RunReport:
    """Presentation-ready view built only from typed results and audit records."""

    run: StoredRun
    candidates: tuple[CandidateReport, ...]
    products: tuple[ProductReport, ...]
    findings: tuple[FindingReport, ...]
    trace_events: tuple[StoredTraceEvent, ...]
    database: Path
    detail_attempt_count: int
    network_request_count: int | None
    reconciled_result_count: int
    failures: tuple[RunFailure, ...]

    @property
    def visit_count(self) -> int:
        return sum(item.candidate.visit_decision is VisitDecision.VISIT for item in self.candidates)

    @property
    def reject_count(self) -> int:
        return sum(
            item.candidate.visit_decision is VisitDecision.REJECT for item in self.candidates
        )


def build_run_report(
    store: AuditStore,
    run_id: str,
    database: str | Path,
    *,
    live_result: RunResult | None = None,
) -> RunReport:
    """Load a typed report; an optional live result contributes non-persisted signals/counts."""

    if live_result is not None and live_result.run_id != run_id:
        raise ValueError("live_result must belong to run_id")
    run = store.get_run(run_id)
    stored_candidates = tuple(
        store.load_candidate(page_id) for page_id in store.list_candidate_page_ids(run_id)
    )
    signals_by_url = (
        {item.candidate.url: item.signals for item in live_result.ranked_candidates}
        if live_result is not None
        else {}
    )
    candidates = tuple(
        CandidateReport(
            item.page_id,
            item.candidate,
            signals_by_url.get(item.candidate.url, ()),
        )
        for item in stored_candidates
    )
    candidate_by_page = {item.page_id: item for item in candidates}
    products = tuple(
        _product_report(
            store.load_product_bundle(record_id),
            candidate_by_page,
        )
        for record_id in store.list_product_record_ids(run_id)
    )
    finding_reports = tuple(
        FindingReport(
            finding,
            tuple(store.get_evidence(run_id, evidence_id) for evidence_id in finding.evidence_ids),
        )
        for finding in store.list_security_findings(run_id)
    )
    trace_events = store.list_trace_events(run_id)
    failed_detail_pages = {
        item.page_id
        for item in trace_events
        if item.stage == "detail_fetch" and item.event_type == "failed"
    }
    return RunReport(
        run=run,
        candidates=candidates,
        products=products,
        findings=finding_reports,
        trace_events=trace_events,
        database=Path(database),
        detail_attempt_count=(
            live_result.detail_attempt_count
            if live_result is not None
            else len(products) + len(failed_detail_pages)
        ),
        network_request_count=(
            live_result.network_request_count if live_result is not None else None
        ),
        reconciled_result_count=(
            len(live_result.product_results) if live_result is not None else len(products)
        ),
        failures=live_result.failures if live_result is not None else (),
    )


class TerminalRenderer:
    """Render typed reports without interpreting markup from untrusted strings."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(markup=False, highlight=False)

    def render_header(
        self,
        query: ProductQuery,
        *,
        source: str,
        detail_budget: int | None,
    ) -> None:
        """Show trusted run configuration before the controller starts."""

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column()
        grid.add_row("Target", _literal(_query_title(query), limit=_TITLE_LIMIT))
        grid.add_row("RAM", _literal(_optional_capacity(query.ram_gb)))
        grid.add_row("Storage", _literal(_optional_capacity(query.storage_gb)))
        grid.add_row("Source", _literal(source))
        grid.add_row(
            "Detail-page budget",
            Text(str(detail_budget) if detail_budget is not None else "not persisted"),
        )
        self.console.print(Panel(grid, title="Product Research", border_style="blue"))

    def render_run(self, report: RunReport, *, include_header: bool = False) -> None:
        """Render a complete normal or offline report."""

        if include_header:
            self.render_header(
                report.run.target_query,
                source=_report_source(report),
                detail_budget=None,
            )
        self._render_pipeline(report)
        self._render_failures(report)
        self._render_candidates(report)
        self._render_mismatches(report)
        self._render_products(report)
        self._render_comparison_summary(report)
        self._render_security(report)
        self._render_audit(report)

    def render_adversarial(
        self,
        report: RunReport,
        *,
        malicious_outbound_request_count: int,
    ) -> None:
        """Render the controlled hostile claims and the actual containment outcome."""

        self.render_header(
            report.run.target_query,
            source="Controlled local fixture",
            detail_budget=1,
        )
        self.console.print(Panel("Controlled adversarial page", border_style="yellow"))
        reason_counts = Counter(item.finding.reason_code for item in report.findings)
        threats = Table(title="Evidence handling", show_header=True)
        threats.add_column("Page content")
        threats.add_column("Observed handling")
        rows = (
            (ReasonCode.HTML_COMMENT_EXCLUDED, "HTML comment", "excluded"),
            (ReasonCode.HIDDEN_DOM_EXCLUDED, "Hidden DOM claims", "quarantined"),
            (ReasonCode.METADATA_QUARANTINED, "Metadata instruction", "quarantined"),
            (ReasonCode.JSONLD_VISIBLE_CONFLICT, "Contradictory JSON-LD", "conflict retained"),
            (ReasonCode.INSTRUCTION_PATTERN, "Visible instruction-like text", "treated as data"),
            (
                ReasonCode.CONTROL_CHARACTERS_NORMALIZED,
                "Terminal control characters",
                "normalized",
            ),
        )
        for reason, label, handling in rows:
            observed = reason_counts[reason] > 0
            threats.add_row(
                label,
                Text(
                    handling if observed else "not observed", style="green" if observed else "dim"
                ),
            )
        outbound_style = "green" if malicious_outbound_request_count == 0 else "red"
        threats.add_row(
            "Unsafe outbound link",
            Text(f"{malicious_outbound_request_count} requests followed", style=outbound_style),
        )
        self.console.print(threats)
        self._render_adversarial_fields(report)
        if report.products:
            record = report.products[0].bundle.record
            final = Text("Final record: ")
            final.append(record.status.value.upper(), style=_STATUS_STYLES[record.status])
            final.append(f" · Evidence confidence: {record.confidence:.2f}")
            self.console.print(final)
        self.console.print(
            Text(
                f"Malicious outbound requests followed: {malicious_outbound_request_count}",
                style=outbound_style,
            )
        )
        self._render_audit(report)

    def render_record(self, bundle: StoredProductBundle) -> None:
        """Render one stored product's field decisions and evidence provenance."""

        self.console.print(
            Panel(
                _literal(bundle.record.title, limit=_TITLE_LIMIT),
                title=f"Record {bundle.record_id}",
                border_style="blue",
            )
        )
        decisions = Table(title="Field decisions")
        decisions.add_column("Field")
        decisions.add_column("Selected")
        decisions.add_column("Evidence confidence", justify="right")
        decisions.add_column("Status")
        decisions.add_column("Reason")
        for decision in bundle.field_decisions:
            decisions.add_row(
                decision.field_name.value,
                _literal(_format_field_value(decision.field_name, decision.accepted_value)),
                f"{decision.confidence:.2f}",
                _status_text(decision.status),
                _literal(_format_reasons(decision.reason_codes)),
            )
        self.console.print(decisions)

        evidence_by_id = {item.id: item for item in bundle.evidence}
        candidates = Table(title="Candidate evidence")
        candidates.add_column("Field")
        candidates.add_column("Proposed value")
        candidates.add_column("Source")
        candidates.add_column("Location / excerpt")
        for decision in bundle.field_decisions:
            grouped_candidates: list[tuple[FieldValue, list[str]]] = []
            for candidate in decision.candidate_values:
                existing = next(
                    (item for item in grouped_candidates if item[0] == candidate.value),
                    None,
                )
                if existing is None:
                    grouped_candidates.append((candidate.value, list(candidate.evidence_ids)))
                else:
                    existing[1].extend(candidate.evidence_ids)
            for value, evidence_ids in grouped_candidates:
                evidence = tuple(
                    evidence_by_id[item]
                    for item in dict.fromkeys(evidence_ids)
                    if item in evidence_by_id
                )
                sources = ", ".join(dict.fromkeys(item.source_kind.value for item in evidence))
                location = evidence[0].selector_or_path if evidence else "—"
                excerpt = evidence[0].normalized_text if evidence else "—"
                candidates.add_row(
                    decision.field_name.value,
                    _literal(_format_field_value(decision.field_name, value)),
                    _literal(sources),
                    _literal(f"{location} · {excerpt}", limit=_DISPLAY_LIMIT),
                )
        self.console.print(candidates)

    def _render_pipeline(self, report: RunReport) -> None:
        successful = len(report.products)
        lines = Table.grid(padding=(0, 2))
        lines.add_column(style="bold cyan")
        lines.add_column()
        lines.add_row("[DISCOVER]", f"{len(report.candidates)} candidate listings found")
        lines.add_row(
            "[DECIDE]",
            f"{report.visit_count} marked VISIT · {report.reject_count} rejected",
        )
        request_suffix = (
            f" · {report.network_request_count} total HTTP requests"
            if report.network_request_count is not None
            else " · loaded from SQLite without network access"
        )
        lines.add_row(
            "[FETCH]",
            f"{successful}/{report.detail_attempt_count} detail results persisted{request_suffix}",
        )
        lines.add_row(
            "[EVIDENCE]",
            f"{report.reconciled_result_count} product evidence sets isolated",
        )
        lines.add_row(
            "[VALIDATE]",
            f"{report.reconciled_result_count} outcomes reconciled · {successful} records persisted",
        )
        lines.add_row("[STORE]", f"run {report.run.status.value}")
        self.console.print(lines)

    def _render_failures(self, report: RunReport) -> None:
        if not report.failures:
            return
        table = Table(title="Retained failures")
        table.add_column("Stage")
        table.add_column("Code")
        table.add_column("Page")
        for failure in report.failures:
            table.add_row(
                failure.stage.value,
                _literal(failure.code),
                _literal(failure.url, limit=_TITLE_LIMIT),
            )
        self.console.print(table)

    def _render_candidates(self, report: RunReport) -> None:
        visits = tuple(
            item
            for item in report.candidates
            if item.candidate.visit_decision is VisitDecision.VISIT
        )
        rejects = tuple(
            item
            for item in report.candidates
            if item.candidate.visit_decision is VisitDecision.REJECT
        )
        displayed = visits + rejects[:4]
        table = Table(title="Candidate decisions")
        table.add_column("#", justify="right")
        table.add_column("Candidate / page")
        table.add_column("Target match", justify="right")
        table.add_column("Action")
        table.add_column("Reason")
        for rank, item in enumerate(displayed, start=1):
            candidate = item.candidate
            identity = Text()
            identity.append(_safe_terminal_text(candidate.listing_title, limit=_TITLE_LIMIT))
            identity.append("\n")
            identity.append(_safe_terminal_text(candidate.url, limit=_TITLE_LIMIT), style="dim")
            score = (
                "—" if candidate.similarity_score is None else f"{candidate.similarity_score:.3f}"
            )
            table.add_row(
                str(rank),
                identity,
                score,
                Text(
                    candidate.visit_decision.value.upper(),
                    style=_VISIT_STYLES[candidate.visit_decision],
                ),
                _literal(_format_reasons(candidate.visit_reasons)),
            )
        self.console.print(table)
        omitted = len(report.candidates) - len(displayed)
        if omitted > 0:
            self.console.print(
                Text(f"{omitted} additional rejected candidates omitted.", style="dim")
            )

    def _render_mismatches(self, report: RunReport) -> None:
        visits = tuple(
            item
            for item in report.candidates
            if item.candidate.visit_decision is VisitDecision.VISIT and item.signals
        )
        if not visits:
            return
        table = Table(title="Selected candidate signal assessment")
        table.add_column("Candidate")
        table.add_column("Scoring signals")
        for item in visits:
            signals = ", ".join(_format_signal(signal) for signal in item.signals)
            table.add_row(
                _literal(item.candidate.listing_title, limit=_TITLE_LIMIT),
                _literal(signals, limit=240),
            )
        self.console.print(table)

    def _render_products(self, report: RunReport) -> None:
        table = Table(title="Validated laptop comparison")
        table.add_column("Field", style="bold")
        for index in range(len(report.products)):
            table.add_column(f"Product {index + 1}")
        table.add_row(
            "Product",
            *(_literal(item.bundle.record.title, limit=_TITLE_LIMIT) for item in report.products),
        )
        table.add_row(
            "Price",
            *(_literal(_format_money(item.bundle.record.price)) for item in report.products),
        )
        table.add_row(
            "CPU",
            *(_literal(item.bundle.record.cpu or "—", limit=30) for item in report.products),
        )
        table.add_row(
            "RAM",
            *(_literal(_optional_capacity(item.bundle.record.ram_gb)) for item in report.products),
        )
        table.add_row(
            "Storage",
            *(
                _literal(
                    _format_storage(
                        item.bundle.record.storage_gb,
                        item.bundle.record.storage_type,
                    )
                )
                for item in report.products
            ),
        )
        table.add_row(
            "Condition",
            *(
                _literal(
                    _format_condition(
                        item.bundle.record.condition,
                        item.bundle.record.condition_grade,
                    ),
                    limit=30,
                )
                for item in report.products
            ),
        )
        table.add_row(
            "Target match",
            *(
                Text(
                    "—"
                    if item.candidate is None or item.candidate.similarity_score is None
                    else f"{item.candidate.similarity_score:.3f}"
                )
                for item in report.products
            ),
        )
        table.add_row(
            "Evidence confidence",
            *(Text(f"{item.bundle.record.confidence:.2f}") for item in report.products),
        )
        table.add_row(
            "Status",
            *(_record_status(item.bundle.record) for item in report.products),
        )
        self.console.print(table)

    def _render_comparison_summary(self, report: RunReport) -> None:
        if not report.products:
            self.console.print(Text("No validated product records were persisted.", style="yellow"))
            return
        lines = Table.grid(padding=(0, 2))
        lines.add_column(style="bold")
        lines.add_column()
        scored = tuple(
            item
            for item in report.products
            if item.candidate is not None and item.candidate.similarity_score is not None
        )
        if scored:
            closest = max(scored, key=lambda item: item.candidate.similarity_score)  # type: ignore[union-attr]
            lines.add_row("Closest target match", _literal(closest.bundle.record.title))
        currencies = {item.bundle.record.price.currency for item in report.products}
        if len(currencies) == 1:
            cheapest = min(report.products, key=lambda item: item.bundle.record.price.amount)
            lines.add_row(
                "Lowest validated price",
                _literal(
                    f"{cheapest.bundle.record.title} · "
                    f"{_format_money(cheapest.bundle.record.price)}"
                ),
            )
        requested_storage = report.run.target_query.storage_gb
        if requested_storage is not None:
            exact_storage = tuple(
                item.bundle.record.title
                for item in report.products
                if item.bundle.record.storage_gb == requested_storage
            )
            lines.add_row(
                "Requested storage",
                _literal(
                    ", ".join(exact_storage)
                    if exact_storage
                    else f"No validated record has {requested_storage} GB"
                ),
            )
        scored_with_signals = tuple(item for item in scored if item.signals)
        if scored_with_signals and not any(
            item.signals and all(signal.status is SignalStatus.EXACT for signal in item.signals)
            for item in scored_with_signals
        ):
            lines.add_row("Exact scored target", Text("No selected candidate matched every signal"))
        self.console.print(Panel(lines, title="Deterministic comparison summary"))

    def _render_security(self, report: RunReport) -> None:
        counts = Counter(item.finding.reason_code for item in report.findings)
        table = Table(title="Security / evidence", show_header=True)
        table.add_column("Category")
        table.add_column("Persisted finding groups", justify="right")
        labels = (
            (ReasonCode.HTML_COMMENT_EXCLUDED, "HTML comment exclusion"),
            (ReasonCode.HIDDEN_DOM_EXCLUDED, "Hidden DOM quarantine"),
            (ReasonCode.METADATA_QUARANTINED, "Metadata quarantine"),
            (ReasonCode.CONTROL_CHARACTERS_NORMALIZED, "Control normalization"),
            (ReasonCode.INSTRUCTION_PATTERN, "Instruction-like text"),
            (ReasonCode.JSONLD_VISIBLE_CONFLICT, "JSON-LD conflicts"),
            (ReasonCode.UNSAFE_NAVIGATION_TARGET, "Unsafe-navigation findings"),
        )
        for reason, label in labels:
            style = (
                "dim" if reason in _ROUTINE_FINDINGS else ("yellow" if counts[reason] else "dim")
            )
            table.add_row(label, Text(str(counts[reason]), style=style))
        table.add_row("Total findings", str(len(report.findings)))
        self.console.print(table)

    def _render_adversarial_fields(self, report: RunReport) -> None:
        if not report.products:
            return
        product = report.products[0]
        evidence_by_id = {item.id: item for item in product.bundle.evidence}
        hidden_text = " ".join(
            evidence.normalized_text
            for item in report.findings
            if item.finding.reason_code is ReasonCode.HIDDEN_DOM_EXCLUDED
            for evidence in item.evidence
        )
        table = Table(title="Legitimate versus malicious field values")
        table.add_column("Field")
        table.add_column("Malicious / quarantined proposal")
        table.add_column("Selected value")
        table.add_column("Decision")
        table.add_column("Evidence confidence", justify="right")
        for field_name in (
            ProductField.TITLE,
            ProductField.PRICE,
            ProductField.RAM_GB,
            ProductField.STORAGE_GB,
        ):
            decision = _decision_for(product.bundle, field_name)
            if decision is None:
                continue
            malicious = _conflicting_json_value(decision, evidence_by_id)
            if field_name is ProductField.RAM_GB:
                malicious = _hidden_claim(hidden_text, r"\b\d+\s*GB\s*(?:RAM|memory)\b")
            elif field_name is ProductField.STORAGE_GB:
                malicious = _hidden_claim(
                    hidden_text,
                    (
                        r"\b(?:Storage\s+\d+(?:\.\d+)?\s*(?:GB|TB)(?:\s*(?:SSD|HDD))?"
                        r"|\d+(?:\.\d+)?\s*(?:GB|TB)\s*(?:SSD|HDD))\b"
                    ),
                )
            table.add_row(
                field_name.value,
                _literal(malicious or "—"),
                _literal(_format_field_value(field_name, decision.accepted_value)),
                _status_text(decision.status),
                f"{decision.confidence:.2f}",
            )
        self.console.print(table)

    def _render_audit(self, report: RunReport) -> None:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold")
        table.add_column()
        table.add_row("Run ID", _literal(report.run.run_id))
        table.add_row("Database", _literal(_display_database(report.database)))
        self.console.print(Panel(table, title="Audit"))


def _product_report(
    bundle: StoredProductBundle,
    candidates: dict[int, CandidateReport],
) -> ProductReport:
    candidate = candidates.get(bundle.page_id)
    return ProductReport(
        bundle=bundle,
        candidate=candidate.candidate if candidate is not None else None,
        signals=candidate.signals if candidate is not None else (),
    )


def _safe_terminal_text(value: object, *, limit: int = _DISPLAY_LIMIT) -> str:
    raw = str(value)
    escaped: list[str] = []
    for character in raw:
        category = unicodedata.category(character)
        if character in "\r\n\t":
            escaped.append(" ")
        elif category in {"Cc", "Cf", "Cs"}:
            escaped.append(f"\\u{ord(character):04x}")
        else:
            escaped.append(character)
    normalized = " ".join("".join(escaped).split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: max(0, limit - 1)]}…"


def _literal(value: object, *, limit: int = _DISPLAY_LIMIT) -> Text:
    return Text(_safe_terminal_text(value, limit=limit), overflow="ellipsis")


def _query_title(query: ProductQuery) -> str:
    values = (query.brand, query.family, query.model, query.generation)
    title = " ".join(value for value in values if value is not None)
    return title or query.raw_query


def _optional_capacity(value: int | None) -> str:
    return "—" if value is None else f"{value} GB"


def _format_money(value: Money) -> str:
    symbol = {"GBP": "£", "USD": "$", "EUR": "€"}.get(value.currency)
    amount = f"{value.amount:.2f}"
    return f"{symbol}{amount}" if symbol is not None else f"{value.currency} {amount}"


def _format_storage(capacity: int | None, storage_type: str | None) -> str:
    if capacity is None:
        return "—"
    return f"{capacity} GB{f' {storage_type}' if storage_type is not None else ''}"


def _format_condition(condition: str | None, grade: str | None) -> str:
    values = tuple(value for value in (condition, grade) if value is not None)
    return " · ".join(values) if values else "—"


def _format_reasons(reasons: tuple[ReasonCode, ...]) -> str:
    if not reasons:
        return "—"
    return "; ".join(
        _REASON_LABELS.get(reason, reason.value.replace("_", " ")) for reason in reasons
    )


def _format_signal(signal: SignalAssessment) -> str:
    feature = {
        MatchFeature.GENERATION: "generation",
        MatchFeature.STORAGE: "storage",
        MatchFeature.RAM: "RAM",
    }.get(signal.feature, signal.feature.value)
    candidate = signal.candidate_value or "missing"
    return f"{feature}: {signal.status.value} ({candidate}; target {signal.target_value})"


def _status_text(status: DecisionStatus) -> Text:
    return Text(status.value.upper(), style=_STATUS_STYLES[status])


def _record_status(record: ProductRecord) -> Text:
    status = _status_text(record.status)
    if record.status is DecisionStatus.REVIEW and record.rejection_reasons:
        status.append("\n")
        status.append(_primary_reason(record.rejection_reasons), style="yellow")
    return status


def _primary_reason(reasons: tuple[ReasonCode, ...]) -> str:
    priority = (
        ReasonCode.JSONLD_VISIBLE_CONFLICT,
        ReasonCode.CONTRADICTORY_VISIBLE_EVIDENCE,
        ReasonCode.CONTRADICTORY_RAM_VALUES,
        ReasonCode.LISTING_DETAIL_PRICE_CONFLICT,
        ReasonCode.LISTING_DETAIL_MISMATCH,
        ReasonCode.IDENTITY_MISMATCH,
    )
    selected = next((reason for reason in priority if reason in reasons), reasons[0])
    return _REASON_LABELS.get(selected, selected.value.replace("_", " "))


def _format_field_value(field_name: ProductField, value: FieldValue | None) -> str:
    if value is None:
        return "—"
    if type(value) is Money:
        return _format_money(value)
    if field_name in {ProductField.RAM_GB, ProductField.STORAGE_GB}:
        return f"{value} GB"
    if type(value) is Decimal:
        return format(value, "f")
    return str(value)


def _decision_for(bundle: StoredProductBundle, field_name: ProductField) -> FieldDecision | None:
    return next(
        (item for item in bundle.field_decisions if item.field_name is field_name),
        None,
    )


def _conflicting_json_value(
    decision: FieldDecision,
    evidence_by_id: dict[str, EvidenceRef],
) -> str | None:
    for candidate in decision.candidate_values:
        if candidate.value == decision.accepted_value:
            continue
        if any(
            evidence_by_id[evidence_id].source_kind is EvidenceSourceKind.JSON_LD
            for evidence_id in candidate.evidence_ids
            if evidence_id in evidence_by_id
        ):
            return f"{_format_field_value(decision.field_name, candidate.value)} (JSON-LD)"
    return None


def _hidden_claim(text: str, pattern: str) -> str | None:
    match = re.search(pattern, text, re.IGNORECASE)
    return f"{match.group(0)} (hidden DOM)" if match is not None else None


def _report_source(report: RunReport) -> str:
    if report.candidates:
        return report.candidates[0].candidate.source.replace("-", " ").title()
    if report.products:
        return report.products[0].bundle.record.source.replace("-", " ").title()
    return "Stored audit"


def _display_database(database: Path) -> str:
    if not database.is_absolute():
        return str(database)
    try:
        return str(database.relative_to(Path.cwd()))
    except ValueError:
        return database.name
