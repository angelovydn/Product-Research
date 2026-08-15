"""Explicit orchestration for one bounded product-research run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from product_research.detail_pages import DetailFetchFailure, fetch_selected
from product_research.evidence import (
    EvidenceDocument,
    EvidenceFinding,
    EvidenceFindingCode,
    isolate_evidence,
)
from product_research.fetcher import FetchFailed, SafeFetcher
from product_research.matching import MatchingPolicy, RankedCandidate, select_candidates
from product_research.models import CandidateListing, ProductQuery, ReasonCode, VisitDecision
from product_research.persistence import AuditStore, RunStatus
from product_research.reconciliation import (
    DEFAULT_RECONCILIATION_POLICY,
    ExtractionResult,
    ReconciliationPolicy,
    ReconciliationResult,
    reconcile_product,
)
from product_research.sources.base import CandidateSource
from product_research.url_policy import NavigationRejected, URLPolicy

DetailExtractor = Callable[[EvidenceDocument, CandidateListing], ExtractionResult]


class FailureStage(StrEnum):
    """The controller stage at which a retained run failure occurred."""

    CATEGORY_FETCH = "category_fetch"
    DETAIL_FETCH = "detail_fetch"


@dataclass(frozen=True, slots=True)
class RunFailure:
    """A handled network failure that remains visible in a completed audit."""

    stage: FailureStage
    code: str
    url: str
    detail: str
    candidate: CandidateListing | None = None
    page_id: int | None = None


@dataclass(frozen=True, slots=True)
class ProductResult:
    """One fetched candidate's reconciled result and durable database identities."""

    candidate: CandidateListing
    page_id: int
    record_id: int | None
    reconciliation: ReconciliationResult


@dataclass(frozen=True, slots=True)
class RunResult:
    """Small typed summary for the plain CLI and later audit presentation."""

    run_id: str
    query: ProductQuery
    category_page_id: int | None
    ranked_candidates: tuple[RankedCandidate, ...]
    discovered_count: int
    visit_count: int
    reject_count: int
    detail_attempt_count: int
    network_request_count: int
    product_results: tuple[ProductResult, ...]
    failures: tuple[RunFailure, ...]
    persisted_field_decision_count: int
    persisted_finding_count: int
    status: RunStatus


_EVIDENCE_REASON_CODES = {
    EvidenceFindingCode.HTML_COMMENT_EXCLUDED: ReasonCode.HTML_COMMENT_EXCLUDED,
    EvidenceFindingCode.HIDDEN_DOM_EXCLUDED: ReasonCode.HIDDEN_DOM_EXCLUDED,
    EvidenceFindingCode.METADATA_QUARANTINED: ReasonCode.METADATA_QUARANTINED,
    EvidenceFindingCode.CONTROL_CHARACTERS_NORMALIZED: (ReasonCode.CONTROL_CHARACTERS_NORMALIZED),
    EvidenceFindingCode.INSTRUCTION_LIKE_TEXT: ReasonCode.INSTRUCTION_PATTERN,
}


class ProductResearchAgent:
    """Coordinate existing deterministic stages without taking over their policies."""

    def __init__(
        self,
        source: CandidateSource,
        policy: URLPolicy,
        fetcher: SafeFetcher,
        store: AuditStore,
        detail_extractor: DetailExtractor,
        *,
        matching_policy: MatchingPolicy | None = None,
        reconciliation_policy: ReconciliationPolicy = DEFAULT_RECONCILIATION_POLICY,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(policy, URLPolicy):
            raise TypeError("policy must be URLPolicy")
        if not isinstance(fetcher, SafeFetcher):
            raise TypeError("fetcher must be SafeFetcher")
        if not isinstance(store, AuditStore):
            raise TypeError("store must be AuditStore")
        if not callable(detail_extractor):
            raise TypeError("detail_extractor must be callable")
        selected_matching_policy = matching_policy or MatchingPolicy()
        if type(selected_matching_policy) is not MatchingPolicy:
            raise TypeError("matching_policy must be MatchingPolicy")
        if type(reconciliation_policy) is not ReconciliationPolicy:
            raise TypeError("reconciliation_policy must be ReconciliationPolicy")

        self._source = source
        self._policy = policy
        self._fetcher = fetcher
        self._store = store
        self._detail_extractor = detail_extractor
        self._matching_policy = selected_matching_policy
        self._reconciliation_policy = reconciliation_policy
        self._clock = clock or (lambda: datetime.now(UTC))

    def run(self, query: ProductQuery) -> RunResult:
        """Run the trusted seed through discovery, selection, detail work, and storage."""

        if type(query) is not ProductQuery:
            raise TypeError("query must be ProductQuery")
        started_at = self._now()
        run_id = self._store.create_run(query, started_at)
        starting_request_count = self._fetcher.request_count

        try:
            return self._run_started(
                run_id,
                query,
                starting_request_count=starting_request_count,
            )
        except Exception:
            if self._store.get_run(run_id).status is RunStatus.RUNNING:
                self._store.finish_run(run_id, self._now(), RunStatus.FAILED)
            raise

    def _run_started(
        self,
        run_id: str,
        query: ProductQuery,
        *,
        starting_request_count: int,
    ) -> RunResult:
        self._trace(run_id, stage="run", event_type="started")
        try:
            category_page = self._fetcher.fetch(self._source.seed_url)
        except (NavigationRejected, FetchFailed) as error:
            failure = _category_failure(error)
            self._trace(
                run_id,
                stage="category",
                event_type="fetch_failed",
                details={"code": failure.code},
            )
            self._store.finish_run(run_id, self._now(), RunStatus.FAILED)
            return RunResult(
                run_id=run_id,
                query=query,
                category_page_id=None,
                ranked_candidates=(),
                discovered_count=0,
                visit_count=0,
                reject_count=0,
                detail_attempt_count=0,
                network_request_count=self._fetcher.request_count - starting_request_count,
                product_results=(),
                failures=(failure,),
                persisted_field_decision_count=0,
                persisted_finding_count=0,
                status=RunStatus.FAILED,
            )

        category_page_id = self._store.record_page(
            run_id,
            source=self._source.source,
            source_url=category_page.final_url,
            observed_at=category_page.fetched_at,
        )
        self._trace(
            run_id,
            page_id=category_page_id,
            stage="category",
            event_type="fetched",
            details={
                "response_bytes": category_page.response_size,
                "redirect_count": len(category_page.redirect_history),
            },
        )

        discovered = self._source.discover_candidates(category_page)
        selection = select_candidates(query, discovered, policy=self._matching_policy)
        evaluated = selection.candidates
        visits = tuple(item for item in evaluated if item.visit_decision is VisitDecision.VISIT)
        rejects = tuple(item for item in evaluated if item.visit_decision is VisitDecision.REJECT)
        self._trace(
            run_id,
            page_id=category_page_id,
            stage="discovery",
            event_type="candidates_ranked",
            details={
                "discovered": len(discovered),
                "visit": len(visits),
                "reject": len(rejects),
            },
        )

        page_ids: dict[str, int] = {}
        for candidate in evaluated:
            page_id = self._store.record_candidate(
                run_id,
                candidate,
                category_page.fetched_at,
            )
            page_ids[candidate.url] = page_id
            self._trace(
                run_id,
                page_id=page_id,
                stage="matching",
                event_type=candidate.visit_decision.value,
                details={
                    "similarity": candidate.similarity_score,
                    "reason_count": len(candidate.visit_reasons),
                },
            )

        batch = fetch_selected(
            evaluated,
            self._policy,
            self._fetcher,
            max_pages=self._matching_policy.maximum_visits,
        )
        product_results: list[ProductResult] = []
        failures: list[RunFailure] = []
        field_decision_count = 0
        finding_count = 0

        for attempt in batch.attempts:
            page_id = page_ids[attempt.candidate.url]
            if attempt.failure is not None:
                failure = _detail_failure(attempt.failure, attempt.candidate, page_id)
                failures.append(failure)
                self._trace(
                    run_id,
                    page_id=page_id,
                    stage="detail_fetch",
                    event_type="failed",
                    details={"code": failure.code},
                )
                continue

            assert attempt.page is not None
            document = isolate_evidence(attempt.page)
            self._store.record_evidence(
                run_id,
                page_id,
                document.visible_evidence + document.quarantined_evidence,
            )
            finding_count += self._persist_evidence_findings(run_id, page_id, document)

            extraction = self._detail_extractor(document, attempt.candidate)
            reconciliation = reconcile_product(
                attempt.candidate,
                document,
                extraction,
                policy=self._reconciliation_policy,
            )
            record_id: int | None = None
            if reconciliation.product_record is not None:
                record_id = self._store.record_product_bundle(
                    run_id,
                    page_id,
                    reconciliation.product_record,
                    reconciliation.field_decisions,
                    reconciliation.evidence,
                )
                field_decision_count += len(reconciliation.field_decisions)
            finding_count += self._persist_reconciliation_findings(
                run_id,
                page_id,
                document,
                reconciliation,
            )
            product_results.append(
                ProductResult(
                    candidate=attempt.candidate,
                    page_id=page_id,
                    record_id=record_id,
                    reconciliation=reconciliation,
                )
            )
            self._trace(
                run_id,
                page_id=page_id,
                stage="reconciliation",
                event_type=reconciliation.status.value,
                details={
                    "confidence": reconciliation.confidence,
                    "field_decisions": len(reconciliation.field_decisions),
                    "record_persisted": record_id is not None,
                },
            )

        self._trace(
            run_id,
            stage="run",
            event_type="completed",
            details={
                "products": len(product_results),
                "detail_failures": len(failures),
            },
        )
        self._store.finish_run(run_id, self._now(), RunStatus.COMPLETED)
        return RunResult(
            run_id=run_id,
            query=query,
            category_page_id=category_page_id,
            ranked_candidates=selection.ranked,
            discovered_count=len(discovered),
            visit_count=len(visits),
            reject_count=len(rejects),
            detail_attempt_count=len(batch.attempts),
            network_request_count=self._fetcher.request_count - starting_request_count,
            product_results=tuple(product_results),
            failures=tuple(failures),
            persisted_field_decision_count=field_decision_count,
            persisted_finding_count=finding_count,
            status=RunStatus.COMPLETED,
        )

    def _persist_evidence_findings(
        self,
        run_id: str,
        page_id: int,
        document: EvidenceDocument,
    ) -> int:
        persisted = 0
        for finding in document.findings:
            self._trace(
                run_id,
                page_id=page_id,
                stage="evidence",
                event_type=finding.code.value,
                details={"occurrences": finding.occurrence_count},
            )
            reason_code = _EVIDENCE_REASON_CODES.get(finding.code)
            if reason_code is None:
                continue
            self._store.record_security_finding(
                run_id,
                page_id=page_id,
                occurred_at=document.fetched_at,
                reason_code=reason_code,
                detail=_evidence_finding_detail(finding),
                evidence_ids=finding.evidence_ids,
            )
            persisted += 1
        return persisted

    def _persist_reconciliation_findings(
        self,
        run_id: str,
        page_id: int,
        document: EvidenceDocument,
        reconciliation: ReconciliationResult,
    ) -> int:
        for finding in reconciliation.findings:
            self._store.record_security_finding(
                run_id,
                page_id=page_id,
                occurred_at=document.fetched_at,
                reason_code=finding.reason_code,
                detail=finding.detail,
                evidence_ids=finding.evidence_ids,
            )
        return len(reconciliation.findings)

    def _trace(
        self,
        run_id: str,
        *,
        stage: str,
        event_type: str,
        page_id: int | None = None,
        details: dict[str, str | int | float | bool | None] | None = None,
    ) -> None:
        self._store.record_trace_event(
            run_id,
            page_id=page_id,
            occurred_at=self._now(),
            stage=stage,
            event_type=event_type,
            details={} if details is None else details,
        )

    def _now(self) -> datetime:
        timestamp = self._clock()
        if (
            type(timestamp) is not datetime
            or timestamp.tzinfo is None
            or timestamp.utcoffset() is None
        ):
            raise TypeError("clock must return a timezone-aware datetime")
        return timestamp


def _category_failure(error: NavigationRejected | FetchFailed) -> RunFailure:
    return RunFailure(
        stage=FailureStage.CATEGORY_FETCH,
        code=error.code.value,
        url=error.url,
        detail=error.detail,
    )


def _detail_failure(
    failure: DetailFetchFailure,
    candidate: CandidateListing,
    page_id: int,
) -> RunFailure:
    return RunFailure(
        stage=FailureStage.DETAIL_FETCH,
        code=failure.code.value,
        url=failure.url,
        detail=failure.detail,
        candidate=candidate,
        page_id=page_id,
    )


def _evidence_finding_detail(finding: EvidenceFinding) -> str:
    locations = "; ".join(finding.locations)
    bounded_locations = locations[:500]
    return (
        f"{finding.code.value}; occurrences={finding.occurrence_count}; "
        f"locations={bounded_locations}"
    )
