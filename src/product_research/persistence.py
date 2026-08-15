"""Narrow SQLite persistence API for auditable research runs."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import Self
from uuid import uuid4

from product_research.models import (
    CandidateListing,
    DecisionStatus,
    EvidenceRef,
    EvidenceSourceKind,
    FieldCandidate,
    FieldDecision,
    FieldValue,
    Money,
    ProductField,
    ProductQuery,
    ProductRecord,
    ReasonCode,
    VisitDecision,
)
from product_research.schema import (
    MIGRATION_1_TO_2_SQL,
    MIGRATION_2_TO_3_SQL,
    SCHEMA_SQL,
    SCHEMA_VERSION,
)

JsonScalar = str | int | float | bool | None


class RunStatus(StrEnum):
    """Lifecycle state for a research run."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class StoredRun:
    """A run reconstructed from SQLite."""

    run_id: str
    started_at: datetime
    finished_at: datetime | None
    target_query: ProductQuery
    status: RunStatus


@dataclass(frozen=True, slots=True)
class StoredCandidate:
    """A candidate decision and its page observation metadata."""

    page_id: int
    candidate_decision_id: int
    run_id: str
    observed_at: datetime
    candidate: CandidateListing


@dataclass(frozen=True, slots=True)
class StoredProductBundle:
    """A product record plus the decisions and evidence that support it."""

    record_id: int
    page_id: int
    record: ProductRecord
    field_decisions: tuple[FieldDecision, ...]
    evidence: tuple[EvidenceRef, ...]


@dataclass(frozen=True, slots=True)
class StoredSecurityFinding:
    """A structured warning tied to a run and optionally a page/evidence."""

    finding_id: int
    run_id: str
    page_id: int | None
    occurred_at: datetime
    reason_code: ReasonCode
    detail: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StoredTraceEvent:
    """A persisted event for a later terminal audit trace."""

    trace_event_id: int
    run_id: str
    page_id: int | None
    occurred_at: datetime
    stage: str
    event_type: str
    message: str | None
    details: Mapping[str, JsonScalar]


class AuditStore:
    """Own a SQLite connection and explicit persistence operations."""

    def __init__(self, database: str | Path) -> None:
        self._connection = sqlite3.connect(str(database), isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        if self._connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            self._connection.close()
            raise RuntimeError("SQLite foreign-key enforcement could not be enabled")
        try:
            self.initialize()
        except Exception:
            self._connection.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def schema_version(self) -> int:
        """Return the database schema version."""

        return int(self._connection.execute("PRAGMA user_version").fetchone()[0])

    @property
    def foreign_keys_enabled(self) -> bool:
        """Report whether this connection enforces foreign keys."""

        return bool(self._connection.execute("PRAGMA foreign_keys").fetchone()[0])

    def initialize(self) -> None:
        """Create or explicitly migrate the schema and reject unknown versions."""

        version = self.schema_version
        if version not in {0, 1, 2, SCHEMA_VERSION}:
            raise RuntimeError(
                f"unsupported SQLite schema version {version}; expected 0 through {SCHEMA_VERSION}"
            )
        try:
            if version == 1:
                self._connection.executescript(MIGRATION_1_TO_2_SQL)
                version = 2
            if version == 2:
                self._connection.executescript(MIGRATION_2_TO_3_SQL)
            self._connection.executescript(SCHEMA_SQL)
        except Exception:
            if self._connection.in_transaction:
                self._connection.rollback()
            raise

    def close(self) -> None:
        """Close the underlying connection."""

        self._connection.close()

    def create_run(
        self,
        target_query: ProductQuery,
        started_at: datetime,
        *,
        run_id: str | None = None,
    ) -> str:
        """Persist a new running research session and return its ID."""

        _require_exact_type(target_query, ProductQuery, "target_query")
        _validate_datetime(started_at, "started_at")
        new_run_id = str(uuid4()) if run_id is None else run_id
        _validate_text(new_run_id, "run_id")
        with self._transaction():
            self._connection.execute(
                """
                INSERT INTO runs (
                    run_id, started_at, finished_at, target_query_json, status
                ) VALUES (?, ?, NULL, ?, ?)
                """,
                (
                    new_run_id,
                    _serialize_datetime(started_at),
                    _encode_product_query(target_query),
                    RunStatus.RUNNING.value,
                ),
            )
        return new_run_id

    def finish_run(
        self,
        run_id: str,
        finished_at: datetime,
        status: RunStatus,
    ) -> None:
        """Finish an existing run as completed or failed."""

        _validate_text(run_id, "run_id")
        _validate_datetime(finished_at, "finished_at")
        _require_exact_type(status, RunStatus, "status")
        if status is RunStatus.RUNNING:
            raise ValueError("a finished run must be completed or failed")

        with self._transaction():
            row = self._connection.execute(
                "SELECT started_at, status FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown run_id: {run_id}")
            if RunStatus(row["status"]) is not RunStatus.RUNNING:
                raise ValueError("a finished run cannot be finished again")
            if finished_at < _deserialize_datetime(row["started_at"]):
                raise ValueError("finished_at must not precede started_at")
            self._connection.execute(
                "UPDATE runs SET finished_at = ?, status = ? WHERE run_id = ?",
                (_serialize_datetime(finished_at), status.value, run_id),
            )

    def get_run(self, run_id: str) -> StoredRun:
        """Load a run and reconstruct its query and enums."""

        _validate_text(run_id, "run_id")
        row = self._connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run_id: {run_id}")
        return StoredRun(
            run_id=row["run_id"],
            started_at=_deserialize_datetime(row["started_at"]),
            finished_at=(
                _deserialize_datetime(row["finished_at"])
                if row["finished_at"] is not None
                else None
            ),
            target_query=_decode_product_query(row["target_query_json"]),
            status=RunStatus(row["status"]),
        )

    def get_latest_run_id(self) -> str | None:
        """Return the most recently started run ID without changing database state."""

        row = self._connection.execute(
            """
            SELECT run_id
            FROM runs
            ORDER BY started_at DESC, rowid DESC
            LIMIT 1
            """
        ).fetchone()
        return None if row is None else str(row["run_id"])

    def record_page(
        self,
        run_id: str,
        *,
        source: str,
        source_url: str,
        observed_at: datetime,
    ) -> int:
        """Record a page observation without fetching or interpreting it."""

        _validate_page_input(run_id, source, source_url, observed_at)
        with self._transaction():
            return self._insert_page(run_id, source, source_url, observed_at)

    def record_candidate(
        self,
        run_id: str,
        candidate: CandidateListing,
        observed_at: datetime,
    ) -> int:
        """Atomically persist a candidate page, decision, and listing evidence."""

        _validate_text(run_id, "run_id")
        _require_exact_type(candidate, CandidateListing, "candidate")
        _validate_datetime(observed_at, "observed_at")

        price_amount, price_currency = _money_columns(candidate.listing_price)
        with self._transaction():
            page_id = self._insert_page(run_id, candidate.source, candidate.url, observed_at)
            cursor = self._connection.execute(
                """
                INSERT INTO candidate_decisions (
                    page_id, listing_title, listing_price_amount,
                    listing_price_currency, listing_condition, listing_specs_json,
                    similarity_score, visit_decision, reason_codes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    page_id,
                    candidate.listing_title,
                    price_amount,
                    price_currency,
                    candidate.listing_condition,
                    _stable_json(dict(candidate.listing_specs)),
                    candidate.similarity_score,
                    candidate.visit_decision.value,
                    _encode_reason_codes(candidate.visit_reasons),
                ),
            )
            decision_id = int(cursor.lastrowid)
            for position, evidence in enumerate(candidate.parent_evidence):
                evidence_pk = self._store_evidence(run_id, evidence)
                self._connection.execute(
                    """
                    INSERT INTO candidate_decision_evidence (
                        candidate_decision_id, evidence_pk, position
                    ) VALUES (?, ?, ?)
                    """,
                    (decision_id, evidence_pk, position),
                )
        return page_id

    def record_evidence(
        self,
        run_id: str,
        page_id: int,
        evidence: tuple[EvidenceRef, ...],
    ) -> None:
        """Persist isolated page evidence before decisions or findings cite it."""

        _validate_text(run_id, "run_id")
        _validate_identifier(page_id, "page_id")
        _validate_model_tuple(evidence, EvidenceRef, "evidence")
        _index_evidence(evidence)
        with self._transaction():
            page = self._page_in_run(run_id, page_id)
            if any(item.page_url != page["source_url"] for item in evidence):
                raise ValueError("evidence must belong to its observed page")
            for item in evidence:
                self._store_evidence(run_id, item)

    def load_candidate(self, page_id: int) -> StoredCandidate:
        """Load a candidate decision as the application domain model."""

        _validate_identifier(page_id, "page_id")
        row = self._connection.execute(
            """
            SELECT
                p.page_id, p.run_id, p.source, p.source_url, p.observed_at,
                c.candidate_decision_id, c.listing_title,
                c.listing_price_amount, c.listing_price_currency,
                c.listing_condition, c.listing_specs_json, c.similarity_score,
                c.visit_decision, c.reason_codes_json
            FROM pages AS p
            JOIN candidate_decisions AS c ON c.page_id = p.page_id
            WHERE p.page_id = ?
            """,
            (page_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"no candidate decision for page_id: {page_id}")

        evidence = tuple(
            _evidence_from_row(evidence_row)
            for evidence_row in self._connection.execute(
                """
                SELECT e.*
                FROM candidate_decision_evidence AS link
                JOIN evidence AS e ON e.evidence_pk = link.evidence_pk
                WHERE link.candidate_decision_id = ?
                ORDER BY link.position
                """,
                (row["candidate_decision_id"],),
            )
        )
        listing_price = _money_from_columns(
            row["listing_price_amount"], row["listing_price_currency"]
        )
        candidate = CandidateListing(
            source=row["source"],
            url=row["source_url"],
            listing_title=row["listing_title"],
            parent_evidence=evidence,
            listing_price=listing_price,
            listing_condition=row["listing_condition"],
            listing_specs=_decode_string_mapping(row["listing_specs_json"]),
            similarity_score=(
                float(row["similarity_score"]) if row["similarity_score"] is not None else None
            ),
            visit_decision=VisitDecision(row["visit_decision"]),
            visit_reasons=_decode_reason_codes(row["reason_codes_json"]),
        )
        return StoredCandidate(
            page_id=row["page_id"],
            candidate_decision_id=row["candidate_decision_id"],
            run_id=row["run_id"],
            observed_at=_deserialize_datetime(row["observed_at"]),
            candidate=candidate,
        )

    def list_candidate_page_ids(self, run_id: str) -> tuple[int, ...]:
        """List every persisted candidate decision for a run in page order."""

        _validate_text(run_id, "run_id")
        return tuple(
            row["page_id"]
            for row in self._connection.execute(
                """
                SELECT p.page_id
                FROM pages AS p
                JOIN candidate_decisions AS c ON c.page_id = p.page_id
                WHERE p.run_id = ?
                ORDER BY p.page_id
                """,
                (run_id,),
            )
        )

    def record_product_bundle(
        self,
        run_id: str,
        page_id: int,
        record: ProductRecord,
        field_decisions: tuple[FieldDecision, ...],
        evidence: tuple[EvidenceRef, ...],
    ) -> int:
        """Atomically persist a product, its field decisions, and all cited evidence."""

        _validate_text(run_id, "run_id")
        _validate_identifier(page_id, "page_id")
        _require_exact_type(record, ProductRecord, "record")
        _validate_model_tuple(field_decisions, FieldDecision, "field_decisions")
        _validate_model_tuple(evidence, EvidenceRef, "evidence")
        evidence_by_id = _index_evidence(evidence)
        required_evidence_ids = {
            evidence_id
            for decision in field_decisions
            for candidate in decision.candidate_values
            for evidence_id in candidate.evidence_ids
        }
        if set(evidence_by_id) != required_evidence_ids:
            raise ValueError("evidence must contain exactly the IDs referenced by field candidates")

        shipping_amount, shipping_currency = _money_columns(record.shipping_price)
        with self._transaction():
            page = self._page_in_run(run_id, page_id)
            if page["source"] != record.source or page["source_url"] != record.source_url:
                raise ValueError("the product record must match its observed page")

            cursor = self._connection.execute(
                """
                INSERT INTO product_records (
                    page_id, fetched_at, title, brand, model, price_amount,
                    price_currency, condition, condition_grade, seller, shipping_price_amount,
                    shipping_price_currency, availability, cpu, ram_gb, storage_gb,
                    storage_type, screen_inches, operating_system, confidence, status,
                    rejection_reasons_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    page_id,
                    _serialize_datetime(record.fetched_at),
                    record.title,
                    record.brand,
                    record.model,
                    str(record.price.amount),
                    record.price.currency,
                    record.condition,
                    record.condition_grade,
                    record.seller,
                    shipping_amount,
                    shipping_currency,
                    record.availability,
                    record.cpu,
                    record.ram_gb,
                    record.storage_gb,
                    record.storage_type,
                    str(record.screen_inches) if record.screen_inches is not None else None,
                    record.operating_system,
                    record.confidence,
                    record.status.value,
                    _encode_reason_codes(record.rejection_reasons),
                ),
            )
            record_id = int(cursor.lastrowid)
            evidence_pks = {
                evidence_id: self._store_evidence(run_id, evidence_item)
                for evidence_id, evidence_item in evidence_by_id.items()
            }
            for decision in field_decisions:
                self._insert_field_decision(record_id, decision, evidence_pks)
        return record_id

    def load_product_bundle(self, record_id: int) -> StoredProductBundle:
        """Reconstruct a product record, its decisions, and supporting evidence."""

        _validate_identifier(record_id, "record_id")
        row = self._connection.execute(
            """
            SELECT
                r.*, p.source AS page_source, p.source_url AS page_source_url
            FROM product_records AS r
            JOIN pages AS p ON p.page_id = r.page_id
            WHERE r.record_id = ?
            """,
            (record_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown record_id: {record_id}")

        record = _product_record_from_row(row)
        decisions = tuple(
            self._field_decision_from_row(decision_row)
            for decision_row in self._connection.execute(
                """
                SELECT * FROM field_decisions
                WHERE record_id = ?
                ORDER BY field_decision_id
                """,
                (record_id,),
            )
        )
        evidence = tuple(
            _evidence_from_row(evidence_row)
            for evidence_row in self._connection.execute(
                """
                SELECT DISTINCT e.*
                FROM field_decisions AS d
                JOIN field_decision_evidence AS link
                    ON link.field_decision_id = d.field_decision_id
                JOIN evidence AS e ON e.evidence_pk = link.evidence_pk
                WHERE d.record_id = ?
                ORDER BY e.evidence_pk
                """,
                (record_id,),
            )
        )
        return StoredProductBundle(
            record_id=record_id,
            page_id=row["page_id"],
            record=record,
            field_decisions=decisions,
            evidence=evidence,
        )

    def list_product_record_ids(self, run_id: str) -> tuple[int, ...]:
        """List product record IDs for a run in insertion order."""

        _validate_text(run_id, "run_id")
        return tuple(
            row["record_id"]
            for row in self._connection.execute(
                """
                SELECT r.record_id
                FROM product_records AS r
                JOIN pages AS p ON p.page_id = r.page_id
                WHERE p.run_id = ?
                ORDER BY r.record_id
                """,
                (run_id,),
            )
        )

    def get_evidence(self, run_id: str, evidence_id: str) -> EvidenceRef:
        """Load one evidence item by its run-scoped external ID."""

        _validate_text(run_id, "run_id")
        _validate_text(evidence_id, "evidence_id")
        row = self._connection.execute(
            "SELECT * FROM evidence WHERE run_id = ? AND evidence_id = ?",
            (run_id, evidence_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown evidence_id for run {run_id}: {evidence_id}")
        return _evidence_from_row(row)

    def record_security_finding(
        self,
        run_id: str,
        *,
        occurred_at: datetime,
        reason_code: ReasonCode,
        detail: str,
        page_id: int | None = None,
        evidence_ids: tuple[str, ...] = (),
    ) -> int:
        """Persist a structured warning without interpreting its untrusted detail."""

        _validate_text(run_id, "run_id")
        _validate_datetime(occurred_at, "occurred_at")
        _require_exact_type(reason_code, ReasonCode, "reason_code")
        _validate_text(detail, "detail")
        _validate_optional_identifier(page_id, "page_id")
        _validate_text_tuple(evidence_ids, "evidence_ids")

        with self._transaction():
            if page_id is not None:
                self._page_in_run(run_id, page_id)
            evidence_pks = self._resolve_evidence_pks(run_id, evidence_ids)
            cursor = self._connection.execute(
                """
                INSERT INTO security_findings (
                    run_id, page_id, occurred_at, reason_code, detail
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    page_id,
                    _serialize_datetime(occurred_at),
                    reason_code.value,
                    detail,
                ),
            )
            finding_id = int(cursor.lastrowid)
            for position, evidence_id in enumerate(evidence_ids):
                self._connection.execute(
                    """
                    INSERT INTO security_finding_evidence (
                        finding_id, evidence_pk, position
                    ) VALUES (?, ?, ?)
                    """,
                    (finding_id, evidence_pks[evidence_id], position),
                )
        return finding_id

    def list_security_findings(self, run_id: str) -> tuple[StoredSecurityFinding, ...]:
        """Load structured findings for a run."""

        _validate_text(run_id, "run_id")
        findings: list[StoredSecurityFinding] = []
        for row in self._connection.execute(
            """
            SELECT * FROM security_findings
            WHERE run_id = ?
            ORDER BY finding_id
            """,
            (run_id,),
        ):
            evidence_ids = tuple(
                evidence_row["evidence_id"]
                for evidence_row in self._connection.execute(
                    """
                    SELECT e.evidence_id
                    FROM security_finding_evidence AS link
                    JOIN evidence AS e ON e.evidence_pk = link.evidence_pk
                    WHERE link.finding_id = ?
                    ORDER BY link.position
                    """,
                    (row["finding_id"],),
                )
            )
            findings.append(
                StoredSecurityFinding(
                    finding_id=row["finding_id"],
                    run_id=row["run_id"],
                    page_id=row["page_id"],
                    occurred_at=_deserialize_datetime(row["occurred_at"]),
                    reason_code=ReasonCode(row["reason_code"]),
                    detail=row["detail"],
                    evidence_ids=evidence_ids,
                )
            )
        return tuple(findings)

    def record_trace_event(
        self,
        run_id: str,
        *,
        occurred_at: datetime,
        stage: str,
        event_type: str,
        message: str | None = None,
        page_id: int | None = None,
        details: Mapping[str, JsonScalar] | None = None,
    ) -> int:
        """Persist one structured audit-trace event."""

        _validate_text(run_id, "run_id")
        _validate_datetime(occurred_at, "occurred_at")
        _validate_text(stage, "stage")
        _validate_text(event_type, "event_type")
        if message is not None:
            _validate_text(message, "message")
        _validate_optional_identifier(page_id, "page_id")
        details_json = _encode_details({} if details is None else details)

        with self._transaction():
            if page_id is not None:
                self._page_in_run(run_id, page_id)
            cursor = self._connection.execute(
                """
                INSERT INTO trace_events (
                    run_id, page_id, occurred_at, stage, event_type, message, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    page_id,
                    _serialize_datetime(occurred_at),
                    stage,
                    event_type,
                    message,
                    details_json,
                ),
            )
        return int(cursor.lastrowid)

    def list_trace_events(self, run_id: str) -> tuple[StoredTraceEvent, ...]:
        """Load trace events for a run in insertion order."""

        _validate_text(run_id, "run_id")
        return tuple(
            StoredTraceEvent(
                trace_event_id=row["trace_event_id"],
                run_id=row["run_id"],
                page_id=row["page_id"],
                occurred_at=_deserialize_datetime(row["occurred_at"]),
                stage=row["stage"],
                event_type=row["event_type"],
                message=row["message"],
                details=_decode_details(row["details_json"]),
            )
            for row in self._connection.execute(
                """
                SELECT * FROM trace_events
                WHERE run_id = ?
                ORDER BY trace_event_id
                """,
                (run_id,),
            )
        )

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except Exception:
            self._connection.rollback()
            raise
        else:
            self._connection.commit()

    def _insert_page(
        self,
        run_id: str,
        source: str,
        source_url: str,
        observed_at: datetime,
    ) -> int:
        cursor = self._connection.execute(
            """
            INSERT INTO pages (run_id, source, source_url, observed_at)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, source, source_url, _serialize_datetime(observed_at)),
        )
        return int(cursor.lastrowid)

    def _page_in_run(self, run_id: str, page_id: int) -> sqlite3.Row:
        row = self._connection.execute(
            """
            SELECT source, source_url FROM pages
            WHERE page_id = ? AND run_id = ?
            """,
            (page_id, run_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"page_id {page_id} does not belong to run {run_id}")
        return row

    def _store_evidence(self, run_id: str, evidence: EvidenceRef) -> int:
        existing = self._connection.execute(
            "SELECT * FROM evidence WHERE run_id = ? AND evidence_id = ?",
            (run_id, evidence.id),
        ).fetchone()
        if existing is not None:
            if _evidence_from_row(existing) != evidence:
                raise ValueError(f"evidence ID {evidence.id!r} was reused with different content")
            return int(existing["evidence_pk"])

        cursor = self._connection.execute(
            """
            INSERT INTO evidence (
                run_id, evidence_id, page_url, source_kind, selector_or_path,
                raw_text, normalized_text, visible
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                evidence.id,
                evidence.page_url,
                evidence.source_kind.value,
                evidence.selector_or_path,
                evidence.raw_text,
                evidence.normalized_text,
                int(evidence.visible),
            ),
        )
        return int(cursor.lastrowid)

    def _insert_field_decision(
        self,
        record_id: int,
        decision: FieldDecision,
        evidence_pks: Mapping[str, int],
    ) -> None:
        cursor = self._connection.execute(
            """
            INSERT INTO field_decisions (
                record_id, field_name, candidate_values_json, accepted_value_json,
                confidence, status, reason_codes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                decision.field_name.value,
                _encode_field_candidates(decision.candidate_values),
                (
                    _stable_json(_encode_field_value(decision.accepted_value))
                    if decision.accepted_value is not None
                    else None
                ),
                decision.confidence,
                decision.status.value,
                _encode_reason_codes(decision.reason_codes),
            ),
        )
        field_decision_id = int(cursor.lastrowid)
        selected_ids = set(decision.evidence_ids)
        selected_positions = {
            evidence_id: position for position, evidence_id in enumerate(decision.evidence_ids)
        }
        for position, evidence_id in enumerate(_ordered_candidate_evidence_ids(decision)):
            self._connection.execute(
                """
                INSERT INTO field_decision_evidence (
                    field_decision_id, evidence_pk, selected, position, selected_position
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    field_decision_id,
                    evidence_pks[evidence_id],
                    int(evidence_id in selected_ids),
                    position,
                    selected_positions.get(evidence_id),
                ),
            )

    def _field_decision_from_row(self, row: sqlite3.Row) -> FieldDecision:
        selected_evidence_ids = tuple(
            evidence_row["evidence_id"]
            for evidence_row in self._connection.execute(
                """
                SELECT e.evidence_id
                FROM field_decision_evidence AS link
                JOIN evidence AS e ON e.evidence_pk = link.evidence_pk
                WHERE link.field_decision_id = ? AND link.selected = 1
                ORDER BY link.selected_position
                """,
                (row["field_decision_id"],),
            )
        )
        accepted_value = (
            _decode_field_value(_load_json(row["accepted_value_json"]))
            if row["accepted_value_json"] is not None
            else None
        )
        return FieldDecision(
            field_name=ProductField(row["field_name"]),
            candidate_values=_decode_field_candidates(row["candidate_values_json"]),
            accepted_value=accepted_value,
            confidence=float(row["confidence"]),
            status=DecisionStatus(row["status"]),
            reason_codes=_decode_reason_codes(row["reason_codes_json"]),
            evidence_ids=selected_evidence_ids,
        )

    def _resolve_evidence_pks(self, run_id: str, evidence_ids: tuple[str, ...]) -> dict[str, int]:
        resolved: dict[str, int] = {}
        for evidence_id in evidence_ids:
            row = self._connection.execute(
                """
                SELECT evidence_pk FROM evidence
                WHERE run_id = ? AND evidence_id = ?
                """,
                (run_id, evidence_id),
            ).fetchone()
            if row is None:
                raise ValueError(f"unknown evidence_id for run {run_id}: {evidence_id}")
            resolved[evidence_id] = int(row["evidence_pk"])
        return resolved


def _require_exact_type(value: object, expected_type: type, name: str) -> None:
    if type(value) is not expected_type:
        raise TypeError(f"{name} must be {expected_type.__name__}")


def _validate_text(value: object, name: str) -> None:
    _require_exact_type(value, str, name)
    if not value.strip():
        raise ValueError(f"{name} must not be blank")


def _validate_datetime(value: object, name: str) -> None:
    _require_exact_type(value, datetime, name)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def _validate_identifier(value: object, name: str) -> None:
    _require_exact_type(value, int, name)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def _validate_optional_identifier(value: object, name: str) -> None:
    if value is not None:
        _validate_identifier(value, name)


def _validate_text_tuple(value: object, name: str) -> None:
    _require_exact_type(value, tuple, name)
    seen: set[str] = set()
    for item in value:
        _validate_text(item, f"{name} item")
        if item in seen:
            raise ValueError(f"{name} must not contain duplicates")
        seen.add(item)


def _validate_model_tuple(value: object, item_type: type, name: str) -> None:
    _require_exact_type(value, tuple, name)
    if any(type(item) is not item_type for item in value):
        raise TypeError(f"every {name} item must be {item_type.__name__}")


def _validate_page_input(
    run_id: str,
    source: str,
    source_url: str,
    observed_at: datetime,
) -> None:
    _validate_text(run_id, "run_id")
    _validate_text(source, "source")
    _validate_text(source_url, "source_url")
    _validate_datetime(observed_at, "observed_at")


def _serialize_datetime(value: datetime) -> str:
    _validate_datetime(value, "datetime")
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _deserialize_datetime(value: str) -> datetime:
    _validate_text(value, "stored datetime")
    parsed = datetime.fromisoformat(value)
    _validate_datetime(parsed, "stored datetime")
    return parsed


def _stable_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _load_json(value: str) -> object:
    _validate_text(value, "stored JSON")
    return json.loads(value)


def _encode_product_query(query: ProductQuery) -> str:
    return _stable_json(
        {
            "brand": query.brand,
            "condition_preferences": list(query.condition_preferences),
            "family": query.family,
            "generation": query.generation,
            "model": query.model,
            "ram_gb": query.ram_gb,
            "raw_query": query.raw_query,
            "storage_gb": query.storage_gb,
        }
    )


def _decode_product_query(value: str) -> ProductQuery:
    payload = _load_json(value)
    if type(payload) is not dict:
        raise ValueError("stored product query must be a JSON object")
    conditions = payload.get("condition_preferences")
    if type(conditions) is not list:
        raise ValueError("stored condition_preferences must be a JSON array")
    return ProductQuery(
        raw_query=payload.get("raw_query"),
        brand=payload.get("brand"),
        family=payload.get("family"),
        model=payload.get("model"),
        generation=payload.get("generation"),
        ram_gb=payload.get("ram_gb"),
        storage_gb=payload.get("storage_gb"),
        condition_preferences=tuple(conditions),
    )


def _encode_reason_codes(reason_codes: tuple[ReasonCode, ...]) -> str:
    return _stable_json([reason.value for reason in reason_codes])


def _decode_reason_codes(value: str) -> tuple[ReasonCode, ...]:
    payload = _load_json(value)
    if type(payload) is not list or any(type(item) is not str for item in payload):
        raise ValueError("stored reason codes must be a JSON string array")
    return tuple(ReasonCode(item) for item in payload)


def _money_columns(value: Money | None) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    return str(value.amount), value.currency


def _money_from_columns(amount: str | None, currency: str | None) -> Money | None:
    if amount is None and currency is None:
        return None
    if amount is None or currency is None:
        raise ValueError("stored money columns are inconsistent")
    return Money(Decimal(amount), currency)


def _encode_field_value(value: FieldValue) -> dict[str, object]:
    if type(value) is str:
        return {"type": "string", "value": value}
    if type(value) is int:
        return {"type": "integer", "value": value}
    if type(value) is Decimal:
        return {"type": "decimal", "value": str(value)}
    if type(value) is Money:
        return {
            "amount": str(value.amount),
            "currency": value.currency,
            "type": "money",
        }
    raise TypeError(f"unsupported field value type: {type(value).__name__}")


def _decode_field_value(payload: object) -> FieldValue:
    if type(payload) is not dict or type(payload.get("type")) is not str:
        raise ValueError("stored field value must be a typed JSON object")
    value_type = payload["type"]
    if value_type == "string":
        value = payload.get("value")
        if type(value) is not str:
            raise ValueError("stored string field value is invalid")
        return value
    if value_type == "integer":
        value = payload.get("value")
        if type(value) is not int:
            raise ValueError("stored integer field value is invalid")
        return value
    if value_type == "decimal":
        value = payload.get("value")
        if type(value) is not str:
            raise ValueError("stored decimal field value is invalid")
        return Decimal(value)
    if value_type == "money":
        amount = payload.get("amount")
        currency = payload.get("currency")
        if type(amount) is not str or type(currency) is not str:
            raise ValueError("stored money field value is invalid")
        return Money(Decimal(amount), currency)
    raise ValueError(f"unknown stored field value type: {value_type}")


def _encode_field_candidates(candidates: tuple[FieldCandidate, ...]) -> str:
    return _stable_json(
        [
            {
                "evidence_ids": list(candidate.evidence_ids),
                "field_name": candidate.field_name.value,
                "value": _encode_field_value(candidate.value),
            }
            for candidate in candidates
        ]
    )


def _decode_field_candidates(value: str) -> tuple[FieldCandidate, ...]:
    payload = _load_json(value)
    if type(payload) is not list:
        raise ValueError("stored field candidates must be a JSON array")
    candidates: list[FieldCandidate] = []
    for item in payload:
        if type(item) is not dict:
            raise ValueError("stored field candidate must be a JSON object")
        evidence_ids = item.get("evidence_ids")
        if type(evidence_ids) is not list:
            raise ValueError("stored field candidate evidence IDs must be an array")
        candidates.append(
            FieldCandidate(
                field_name=ProductField(item.get("field_name")),
                value=_decode_field_value(item.get("value")),
                evidence_ids=tuple(evidence_ids),
            )
        )
    return tuple(candidates)


def _decode_string_mapping(value: str) -> dict[str, str]:
    payload = _load_json(value)
    if type(payload) is not dict:
        raise ValueError("stored mapping must be a JSON object")
    if any(type(key) is not str or type(item) is not str for key, item in payload.items()):
        raise ValueError("stored mapping must contain only string keys and values")
    return payload


def _encode_details(details: Mapping[str, JsonScalar]) -> str:
    if not isinstance(details, Mapping):
        raise TypeError("details must be a mapping")
    copied: dict[str, JsonScalar] = {}
    for key, value in details.items():
        _validate_text(key, "details key")
        if type(value) not in {str, int, float, bool, type(None)}:
            raise TypeError("details values must be JSON scalar values")
        if type(value) is float and not isfinite(value):
            raise ValueError("details float values must be finite")
        copied[key] = value
    return _stable_json(copied)


def _decode_details(value: str) -> Mapping[str, JsonScalar]:
    payload = _load_json(value)
    if type(payload) is not dict:
        raise ValueError("stored trace details must be a JSON object")
    _encode_details(payload)
    return payload


def _evidence_from_row(row: sqlite3.Row) -> EvidenceRef:
    return EvidenceRef(
        id=row["evidence_id"],
        page_url=row["page_url"],
        source_kind=EvidenceSourceKind(row["source_kind"]),
        selector_or_path=row["selector_or_path"],
        raw_text=row["raw_text"],
        normalized_text=row["normalized_text"],
        visible=bool(row["visible"]),
    )


def _product_record_from_row(row: sqlite3.Row) -> ProductRecord:
    shipping_price = _money_from_columns(
        row["shipping_price_amount"], row["shipping_price_currency"]
    )
    return ProductRecord(
        source=row["page_source"],
        source_url=row["page_source_url"],
        fetched_at=_deserialize_datetime(row["fetched_at"]),
        title=row["title"],
        price=Money(Decimal(row["price_amount"]), row["price_currency"]),
        confidence=float(row["confidence"]),
        status=DecisionStatus(row["status"]),
        brand=row["brand"],
        model=row["model"],
        condition=row["condition"],
        condition_grade=row["condition_grade"],
        seller=row["seller"],
        shipping_price=shipping_price,
        availability=row["availability"],
        cpu=row["cpu"],
        ram_gb=row["ram_gb"],
        storage_gb=row["storage_gb"],
        storage_type=row["storage_type"],
        screen_inches=(Decimal(row["screen_inches"]) if row["screen_inches"] is not None else None),
        operating_system=row["operating_system"],
        rejection_reasons=_decode_reason_codes(row["rejection_reasons_json"]),
    )


def _index_evidence(evidence: tuple[EvidenceRef, ...]) -> dict[str, EvidenceRef]:
    indexed: dict[str, EvidenceRef] = {}
    for item in evidence:
        if item.id in indexed:
            raise ValueError("evidence IDs must be unique within a product bundle")
        indexed[item.id] = item
    return indexed


def _ordered_candidate_evidence_ids(decision: FieldDecision) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in decision.candidate_values:
        for evidence_id in candidate.evidence_ids:
            if evidence_id not in seen:
                ordered.append(evidence_id)
                seen.add(evidence_id)
    return tuple(ordered)
