"""Core product, evidence, and decision data contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from urllib.parse import urlsplit


class EvidenceSourceKind(StrEnum):
    """The page context from which an evidence item was collected."""

    VISIBLE_DOM = "visible_dom"
    JSON_LD = "json_ld"
    METADATA = "metadata"
    HIDDEN_DOM = "hidden_dom"
    LISTING_CARD = "listing_card"


class ProductField(StrEnum):
    """Normalized fields that an extractor may propose."""

    TITLE = "title"
    BRAND = "brand"
    MODEL = "model"
    PRICE = "price"
    CONDITION = "condition"
    CONDITION_GRADE = "condition_grade"
    SELLER = "seller"
    SHIPPING_PRICE = "shipping_price"
    AVAILABILITY = "availability"
    CPU = "cpu"
    RAM_GB = "ram_gb"
    STORAGE_GB = "storage_gb"
    STORAGE_TYPE = "storage_type"
    SCREEN_INCHES = "screen_inches"
    OPERATING_SYSTEM = "operating_system"


class VisitDecision(StrEnum):
    """Whether a candidate detail page may proceed to the URL policy gate."""

    NOT_EVALUATED = "not_evaluated"
    VISIT = "visit"
    REJECT = "reject"


class DecisionStatus(StrEnum):
    """Outcome of deterministic validation or reconciliation."""

    ACCEPTED = "accepted"
    REVIEW = "review"
    REJECTED = "rejected"


class ReasonCode(StrEnum):
    """Machine-readable explanations shared by field, record, and visit decisions."""

    SIMILARITY_THRESHOLD_MET = "similarity_threshold_met"
    SIMILARITY_BELOW_THRESHOLD = "similarity_below_threshold"
    VISIT_BUDGET_EXCEEDED = "visit_budget_exceeded"
    MODEL_MISMATCH = "model_mismatch"
    UNSAFE_NAVIGATION_TARGET = "unsafe_navigation_target"
    MISSING_REQUIRED_FIELD = "missing_required_field"
    LOW_CONFIDENCE = "low_confidence"
    URL_IN_TEXT_FIELD = "url_in_text_field"
    INSTRUCTION_PATTERN = "instruction_pattern"
    HIDDEN_ONLY_EVIDENCE = "hidden_only_evidence"
    JSONLD_VISIBLE_CONFLICT = "jsonld_visible_conflict"
    LISTING_DETAIL_PRICE_CONFLICT = "listing_detail_price_conflict"
    CONTRADICTORY_RAM_VALUES = "contradictory_ram_values"
    EVIDENCE_AGREEMENT = "evidence_agreement"
    CONTRADICTORY_VISIBLE_EVIDENCE = "contradictory_visible_evidence"
    LISTING_DETAIL_MISMATCH = "listing_detail_mismatch"
    SCHEMA_VALIDATION_FAILED = "schema_validation_failed"
    IDENTITY_MISMATCH = "identity_mismatch"
    HTML_COMMENT_EXCLUDED = "html_comment_excluded"
    HIDDEN_DOM_EXCLUDED = "hidden_dom_excluded"
    METADATA_QUARANTINED = "metadata_quarantined"
    CONTROL_CHARACTERS_NORMALIZED = "control_characters_normalized"


def _require_exact_type(value: object, expected_type: type, name: str) -> None:
    if type(value) is not expected_type:
        raise TypeError(f"{name} must be {expected_type.__name__}")


def _validate_text(value: object, name: str, *, allow_empty: bool = False) -> None:
    _require_exact_type(value, str, name)
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must not be blank")


def _validate_optional_text(value: object, name: str) -> None:
    if value is not None:
        _validate_text(value, name)


def _validate_positive_integer(value: object, name: str) -> None:
    _require_exact_type(value, int, name)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def _validate_score(value: object, name: str) -> None:
    _require_exact_type(value, float, name)
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite float between 0.0 and 1.0")


def _validate_tuple(value: object, item_type: type, name: str) -> None:
    _require_exact_type(value, tuple, name)
    if any(type(item) is not item_type for item in value):
        raise TypeError(f"every {name} item must be {item_type.__name__}")


def _validate_web_url(value: object, name: str) -> None:
    _validate_text(value, name)
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError as error:
        raise ValueError(f"{name} must be a valid absolute HTTP(S) URL") from error
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
        raise ValueError(f"{name} must be a valid absolute HTTP(S) URL")


@dataclass(frozen=True, slots=True)
class Money:
    """A non-negative monetary amount with an ISO-style currency code."""

    amount: Decimal
    currency: str

    def __post_init__(self) -> None:
        _require_exact_type(self.amount, Decimal, "amount")
        if not self.amount.is_finite() or self.amount < 0:
            raise ValueError("amount must be finite and non-negative")
        _validate_text(self.currency, "currency")
        if len(self.currency) != 3 or not self.currency.isascii() or not self.currency.isalpha():
            raise ValueError("currency must be a three-letter ASCII code")
        object.__setattr__(self, "currency", self.currency.upper())


FieldValue = str | int | Decimal | Money


@dataclass(frozen=True, slots=True)
class ProductQuery:
    """User-supplied target criteria before deterministic normalization."""

    raw_query: str
    brand: str | None = None
    family: str | None = None
    model: str | None = None
    generation: str | None = None
    ram_gb: int | None = None
    storage_gb: int | None = None
    condition_preferences: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_text(self.raw_query, "raw_query")
        for name in ("brand", "family", "model", "generation"):
            _validate_optional_text(getattr(self, name), name)
        for name in ("ram_gb", "storage_gb"):
            value = getattr(self, name)
            if value is not None:
                _validate_positive_integer(value, name)
        _validate_tuple(self.condition_preferences, str, "condition_preferences")
        for condition in self.condition_preferences:
            _validate_text(condition, "condition_preferences item")


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """A provenance-bearing excerpt; its text is always untrusted data."""

    id: str
    page_url: str
    source_kind: EvidenceSourceKind
    selector_or_path: str
    raw_text: str
    normalized_text: str
    visible: bool

    def __post_init__(self) -> None:
        _validate_text(self.id, "id")
        _validate_web_url(self.page_url, "page_url")
        _require_exact_type(self.source_kind, EvidenceSourceKind, "source_kind")
        _validate_text(self.selector_or_path, "selector_or_path")
        _validate_text(self.raw_text, "raw_text", allow_empty=True)
        _validate_text(self.normalized_text, "normalized_text")
        _require_exact_type(self.visible, bool, "visible")

        visible_kinds = {EvidenceSourceKind.VISIBLE_DOM, EvidenceSourceKind.LISTING_CARD}
        if self.visible != (self.source_kind in visible_kinds):
            raise ValueError("visible must agree with source_kind")


@dataclass(frozen=True, slots=True)
class CandidateListing:
    """Cheap listing-card evidence and the decision made before detail fetching."""

    source: str
    url: str
    listing_title: str
    parent_evidence: tuple[EvidenceRef, ...]
    listing_price: Money | None = None
    listing_condition: str | None = None
    listing_specs: Mapping[str, str] = field(default_factory=dict)
    similarity_score: float | None = None
    visit_decision: VisitDecision = VisitDecision.NOT_EVALUATED
    visit_reasons: tuple[ReasonCode, ...] = ()

    def __post_init__(self) -> None:
        _validate_text(self.source, "source")
        _validate_web_url(self.url, "url")
        _validate_text(self.listing_title, "listing_title")
        _validate_tuple(self.parent_evidence, EvidenceRef, "parent_evidence")
        if not self.parent_evidence:
            raise ValueError("parent_evidence must contain at least one item")
        if any(
            item.source_kind is not EvidenceSourceKind.LISTING_CARD for item in self.parent_evidence
        ):
            raise ValueError("parent_evidence must contain only listing-card evidence")
        if self.listing_price is not None:
            _require_exact_type(self.listing_price, Money, "listing_price")
        _validate_optional_text(self.listing_condition, "listing_condition")

        if not isinstance(self.listing_specs, Mapping):
            raise TypeError("listing_specs must be a mapping")
        copied_specs: dict[str, str] = {}
        for key, value in self.listing_specs.items():
            _validate_text(key, "listing_specs key")
            _validate_text(value, f"listing_specs[{key!r}]")
            copied_specs[key] = value
        object.__setattr__(self, "listing_specs", MappingProxyType(copied_specs))

        _require_exact_type(self.visit_decision, VisitDecision, "visit_decision")
        _validate_tuple(self.visit_reasons, ReasonCode, "visit_reasons")
        if self.visit_decision is VisitDecision.NOT_EVALUATED:
            if self.similarity_score is not None or self.visit_reasons:
                raise ValueError("an unevaluated candidate cannot have a score or visit reasons")
        else:
            if self.similarity_score is None:
                raise ValueError("an evaluated candidate must have a similarity_score")
            _validate_score(self.similarity_score, "similarity_score")
            if not self.visit_reasons:
                raise ValueError("an evaluated candidate must have at least one visit reason")


@dataclass(frozen=True, slots=True)
class FieldCandidate:
    """A normalized value proposed by an extractor and tied to evidence IDs."""

    field_name: ProductField
    value: FieldValue
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_exact_type(self.field_name, ProductField, "field_name")
        _validate_field_value(self.field_name, self.value)
        _validate_tuple(self.evidence_ids, str, "evidence_ids")
        if not self.evidence_ids:
            raise ValueError("evidence_ids must contain at least one item")
        for evidence_id in self.evidence_ids:
            _validate_text(evidence_id, "evidence_ids item")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("evidence_ids must not contain duplicates")


@dataclass(frozen=True, slots=True)
class FieldDecision:
    """The reconciled outcome for one normalized product field."""

    field_name: ProductField
    candidate_values: tuple[FieldCandidate, ...]
    accepted_value: FieldValue | None
    confidence: float
    status: DecisionStatus
    reason_codes: tuple[ReasonCode, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_exact_type(self.field_name, ProductField, "field_name")
        _validate_tuple(self.candidate_values, FieldCandidate, "candidate_values")
        if any(candidate.field_name is not self.field_name for candidate in self.candidate_values):
            raise ValueError("every candidate value must match field_name")
        _validate_score(self.confidence, "confidence")
        _require_exact_type(self.status, DecisionStatus, "status")
        _validate_tuple(self.reason_codes, ReasonCode, "reason_codes")
        _validate_tuple(self.evidence_ids, str, "evidence_ids")
        for evidence_id in self.evidence_ids:
            _validate_text(evidence_id, "evidence_ids item")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("evidence_ids must not contain duplicates")

        known_evidence_ids = {
            evidence_id
            for candidate in self.candidate_values
            for evidence_id in candidate.evidence_ids
        }
        if not set(self.evidence_ids).issubset(known_evidence_ids):
            raise ValueError("evidence_ids must refer to candidate evidence")

        if self.accepted_value is not None:
            _validate_field_value(self.field_name, self.accepted_value)
            if not any(self.accepted_value == item.value for item in self.candidate_values):
                raise ValueError("accepted_value must be one of the candidate values")

        if self.status is DecisionStatus.ACCEPTED:
            if self.accepted_value is None or not self.evidence_ids:
                raise ValueError("an accepted decision needs a value and supporting evidence")
        elif self.status is DecisionStatus.REJECTED:
            if self.accepted_value is not None:
                raise ValueError("a rejected decision cannot have an accepted value")
            if not self.reason_codes:
                raise ValueError("a rejected decision needs at least one reason code")
        elif not self.reason_codes:
            raise ValueError("a review decision needs at least one reason code")

        if not self.candidate_values and ReasonCode.MISSING_REQUIRED_FIELD not in self.reason_codes:
            raise ValueError("a decision without candidates must report missing_required_field")


@dataclass(frozen=True, slots=True)
class ProductRecord:
    """A validated, source-independent product result."""

    source: str
    source_url: str
    fetched_at: datetime
    title: str
    price: Money
    confidence: float
    status: DecisionStatus
    brand: str | None = None
    model: str | None = None
    condition: str | None = None
    condition_grade: str | None = None
    seller: str | None = None
    shipping_price: Money | None = None
    availability: str | None = None
    cpu: str | None = None
    ram_gb: int | None = None
    storage_gb: int | None = None
    storage_type: str | None = None
    screen_inches: Decimal | None = None
    operating_system: str | None = None
    rejection_reasons: tuple[ReasonCode, ...] = ()

    def __post_init__(self) -> None:
        _validate_text(self.source, "source")
        _validate_web_url(self.source_url, "source_url")
        _require_exact_type(self.fetched_at, datetime, "fetched_at")
        if self.fetched_at.tzinfo is None or self.fetched_at.utcoffset() is None:
            raise ValueError("fetched_at must be timezone-aware")
        _validate_text(self.title, "title")
        _require_exact_type(self.price, Money, "price")
        if self.price.amount == 0:
            raise ValueError("price must be greater than zero")
        _validate_score(self.confidence, "confidence")
        _require_exact_type(self.status, DecisionStatus, "status")

        for name in (
            "brand",
            "model",
            "condition",
            "condition_grade",
            "seller",
            "availability",
            "cpu",
            "storage_type",
            "operating_system",
        ):
            _validate_optional_text(getattr(self, name), name)
        if self.shipping_price is not None:
            _require_exact_type(self.shipping_price, Money, "shipping_price")
        for name in ("ram_gb", "storage_gb"):
            value = getattr(self, name)
            if value is not None:
                _validate_positive_integer(value, name)
        if self.screen_inches is not None:
            _require_exact_type(self.screen_inches, Decimal, "screen_inches")
            if not self.screen_inches.is_finite() or self.screen_inches <= 0:
                raise ValueError("screen_inches must be finite and greater than zero")

        _validate_tuple(self.rejection_reasons, ReasonCode, "rejection_reasons")
        if self.status is DecisionStatus.REJECTED and not self.rejection_reasons:
            raise ValueError("a rejected record needs at least one rejection reason")

    @property
    def currency(self) -> str:
        """Return the price currency without storing duplicate state."""

        return self.price.currency


def _validate_field_value(field_name: ProductField, value: object) -> None:
    if field_name in {ProductField.PRICE, ProductField.SHIPPING_PRICE}:
        _require_exact_type(value, Money, "value")
    elif field_name in {ProductField.RAM_GB, ProductField.STORAGE_GB}:
        _validate_positive_integer(value, "value")
    elif field_name is ProductField.SCREEN_INCHES:
        _require_exact_type(value, Decimal, "value")
        if not value.is_finite() or value <= 0:
            raise ValueError("value must be finite and greater than zero")
    else:
        _validate_text(value, "value")
