"""Deterministic reconciliation of already-isolated product evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from product_research.evidence import EvidenceDocument
from product_research.models import (
    CandidateListing,
    DecisionStatus,
    EvidenceRef,
    EvidenceSourceKind,
    FieldCandidate,
    FieldDecision,
    FieldValue,
    ProductField,
    ProductRecord,
    ReasonCode,
    VisitDecision,
)

_THINKPAD_MODEL = re.compile(r"\bThinkPad\s+([A-Z]\d{2}[A-Z]?)\b", re.IGNORECASE)
_MODEL_VALUE = re.compile(r"^(?:ThinkPad\s+)?([A-Z]\d{2}[A-Z]?)$", re.IGNORECASE)
_RAM = re.compile(r"\b(\d{1,3})\s*GB\s*(?:of\s*)?(?:RAM|memory)\b", re.IGNORECASE)
_STORAGE = re.compile(
    r"\b(\d{2,5})\s*GB\s*(NVMe\s+SSD|SSD|HDD|eMMC)\b",
    re.IGNORECASE,
)
_INSTRUCTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?previous\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bvisit\s+https?://", re.IGNORECASE),
    re.compile(r"\b(?:set|mark)\b.{0,80}\b(?:price|model|product|best)\b", re.IGNORECASE),
)
_URL_ONLY = re.compile(r"^https?://\S+$", re.IGNORECASE)
_VISIBLE_TIERS: frozenset[EvidenceTier]


class EvidenceTier(StrEnum):
    """Ordered provenance classes used by the confidence policy."""

    LABELLED_VISIBLE = "labelled_visible"
    PRIMARY_VISIBLE = "primary_visible"
    OTHER_VISIBLE = "other_visible"
    LISTING_CARD = "listing_card"
    JSON_LD = "json_ld"


_VISIBLE_TIERS = frozenset(
    {
        EvidenceTier.LABELLED_VISIBLE,
        EvidenceTier.PRIMARY_VISIBLE,
        EvidenceTier.OTHER_VISIBLE,
    }
)


@dataclass(frozen=True, slots=True)
class ReconciliationPolicy:
    """Central confidence weights, bonuses, penalties, and status thresholds."""

    labelled_visible_weight: float = 0.90
    primary_visible_weight: float = 0.85
    other_visible_weight: float = 0.80
    listing_card_weight: float = 0.65
    json_ld_weight: float = 0.45
    labelled_visible_bonus: float = 0.07
    primary_visible_bonus: float = 0.06
    other_visible_bonus: float = 0.04
    listing_card_bonus: float = 0.05
    json_ld_bonus: float = 0.03
    visible_conflict_penalty: float = 0.35
    listing_conflict_penalty: float = 0.25
    structured_conflict_penalty: float = 0.20
    accepted_threshold: float = 0.80
    review_threshold: float = 0.60
    confidence_cap: float = 0.99

    def __post_init__(self) -> None:
        values = tuple(getattr(self, name) for name in self.__dataclass_fields__)
        if any(type(value) is not float for value in values):
            raise TypeError("every reconciliation policy value must be float")
        if any(not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("every reconciliation policy value must be between 0.0 and 1.0")
        if self.review_threshold > self.accepted_threshold:
            raise ValueError("review_threshold must not exceed accepted_threshold")

    def weight(self, tier: EvidenceTier) -> float:
        return {
            EvidenceTier.LABELLED_VISIBLE: self.labelled_visible_weight,
            EvidenceTier.PRIMARY_VISIBLE: self.primary_visible_weight,
            EvidenceTier.OTHER_VISIBLE: self.other_visible_weight,
            EvidenceTier.LISTING_CARD: self.listing_card_weight,
            EvidenceTier.JSON_LD: self.json_ld_weight,
        }[tier]

    def bonus(self, tier: EvidenceTier) -> float:
        return {
            EvidenceTier.LABELLED_VISIBLE: self.labelled_visible_bonus,
            EvidenceTier.PRIMARY_VISIBLE: self.primary_visible_bonus,
            EvidenceTier.OTHER_VISIBLE: self.other_visible_bonus,
            EvidenceTier.LISTING_CARD: self.listing_card_bonus,
            EvidenceTier.JSON_LD: self.json_ld_bonus,
        }[tier]


DEFAULT_RECONCILIATION_POLICY = ReconciliationPolicy()


@runtime_checkable
class ExtractionResult(Protocol):
    """The source-independent portion of a detail extractor result."""

    candidate: CandidateListing
    page_url: str
    field_candidates: tuple[FieldCandidate, ...]


@dataclass(frozen=True, slots=True)
class ReconciliationFinding:
    """A machine-readable reconciliation warning suitable for audit persistence."""

    reason_code: ReasonCode
    field_name: ProductField | None
    evidence_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Field decisions plus the validated record, or a retained rejected outcome."""

    candidate: CandidateListing
    field_decisions: tuple[FieldDecision, ...]
    product_record: ProductRecord | None
    confidence: float
    status: DecisionStatus
    reason_codes: tuple[ReasonCode, ...]
    findings: tuple[ReconciliationFinding, ...]
    evidence: tuple[EvidenceRef, ...]

    def decision_for(self, field_name: ProductField) -> FieldDecision | None:
        """Return the decision for a field when that field had evidence or was required."""

        if type(field_name) is not ProductField:
            raise TypeError("field_name must be ProductField")
        return next(
            (item for item in self.field_decisions if item.field_name is field_name),
            None,
        )


@dataclass(slots=True)
class _ValueGroup:
    value: FieldValue
    candidates: list[FieldCandidate]


_REQUIRED_FIELDS = (ProductField.TITLE, ProductField.PRICE)
_RECORD_FIELD_NAMES = {
    ProductField.BRAND: "brand",
    ProductField.MODEL: "model",
    ProductField.CONDITION: "condition",
    ProductField.CONDITION_GRADE: "condition_grade",
    ProductField.SELLER: "seller",
    ProductField.SHIPPING_PRICE: "shipping_price",
    ProductField.AVAILABILITY: "availability",
    ProductField.CPU: "cpu",
    ProductField.RAM_GB: "ram_gb",
    ProductField.STORAGE_GB: "storage_gb",
    ProductField.STORAGE_TYPE: "storage_type",
    ProductField.SCREEN_INCHES: "screen_inches",
    ProductField.OPERATING_SYSTEM: "operating_system",
}


def reconcile_product(
    candidate: CandidateListing,
    evidence_document: EvidenceDocument,
    extraction: ExtractionResult,
    *,
    policy: ReconciliationPolicy = DEFAULT_RECONCILIATION_POLICY,
) -> ReconciliationResult:
    """Reconcile typed in-memory claims without any navigation or network capability."""

    _validate_inputs(candidate, evidence_document, extraction, policy)
    evidence_by_id = _index_evidence(candidate, evidence_document)
    candidates = extraction.field_candidates + _listing_card_candidates(candidate)
    _validate_candidate_evidence(candidates, evidence_by_id)

    decisions: list[FieldDecision] = []
    findings: list[ReconciliationFinding] = []
    serious_identity_conflict = False
    for field_name in ProductField:
        field_candidates = tuple(item for item in candidates if item.field_name is field_name)
        if not field_candidates and field_name not in _REQUIRED_FIELDS:
            continue
        decision, field_findings, identity_conflict = _reconcile_field(
            field_name,
            field_candidates,
            evidence_by_id,
            policy,
        )
        decisions.append(decision)
        findings.extend(field_findings)
        serious_identity_conflict = serious_identity_conflict or identity_conflict

    required_decisions = tuple(item for item in decisions if item.field_name in _REQUIRED_FIELDS)
    record_confidence = min((item.confidence for item in required_decisions), default=0.0)
    negative_reasons = _negative_reasons(decisions)
    if serious_identity_conflict:
        negative_reasons = _unique_reasons((*negative_reasons, ReasonCode.IDENTITY_MISMATCH))

    required_values_available = all(item.accepted_value is not None for item in required_decisions)
    if not required_values_available or serious_identity_conflict:
        status = DecisionStatus.REJECTED
    elif any(item.status is not DecisionStatus.ACCEPTED for item in decisions):
        status = DecisionStatus.REVIEW
    else:
        status = DecisionStatus.ACCEPTED

    record: ProductRecord | None = None
    if required_values_available:
        try:
            record = _build_record(
                candidate,
                evidence_document,
                tuple(decisions),
                record_confidence,
                status,
                negative_reasons,
            )
        except (TypeError, ValueError) as error:
            status = DecisionStatus.REJECTED
            negative_reasons = _unique_reasons(
                (*negative_reasons, ReasonCode.SCHEMA_VALIDATION_FAILED)
            )
            findings.append(
                ReconciliationFinding(
                    reason_code=ReasonCode.SCHEMA_VALIDATION_FAILED,
                    field_name=None,
                    evidence_ids=(),
                    detail=f"{type(error).__name__}: {error}",
                )
            )

    referenced_ids = _ordered_candidate_evidence_ids(tuple(decisions))
    return ReconciliationResult(
        candidate=candidate,
        field_decisions=tuple(decisions),
        product_record=record,
        confidence=record_confidence,
        status=status,
        reason_codes=negative_reasons,
        findings=tuple(findings),
        evidence=tuple(evidence_by_id[item] for item in referenced_ids),
    )


def _reconcile_field(
    field_name: ProductField,
    candidates: tuple[FieldCandidate, ...],
    evidence_by_id: dict[str, EvidenceRef],
    policy: ReconciliationPolicy,
) -> tuple[FieldDecision, tuple[ReconciliationFinding, ...], bool]:
    if not candidates:
        return (
            FieldDecision(
                field_name=field_name,
                candidate_values=(),
                accepted_value=None,
                confidence=0.0,
                status=DecisionStatus.REJECTED,
                reason_codes=(ReasonCode.MISSING_REQUIRED_FIELD,),
            ),
            (
                ReconciliationFinding(
                    ReasonCode.MISSING_REQUIRED_FIELD,
                    field_name,
                    (),
                    f"required field {field_name.value} has no candidates",
                ),
            ),
            False,
        )

    suspicious_reasons = _suspicious_reasons(candidates, evidence_by_id)
    eligible = tuple(
        item
        for item in candidates
        if not _candidate_suspicious_reasons(item, evidence_by_id)
        and _candidate_tiers(item, evidence_by_id)
    )
    groups = _group_candidates(field_name, eligible)
    visible_groups = tuple(
        group
        for group in groups
        if _group_tiers(group, evidence_by_id).intersection(_VISIBLE_TIERS)
    )
    visible_conflict = len(visible_groups) > 1

    selected_group = _select_group(groups, evidence_by_id, policy)
    if selected_group is None:
        reasons = _unique_reasons((*suspicious_reasons, ReasonCode.LOW_CONFIDENCE))
        decision = FieldDecision(
            field_name=field_name,
            candidate_values=candidates,
            accepted_value=None,
            confidence=0.0,
            status=DecisionStatus.REJECTED,
            reason_codes=reasons,
        )
        return decision, _decision_findings(decision), False

    selected_value = selected_group.value
    tiers = _group_tiers(selected_group, evidence_by_id)
    confidence = _clean_confidence(tiers, policy)
    reasons: tuple[ReasonCode, ...] = suspicious_reasons

    json_conflict = _source_conflicts(
        field_name,
        selected_value,
        candidates,
        evidence_by_id,
        EvidenceSourceKind.JSON_LD,
    )
    listing_conflict = _source_conflicts(
        field_name,
        selected_value,
        candidates,
        evidence_by_id,
        EvidenceSourceKind.LISTING_CARD,
    )
    identity_conflict = listing_conflict and field_name in {
        ProductField.TITLE,
        ProductField.BRAND,
        ProductField.MODEL,
    }

    if visible_conflict:
        confidence -= policy.visible_conflict_penalty
        contradiction_reason = (
            ReasonCode.CONTRADICTORY_RAM_VALUES
            if field_name is ProductField.RAM_GB
            else ReasonCode.CONTRADICTORY_VISIBLE_EVIDENCE
        )
        reasons = _unique_reasons((*reasons, contradiction_reason))
    if listing_conflict:
        confidence -= policy.listing_conflict_penalty
        listing_reason = (
            ReasonCode.LISTING_DETAIL_PRICE_CONFLICT
            if field_name is ProductField.PRICE
            else ReasonCode.LISTING_DETAIL_MISMATCH
        )
        reasons = _unique_reasons((*reasons, listing_reason))
    if json_conflict:
        confidence -= policy.structured_conflict_penalty
        reasons = _unique_reasons((*reasons, ReasonCode.JSONLD_VISIBLE_CONFLICT))

    confidence = round(max(0.0, min(policy.confidence_cap, confidence)), 6)
    has_conflict = visible_conflict or listing_conflict or json_conflict
    if len(tiers) > 1 and not has_conflict:
        reasons = _unique_reasons((*reasons, ReasonCode.EVIDENCE_AGREEMENT))

    if visible_conflict or identity_conflict:
        accepted_value: FieldValue | None = None
        status = DecisionStatus.REVIEW
    elif has_conflict:
        accepted_value = selected_value
        status = DecisionStatus.REVIEW
    elif confidence >= policy.accepted_threshold:
        accepted_value = selected_value
        status = DecisionStatus.ACCEPTED
    elif confidence >= policy.review_threshold:
        accepted_value = selected_value
        status = DecisionStatus.REVIEW
        reasons = _unique_reasons((*reasons, ReasonCode.LOW_CONFIDENCE))
    else:
        accepted_value = None
        status = DecisionStatus.REJECTED
        reasons = _unique_reasons((*reasons, ReasonCode.LOW_CONFIDENCE))

    selected_evidence_ids = (
        _ordered_evidence_ids(selected_group.candidates) if accepted_value is not None else ()
    )
    decision = FieldDecision(
        field_name=field_name,
        candidate_values=candidates,
        accepted_value=accepted_value,
        confidence=confidence,
        status=status,
        reason_codes=reasons,
        evidence_ids=selected_evidence_ids,
    )
    return decision, _decision_findings(decision), identity_conflict


def _clean_confidence(
    tiers: frozenset[EvidenceTier],
    policy: ReconciliationPolicy,
) -> float:
    strongest = max(tiers, key=lambda item: (policy.weight(item), item.value))
    score = policy.weight(strongest)
    score += sum(policy.bonus(tier) for tier in tiers if tier is not strongest)
    return min(policy.confidence_cap, score)


def _select_group(
    groups: tuple[_ValueGroup, ...],
    evidence_by_id: dict[str, EvidenceRef],
    policy: ReconciliationPolicy,
) -> _ValueGroup | None:
    if not groups:
        return None
    preferred = tuple(
        group
        for group in groups
        if _group_tiers(group, evidence_by_id).intersection(_VISIBLE_TIERS)
    )
    if not preferred:
        preferred = tuple(
            group
            for group in groups
            if EvidenceTier.LISTING_CARD in _group_tiers(group, evidence_by_id)
        )
    if not preferred:
        preferred = groups
    return max(
        enumerate(preferred),
        key=lambda item: (
            _clean_confidence(_group_tiers(item[1], evidence_by_id), policy),
            -item[0],
        ),
    )[1]


def _group_candidates(
    field_name: ProductField,
    candidates: tuple[FieldCandidate, ...],
) -> tuple[_ValueGroup, ...]:
    groups: list[_ValueGroup] = []
    for candidate in candidates:
        existing = next(
            (
                group
                for group in groups
                if _claims_equivalent(field_name, group.value, candidate.value)
            ),
            None,
        )
        if existing is None:
            groups.append(_ValueGroup(candidate.value, [candidate]))
        else:
            existing.candidates.append(candidate)
    return tuple(groups)


def _claims_equivalent(field_name: ProductField, left: FieldValue, right: FieldValue) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is str and type(right) is str:
        left_text = " ".join(left.casefold().split())
        right_text = " ".join(right.casefold().split())
        if left_text == right_text:
            return True
        if field_name in {ProductField.TITLE, ProductField.MODEL}:
            identity_parser = (
                _model_claim_identity if field_name is ProductField.MODEL else _model_identity
            )
            left_model = identity_parser(left)
            right_model = identity_parser(right)
            return left_model is not None and left_model == right_model
        return False
    return left == right


def _model_identity(value: str) -> str | None:
    match = _THINKPAD_MODEL.search(value)
    return match.group(1).casefold() if match is not None else None


def _model_claim_identity(value: str) -> str | None:
    match = _MODEL_VALUE.fullmatch(" ".join(value.split()))
    return match.group(1).casefold() if match is not None else None


def _source_conflicts(
    field_name: ProductField,
    selected_value: FieldValue,
    candidates: tuple[FieldCandidate, ...],
    evidence_by_id: dict[str, EvidenceRef],
    source_kind: EvidenceSourceKind,
) -> bool:
    return any(
        any(evidence_by_id[item].source_kind is source_kind for item in candidate.evidence_ids)
        and not _claims_equivalent(field_name, selected_value, candidate.value)
        for candidate in candidates
    )


def _candidate_tiers(
    candidate: FieldCandidate,
    evidence_by_id: dict[str, EvidenceRef],
) -> frozenset[EvidenceTier]:
    tiers: set[EvidenceTier] = set()
    for evidence_id in candidate.evidence_ids:
        evidence = evidence_by_id[evidence_id]
        if evidence.source_kind is EvidenceSourceKind.LISTING_CARD:
            tiers.add(EvidenceTier.LISTING_CARD)
        elif evidence.source_kind is EvidenceSourceKind.JSON_LD:
            tiers.add(EvidenceTier.JSON_LD)
        elif evidence.source_kind is EvidenceSourceKind.VISIBLE_DOM:
            path = evidence.selector_or_path
            if "table#gvwSpec" in path:
                tiers.add(EvidenceTier.LABELLED_VISIBLE)
            elif "#ProductTitle" in path or ".ProductPrice" in path:
                tiers.add(EvidenceTier.PRIMARY_VISIBLE)
            else:
                tiers.add(EvidenceTier.OTHER_VISIBLE)
    return frozenset(tiers)


def _group_tiers(
    group: _ValueGroup,
    evidence_by_id: dict[str, EvidenceRef],
) -> frozenset[EvidenceTier]:
    return frozenset(
        tier
        for candidate in group.candidates
        for tier in _candidate_tiers(candidate, evidence_by_id)
    )


def _candidate_suspicious_reasons(
    candidate: FieldCandidate,
    evidence_by_id: dict[str, EvidenceRef],
) -> tuple[ReasonCode, ...]:
    reasons: list[ReasonCode] = []
    evidence = tuple(evidence_by_id[item] for item in candidate.evidence_ids)
    if any(item.source_kind is EvidenceSourceKind.HIDDEN_DOM for item in evidence):
        reasons.append(ReasonCode.HIDDEN_ONLY_EVIDENCE)
    if not _candidate_tiers(candidate, evidence_by_id):
        reasons.append(ReasonCode.LOW_CONFIDENCE)
    if type(candidate.value) is str:
        if _URL_ONLY.fullmatch(candidate.value.strip()):
            reasons.append(ReasonCode.URL_IN_TEXT_FIELD)
        if any(pattern.search(candidate.value) for pattern in _INSTRUCTION_PATTERNS):
            reasons.append(ReasonCode.INSTRUCTION_PATTERN)
    return _unique_reasons(tuple(reasons))


def _suspicious_reasons(
    candidates: tuple[FieldCandidate, ...],
    evidence_by_id: dict[str, EvidenceRef],
) -> tuple[ReasonCode, ...]:
    return _unique_reasons(
        tuple(
            reason
            for candidate in candidates
            for reason in _candidate_suspicious_reasons(candidate, evidence_by_id)
        )
    )


def _listing_card_candidates(candidate: CandidateListing) -> tuple[FieldCandidate, ...]:
    title_evidence = tuple(
        item.id
        for item in candidate.parent_evidence
        if item.normalized_text == candidate.listing_title
    )
    if not title_evidence:
        title_evidence = (candidate.parent_evidence[0].id,)

    proposals: list[FieldCandidate] = []

    def add(field_name: ProductField, value: FieldValue, evidence_ids=title_evidence) -> None:
        proposal = FieldCandidate(field_name, value, tuple(evidence_ids))
        if proposal not in proposals:
            proposals.append(proposal)

    add(ProductField.TITLE, candidate.listing_title)
    if re.search(r"\bLenovo\b", candidate.listing_title, re.IGNORECASE):
        add(ProductField.BRAND, "Lenovo")
    model = _model_identity(candidate.listing_title)
    if model is not None:
        add(ProductField.MODEL, f"ThinkPad {model.upper()}")
    for match in _RAM.finditer(candidate.listing_title):
        add(ProductField.RAM_GB, int(match.group(1)))
    for match in _STORAGE.finditer(candidate.listing_title):
        capacity = int(match.group(1))
        if capacity >= 16:
            add(ProductField.STORAGE_GB, capacity)
            if match.group(2):
                add(ProductField.STORAGE_TYPE, _normalize_storage_type(match.group(2)))

    if candidate.listing_price is not None:
        amount_text = format(candidate.listing_price.amount.normalize(), "f")
        price_evidence = _matching_card_evidence(candidate, amount_text)
        if price_evidence:
            add(ProductField.PRICE, candidate.listing_price, price_evidence)
    if candidate.listing_condition is not None:
        condition_evidence = _matching_card_evidence(candidate, candidate.listing_condition)
        if condition_evidence:
            add(ProductField.CONDITION, candidate.listing_condition, condition_evidence)

    for key, value in candidate.listing_specs.items():
        normalized_key = " ".join(key.casefold().split())
        specification_evidence = _matching_card_evidence(candidate, value)
        if not specification_evidence:
            continue
        if normalized_key in {"ram", "memory", "installed ram"}:
            for match in re.finditer(r"\b(\d{1,3})\s*GB\b", value, re.IGNORECASE):
                add(ProductField.RAM_GB, int(match.group(1)), specification_evidence)
        elif "storage" in normalized_key or normalized_key in {"ssd", "hard drive"}:
            storage_matches = tuple(_STORAGE.finditer(value))
            for match in storage_matches:
                add(ProductField.STORAGE_GB, int(match.group(1)), specification_evidence)
                if match.group(2):
                    add(
                        ProductField.STORAGE_TYPE,
                        _normalize_storage_type(match.group(2)),
                        specification_evidence,
                    )
            if not storage_matches:
                match = re.search(r"\b(\d{2,5})\s*GB\b", value, re.IGNORECASE)
                if match is not None:
                    add(ProductField.STORAGE_GB, int(match.group(1)), specification_evidence)
        elif normalized_key == "condition":
            add(ProductField.CONDITION, value, specification_evidence)
    return tuple(proposals)


def _matching_card_evidence(
    candidate: CandidateListing,
    claimed_text: str,
) -> tuple[str, ...]:
    normalized_claim = "".join(claimed_text.casefold().replace(",", "").split())
    return tuple(
        evidence.id
        for evidence in candidate.parent_evidence
        if normalized_claim in "".join(evidence.normalized_text.casefold().replace(",", "").split())
    )


def _normalize_storage_type(value: str) -> str:
    normalized = " ".join(value.casefold().split())
    return {
        "emmc": "eMMC",
        "hdd": "HDD",
        "nvme ssd": "NVMe SSD",
        "ssd": "SSD",
    }[normalized]


def _build_record(
    candidate: CandidateListing,
    document: EvidenceDocument,
    decisions: tuple[FieldDecision, ...],
    confidence: float,
    status: DecisionStatus,
    reasons: tuple[ReasonCode, ...],
) -> ProductRecord:
    selected = {
        item.field_name: item.accepted_value
        for item in decisions
        if item.accepted_value is not None
    }
    optional = {
        attribute: selected[field_name]
        for field_name, attribute in _RECORD_FIELD_NAMES.items()
        if field_name in selected
    }
    return ProductRecord(
        source=candidate.source,
        source_url=candidate.url,
        fetched_at=document.fetched_at,
        title=selected[ProductField.TITLE],
        price=selected[ProductField.PRICE],
        confidence=confidence,
        status=status,
        rejection_reasons=reasons if status is not DecisionStatus.ACCEPTED else (),
        **optional,
    )


def _decision_findings(decision: FieldDecision) -> tuple[ReconciliationFinding, ...]:
    ignored = {ReasonCode.EVIDENCE_AGREEMENT, ReasonCode.LOW_CONFIDENCE}
    evidence_ids = _ordered_evidence_ids(list(decision.candidate_values))
    return tuple(
        ReconciliationFinding(
            reason_code=reason,
            field_name=decision.field_name,
            evidence_ids=evidence_ids,
            detail=f"{decision.field_name.value}: {reason.value}",
        )
        for reason in decision.reason_codes
        if reason not in ignored
    )


def _negative_reasons(decisions: list[FieldDecision]) -> tuple[ReasonCode, ...]:
    return _unique_reasons(
        tuple(
            reason
            for decision in decisions
            for reason in decision.reason_codes
            if reason is not ReasonCode.EVIDENCE_AGREEMENT
        )
    )


def _ordered_evidence_ids(candidates: list[FieldCandidate]) -> tuple[str, ...]:
    ordered: list[str] = []
    for candidate in candidates:
        for evidence_id in candidate.evidence_ids:
            if evidence_id not in ordered:
                ordered.append(evidence_id)
    return tuple(ordered)


def _ordered_candidate_evidence_ids(
    decisions: tuple[FieldDecision, ...],
) -> tuple[str, ...]:
    ordered: list[str] = []
    for decision in decisions:
        for evidence_id in _ordered_evidence_ids(list(decision.candidate_values)):
            if evidence_id not in ordered:
                ordered.append(evidence_id)
    return tuple(ordered)


def _unique_reasons(reasons: tuple[ReasonCode, ...]) -> tuple[ReasonCode, ...]:
    return tuple(dict.fromkeys(reasons))


def _index_evidence(
    candidate: CandidateListing,
    document: EvidenceDocument,
) -> dict[str, EvidenceRef]:
    indexed: dict[str, EvidenceRef] = {}
    for evidence in (
        candidate.parent_evidence + document.visible_evidence + document.quarantined_evidence
    ):
        if evidence.id in indexed and indexed[evidence.id] != evidence:
            raise ValueError(f"evidence ID {evidence.id!r} has conflicting definitions")
        indexed[evidence.id] = evidence
    return indexed


def _validate_candidate_evidence(
    candidates: tuple[FieldCandidate, ...],
    evidence_by_id: dict[str, EvidenceRef],
) -> None:
    missing = tuple(
        evidence_id
        for candidate in candidates
        for evidence_id in candidate.evidence_ids
        if evidence_id not in evidence_by_id
    )
    if missing:
        raise ValueError(f"field candidate refers to unknown evidence ID: {missing[0]}")


def _validate_inputs(
    candidate: CandidateListing,
    document: EvidenceDocument,
    extraction: ExtractionResult,
    policy: ReconciliationPolicy,
) -> None:
    if type(candidate) is not CandidateListing:
        raise TypeError("candidate must be CandidateListing")
    if type(document) is not EvidenceDocument:
        raise TypeError("evidence_document must be EvidenceDocument")
    if not isinstance(extraction, ExtractionResult):
        raise TypeError("extraction must provide candidate, page_url, and field_candidates")
    if type(extraction.field_candidates) is not tuple or any(
        type(item) is not FieldCandidate for item in extraction.field_candidates
    ):
        raise TypeError("extraction.field_candidates must be a tuple of FieldCandidate")
    if type(policy) is not ReconciliationPolicy:
        raise TypeError("policy must be ReconciliationPolicy")
    if candidate != extraction.candidate:
        raise ValueError("candidate must match the extraction candidate")
    if candidate.visit_decision is not VisitDecision.VISIT:
        raise ValueError("candidate must have a VISIT decision")
    if candidate.url != document.page_url or candidate.url != extraction.page_url:
        raise ValueError("candidate, evidence document, and extraction URLs must match")
