"""Evidence-only field extraction for Laptops Direct product pages."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from product_research.evidence import EvidenceDocument
from product_research.models import (
    CandidateListing,
    EvidenceRef,
    EvidenceSourceKind,
    FieldCandidate,
    FieldValue,
    Money,
    ProductField,
    VisitDecision,
)
from product_research.sources.laptops_direct import SOURCE_NAME

_PRIMARY_TITLE_CONTAINER = "#ProductTitle"
_MAIN_PRICE_CONTAINER = ".ProductPrice"
_MAIN_PRICE_VALUE = ".VersionOfferPrice"
_MAIN_PRICE_VALUE_CONTAINER = ".VersionPriceContainer"
_SPECIFICATION_TABLE = "table#gvwSpec"

_GBP_PRICE = re.compile(r"£\s*(\d[\d,]*(?:\s*\.\s*\d{2})?)")
_RAM_WITH_CONTEXT = (
    re.compile(r"(?<![-\d])(\d{1,6})\s*GB\s*(?:of\s*)?(?:RAM|memory)\b", re.IGNORECASE),
    re.compile(r"\b(?:RAM|memory)\s*:\s*(\d{1,6})\s*GB\b", re.IGNORECASE),
)
_CAPACITY = re.compile(r"(?<![-\d])(\d+(?:\.\d+)?)\s*(GB|TB)\b", re.IGNORECASE)
_STORAGE_WITH_TYPE = re.compile(
    r"(?<![-\d])(\d+(?:\.\d+)?)\s*(GB|TB)\s*(NVMe\s+SSD|SSD|HDD|eMMC)\b",
    re.IGNORECASE,
)
_STORAGE_TYPE = re.compile(r"\b(NVMe\s+SSD|SSD|HDD|eMMC)\b", re.IGNORECASE)
_MODEL = re.compile(r"\bThinkPad\s+([A-Z]\d{2}[A-Z]?)\b", re.IGNORECASE)
_CONDITION = re.compile(
    r"^(pristine|excellent|very good|good|fair|new|refurbished)(?:\s+condition)?\s*»?$",
    re.IGNORECASE,
)
_RAM_LABELS = frozenset({"installed ram", "memory", "ram", "total ram"})
_STORAGE_CAPACITY_LABELS = frozenset(
    {
        "hard drive capacity",
        "ssd capacity",
        "storage",
        "storage capacity",
        "total ssd storage",
        "total storage",
        "total storage capacity",
    }
)
_STORAGE_TYPE_LABELS = frozenset({"hard drive type", "storage type"})
_MAX_RAM_GB = 512
_MIN_STORAGE_GB = 16
_MAX_STORAGE_GB = 16 * 1024
_MAX_PRICE = Decimal(1000000)


class ExtractionFindingCode(StrEnum):
    """Machine-readable source extraction problems that do not fail the page."""

    MALFORMED_JSON_LD = "malformed_json_ld"


@dataclass(frozen=True, slots=True)
class ExtractionFinding:
    """A local extraction problem tied to one evidence item."""

    code: ExtractionFindingCode
    evidence_id: str
    detail: str


@dataclass(frozen=True, slots=True)
class ProductExtraction:
    """Evidence-backed field proposals for one selected candidate."""

    candidate: CandidateListing
    page_url: str
    field_candidates: tuple[FieldCandidate, ...]
    findings: tuple[ExtractionFinding, ...] = ()

    def candidates_for(self, field_name: ProductField) -> tuple[FieldCandidate, ...]:
        """Return proposals for one field without resolving contradictions."""

        if type(field_name) is not ProductField:
            raise TypeError("field_name must be ProductField")
        return tuple(
            candidate for candidate in self.field_candidates if candidate.field_name is field_name
        )


@dataclass(slots=True)
class _Proposal:
    field_name: ProductField
    value: FieldValue
    source_kind: EvidenceSourceKind
    evidence_ids: list[str]


class _ProposalAccumulator:
    def __init__(self) -> None:
        self._ordered: list[_Proposal] = []

    def add(
        self,
        field_name: ProductField,
        value: FieldValue,
        evidence: tuple[EvidenceRef, ...],
    ) -> None:
        if not evidence:
            return
        source_kind = evidence[0].source_kind
        if any(item.source_kind is not source_kind for item in evidence):
            raise ValueError("one field proposal cannot mix visible and quarantined evidence")

        existing = next(
            (
                item
                for item in self._ordered
                if item.field_name is field_name
                and item.value == value
                and item.source_kind is source_kind
            ),
            None,
        )
        if existing is None:
            self._ordered.append(
                _Proposal(
                    field_name=field_name,
                    value=value,
                    source_kind=source_kind,
                    evidence_ids=[item.id for item in evidence],
                )
            )
            return
        for item in evidence:
            if item.id not in existing.evidence_ids:
                existing.evidence_ids.append(item.id)

    def build(self) -> tuple[FieldCandidate, ...]:
        return tuple(
            FieldCandidate(
                field_name=item.field_name,
                value=item.value,
                evidence_ids=tuple(item.evidence_ids),
            )
            for item in self._ordered
        )


def extract_product_fields(
    evidence_document: EvidenceDocument,
    candidate: CandidateListing,
) -> ProductExtraction:
    """Propose source-specific fields from isolated in-memory evidence only."""

    if type(evidence_document) is not EvidenceDocument:
        raise TypeError("evidence_document must be EvidenceDocument")
    if type(candidate) is not CandidateListing:
        raise TypeError("candidate must be CandidateListing")
    if candidate.source != SOURCE_NAME:
        raise ValueError("candidate must belong to Laptops Direct")
    if candidate.visit_decision is not VisitDecision.VISIT:
        raise ValueError("candidate must have a VISIT decision")
    if evidence_document.page_url != candidate.url:
        raise ValueError("evidence document must belong to the selected candidate")

    proposals = _ProposalAccumulator()
    findings: list[ExtractionFinding] = []
    visible = evidence_document.visible_evidence

    title_evidence = tuple(item for item in visible if _is_primary_title(item))
    for item in title_evidence:
        title = _clean_text(item.normalized_text, maximum=500)
        if title is None:
            continue
        proposals.add(ProductField.TITLE, title, (item,))
        _extract_title_identity_and_hardware(item, title, proposals)

    _extract_main_prices(visible, proposals)

    for item in visible:
        condition_grade = _parse_condition_summary(item.normalized_text)
        if condition_grade is not None:
            proposals.add(ProductField.CONDITION_GRADE, condition_grade, (item,))

    rows = _specification_rows(visible)
    _extract_specifications(rows, proposals)
    _extract_json_ld(evidence_document, proposals, findings)

    result = ProductExtraction(
        candidate=candidate,
        page_url=evidence_document.page_url,
        field_candidates=proposals.build(),
        findings=tuple(findings),
    )
    _validate_evidence_links(result, evidence_document)
    return result


def _is_primary_title(evidence: EvidenceRef) -> bool:
    return (
        evidence.source_kind is EvidenceSourceKind.VISIBLE_DOM
        and _path_has_marker(evidence.selector_or_path, _PRIMARY_TITLE_CONTAINER)
        and _terminal_tag(evidence.selector_or_path) == "h1"
    )


def _is_main_price(evidence: EvidenceRef) -> bool:
    path = evidence.selector_or_path
    return (
        evidence.source_kind is EvidenceSourceKind.VISIBLE_DOM
        and _path_has_marker(path, _MAIN_PRICE_CONTAINER)
        and _path_has_marker(path, _MAIN_PRICE_VALUE)
        and _path_has_marker(path, _MAIN_PRICE_VALUE_CONTAINER)
    )


def _extract_main_prices(
    evidence: tuple[EvidenceRef, ...],
    proposals: _ProposalAccumulator,
) -> None:
    grouped: dict[str, list[EvidenceRef]] = {}
    for item in evidence:
        if not _is_main_price(item):
            continue
        parts = item.selector_or_path.split(" > ")
        container_index = next(
            (
                index
                for index, part in enumerate(parts)
                if _path_has_marker(part, _MAIN_PRICE_VALUE)
                and _path_has_marker(part, _MAIN_PRICE_VALUE_CONTAINER)
            ),
            None,
        )
        if container_index is None:
            continue
        container_path = " > ".join(parts[: container_index + 1])
        grouped.setdefault(container_path, []).append(item)

    for items in grouped.values():
        combined_text = "".join(item.normalized_text for item in items)
        for price in _parse_gbp_prices(combined_text):
            proposals.add(ProductField.PRICE, price, tuple(items))


def _extract_title_identity_and_hardware(
    evidence: EvidenceRef,
    title: str,
    proposals: _ProposalAccumulator,
) -> None:
    if re.search(r"\bLenovo\b", title, re.IGNORECASE):
        proposals.add(ProductField.BRAND, "Lenovo", (evidence,))

    model = _MODEL.search(title)
    if model is not None:
        model_code = model.group(1).upper()
        proposals.add(ProductField.MODEL, f"ThinkPad {model_code}", (evidence,))

    for ram_gb in _parse_ram_with_context(title):
        proposals.add(ProductField.RAM_GB, ram_gb, (evidence,))
    for storage_gb, storage_type in _parse_typed_storage(title):
        proposals.add(ProductField.STORAGE_GB, storage_gb, (evidence,))
        proposals.add(ProductField.STORAGE_TYPE, storage_type, (evidence,))


def _specification_rows(
    evidence: tuple[EvidenceRef, ...],
) -> dict[str, list[tuple[EvidenceRef, EvidenceRef]]]:
    grouped: dict[str, list[EvidenceRef]] = {}
    for item in evidence:
        if not _path_has_marker(item.selector_or_path, _SPECIFICATION_TABLE):
            continue
        parts = item.selector_or_path.split(" > ")
        row_index = next(
            (index for index, part in enumerate(parts) if part.startswith("tr")),
            None,
        )
        if row_index is None or not any(part.startswith("td") for part in parts[row_index + 1 :]):
            continue
        row_path = " > ".join(parts[: row_index + 1])
        grouped.setdefault(row_path, []).append(item)

    rows: dict[str, list[tuple[EvidenceRef, EvidenceRef]]] = {}
    for cells in grouped.values():
        if len(cells) < 2:
            continue
        label = _normalize_label(cells[0].normalized_text)
        if not label:
            continue
        rows.setdefault(label, []).append((cells[0], cells[1]))
    return rows


def _extract_specifications(
    rows: dict[str, list[tuple[EvidenceRef, EvidenceRef]]],
    proposals: _ProposalAccumulator,
) -> None:
    for label in _RAM_LABELS:
        for label_evidence, value_evidence in rows.get(label, ()):
            for ram_gb in _parse_capacity(
                value_evidence.normalized_text, minimum=1, maximum=_MAX_RAM_GB
            ):
                proposals.add(
                    ProductField.RAM_GB,
                    ram_gb,
                    (label_evidence, value_evidence),
                )

    for label in _STORAGE_CAPACITY_LABELS:
        for label_evidence, value_evidence in rows.get(label, ()):
            for storage_gb in _parse_capacity(
                value_evidence.normalized_text,
                minimum=_MIN_STORAGE_GB,
                maximum=_MAX_STORAGE_GB,
            ):
                proposals.add(
                    ProductField.STORAGE_GB,
                    storage_gb,
                    (label_evidence, value_evidence),
                )

    for label in _STORAGE_TYPE_LABELS:
        for label_evidence, value_evidence in rows.get(label, ()):
            storage_type = _parse_storage_type(value_evidence.normalized_text)
            if storage_type is not None:
                proposals.add(
                    ProductField.STORAGE_TYPE,
                    storage_type,
                    (label_evidence, value_evidence),
                )

    for label_evidence, value_evidence in rows.get("condition", ()):
        condition = _parse_condition(value_evidence.normalized_text)
        if condition is not None:
            proposals.add(
                ProductField.CONDITION,
                condition,
                (label_evidence, value_evidence),
            )

    cpu_parts: list[str] = []
    cpu_evidence: list[EvidenceRef] = []
    for label in ("processor brand", "processor model", "processor number"):
        pairs = rows.get(label, ())
        if not pairs:
            continue
        label_evidence, value_evidence = pairs[0]
        value = _clean_text(value_evidence.normalized_text, maximum=120)
        if value is None:
            continue
        cpu_parts.append(value)
        cpu_evidence.extend((label_evidence, value_evidence))
    cpu = _join_cpu_parts(cpu_parts)
    if cpu is not None:
        proposals.add(ProductField.CPU, cpu, tuple(cpu_evidence))


def _extract_json_ld(
    document: EvidenceDocument,
    proposals: _ProposalAccumulator,
    findings: list[ExtractionFinding],
) -> None:
    for evidence in document.quarantined_evidence:
        if evidence.source_kind is not EvidenceSourceKind.JSON_LD:
            continue
        try:
            payload = json.loads(
                evidence.raw_text,
                parse_float=Decimal,
                parse_int=Decimal,
            )
        except (json.JSONDecodeError, RecursionError, ValueError) as error:
            findings.append(
                ExtractionFinding(
                    code=ExtractionFindingCode.MALFORMED_JSON_LD,
                    evidence_id=evidence.id,
                    detail=type(error).__name__,
                )
            )
            continue

        for product in _product_nodes(payload):
            _extract_json_product(product, evidence, proposals)


def _product_nodes(payload: object) -> tuple[dict[str, object], ...]:
    possible: list[object] = []
    if type(payload) is dict:
        possible.append(payload)
        graph = payload.get("@graph")
        if type(graph) is list:
            possible.extend(graph)
    elif type(payload) is list:
        possible.extend(payload)

    return tuple(
        item
        for item in possible
        if type(item) is dict and _is_schema_type(item.get("@type"), "Product")
    )


def _extract_json_product(
    product: dict[str, object],
    evidence: EvidenceRef,
    proposals: _ProposalAccumulator,
) -> None:
    name = _clean_text(product.get("name"), maximum=500)
    if name is not None:
        proposals.add(ProductField.TITLE, name, (evidence,))

    brand_value = product.get("brand")
    if type(brand_value) is dict:
        brand_value = brand_value.get("name")
    brand = _clean_text(brand_value, maximum=100)
    if brand is not None:
        proposals.add(ProductField.BRAND, brand, (evidence,))

    model = _clean_text(product.get("model"), maximum=150)
    if model is not None:
        proposals.add(ProductField.MODEL, model, (evidence,))

    offers = product.get("offers")
    offer_items = offers if type(offers) is list else [offers]
    for offer in offer_items:
        if type(offer) is not dict:
            continue
        currency = _clean_text(offer.get("priceCurrency"), maximum=3)
        amount = _positive_decimal(offer.get("price"), maximum=_MAX_PRICE)
        if (
            currency is None
            or len(currency) != 3
            or not currency.isascii()
            or not currency.isalpha()
            or amount is None
        ):
            continue
        proposals.add(ProductField.PRICE, Money(amount, currency), (evidence,))


def _is_schema_type(value: object, expected: str) -> bool:
    if type(value) is str:
        return value.casefold() == expected.casefold()
    if type(value) is list:
        return any(type(item) is str and item.casefold() == expected.casefold() for item in value)
    return False


def _parse_gbp_prices(value: str) -> tuple[Money, ...]:
    prices: list[Money] = []
    for match in _GBP_PRICE.finditer(value):
        amount = _positive_decimal(
            match.group(1).replace(",", "").replace(" ", ""), maximum=_MAX_PRICE
        )
        if amount is not None:
            price = Money(amount, "GBP")
            if price not in prices:
                prices.append(price)
    return tuple(prices)


def _parse_ram_with_context(value: str) -> tuple[int, ...]:
    capacities = (
        int(match.group(1)) for pattern in _RAM_WITH_CONTEXT for match in pattern.finditer(value)
    )
    return tuple(dict.fromkeys(item for item in capacities if 1 <= item <= _MAX_RAM_GB))


def _parse_typed_storage(value: str) -> tuple[tuple[int, str], ...]:
    parsed: list[tuple[int, str]] = []
    for match in _STORAGE_WITH_TYPE.finditer(value):
        capacity = _capacity_to_gb(match.group(1), match.group(2))
        storage_type = _normalize_storage_type(match.group(3))
        if capacity is None or not _MIN_STORAGE_GB <= capacity <= _MAX_STORAGE_GB:
            continue
        item = (capacity, storage_type)
        if item not in parsed:
            parsed.append(item)
    return tuple(parsed)


def _parse_capacity(value: str, *, minimum: int, maximum: int) -> tuple[int, ...]:
    parsed: list[int] = []
    for match in _CAPACITY.finditer(value):
        capacity = _capacity_to_gb(match.group(1), match.group(2))
        if capacity is not None and minimum <= capacity <= maximum and capacity not in parsed:
            parsed.append(capacity)
    return tuple(parsed)


def _capacity_to_gb(amount_text: str, unit: str) -> int | None:
    try:
        amount = Decimal(amount_text)
    except InvalidOperation:
        return None
    if not amount.is_finite() or amount <= 0:
        return None
    if unit.casefold() == "tb":
        amount *= 1024
    if amount != amount.to_integral_value():
        return None
    return int(amount)


def _parse_storage_type(value: str) -> str | None:
    match = _STORAGE_TYPE.search(value)
    return _normalize_storage_type(match.group(1)) if match is not None else None


def _normalize_storage_type(value: str) -> str:
    normalized = " ".join(value.casefold().split())
    return {
        "emmc": "eMMC",
        "hdd": "HDD",
        "nvme ssd": "NVMe SSD",
        "ssd": "SSD",
    }[normalized]


def _parse_condition(value: str) -> str | None:
    match = _CONDITION.fullmatch(" ".join(value.split()))
    return match.group(1).title() if match is not None else None


def _parse_condition_summary(value: str) -> str | None:
    if "condition" not in value.casefold():
        return None
    return _parse_condition(value)


def _join_cpu_parts(parts: list[str]) -> str | None:
    combined = ""
    for part in parts:
        if not combined or combined.casefold() in part.casefold():
            combined = part
        elif part.casefold() not in combined.casefold():
            combined = f"{combined} {part}"
    return combined or None


def _positive_decimal(value: object, *, maximum: Decimal) -> Decimal | None:
    if type(value) is Decimal:
        amount = value
    elif type(value) is str:
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            return None
    else:
        return None
    if not amount.is_finite() or amount <= 0 or amount > maximum:
        return None
    return amount


def _clean_text(value: object, *, maximum: int) -> str | None:
    if type(value) is not str:
        return None
    normalized = unicodedata.normalize("NFKC", value)
    escaped: list[str] = []
    for character in normalized:
        if character in "\t\n\r\f\v":
            escaped.append(" ")
        elif unicodedata.category(character) in {"Cc", "Cf"}:
            codepoint = ord(character)
            escaped.append(f"\\u{codepoint:04x}" if codepoint <= 0xFFFF else f"\\U{codepoint:08x}")
        else:
            escaped.append(character)
    cleaned = " ".join("".join(escaped).split())
    return cleaned if cleaned and len(cleaned) <= maximum else None


def _normalize_label(value: str) -> str:
    return " ".join(value.casefold().strip().rstrip(":").split())


def _terminal_tag(path: str) -> str:
    terminal = path.rsplit(" > ", maxsplit=1)[-1]
    return terminal.split("#", maxsplit=1)[0].split(".", maxsplit=1)[0].split(":", maxsplit=1)[0]


def _path_has_marker(path: str, marker: str) -> bool:
    return re.search(rf"{re.escape(marker)}(?=[.#:]|$)", path) is not None


def _validate_evidence_links(
    extraction: ProductExtraction,
    document: EvidenceDocument,
) -> None:
    known_ids = {
        evidence.id for evidence in document.visible_evidence + document.quarantined_evidence
    }
    if any(
        evidence_id not in known_ids
        for candidate in extraction.field_candidates
        for evidence_id in candidate.evidence_ids
    ):
        raise ValueError("field candidate refers to evidence outside the document")
