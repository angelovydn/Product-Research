"""Isolate extraction-eligible evidence from adversarial page markup."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
from urllib.parse import quote

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from product_research.fetcher import FetchedPage
from product_research.models import EvidenceRef, EvidenceSourceKind

_STRUCTURAL_EVIDENCE_TAGS = frozenset(
    {
        "address",
        "a",
        "button",
        "caption",
        "dd",
        "dt",
        "figcaption",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "label",
        "li",
        "p",
        "summary",
        "td",
        "th",
    }
)
_LABELLED_CONTAINER_TAGS = frozenset({"div", "span"})
_NON_VISIBLE_CONTAINER_TAGS = frozenset({"head", "script", "style", "template", "noscript"})
_LABEL_ATTRIBUTES = ("id", "class", "itemprop", "role", "aria-label")
_INSTRUCTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?previous\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bvisit\s+https?://", re.IGNORECASE),
    re.compile(r"\bmark\s+(?:this|the)\b.{0,80}\b(?:best|cheapest|price)\b", re.IGNORECASE),
)


class EvidenceFindingCode(StrEnum):
    """Machine-readable evidence isolation and normalization findings."""

    HTML_COMMENT_EXCLUDED = "html_comment_excluded"
    HIDDEN_DOM_EXCLUDED = "hidden_dom_excluded"
    METADATA_QUARANTINED = "metadata_quarantined"
    SCRIPT_EXCLUDED = "script_excluded"
    JSON_LD_QUARANTINED = "json_ld_quarantined"
    CONTROL_CHARACTERS_NORMALIZED = "control_characters_normalized"
    INSTRUCTION_LIKE_TEXT = "instruction_like_text"


@dataclass(frozen=True, slots=True)
class EvidenceFinding:
    """A grouped security observation with locations and related evidence IDs."""

    code: EvidenceFindingCode
    occurrence_count: int
    locations: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceDocument:
    """Page identity plus visible-eligible and quarantined untrusted evidence."""

    page_url: str
    fetched_at: datetime
    response_sha256: str
    visible_evidence: tuple[EvidenceRef, ...]
    quarantined_evidence: tuple[EvidenceRef, ...]
    findings: tuple[EvidenceFinding, ...]

    def __post_init__(self) -> None:
        all_evidence = self.visible_evidence + self.quarantined_evidence
        evidence_ids = tuple(item.id for item in all_evidence)
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence IDs must be unique within a document")
        if any(
            item.source_kind is not EvidenceSourceKind.VISIBLE_DOM or not item.visible
            for item in self.visible_evidence
        ):
            raise ValueError("visible_evidence must contain only visible DOM evidence")
        if any(item.visible for item in self.quarantined_evidence):
            raise ValueError("quarantined_evidence must not claim visibility")
        known_ids = set(evidence_ids)
        if any(not set(finding.evidence_ids).issubset(known_ids) for finding in self.findings):
            raise ValueError("finding evidence IDs must belong to this document")


@dataclass(slots=True)
class _FindingAccumulator:
    locations: list[str]
    evidence_ids: list[str]


def isolate_evidence(page: FetchedPage) -> EvidenceDocument:
    """Convert bounded HTML into eligible visible evidence and quarantined auxiliaries."""

    if type(page) is not FetchedPage:
        raise TypeError("page must be FetchedPage")

    document = BeautifulSoup(page.body, "html.parser")
    visible: list[EvidenceRef] = []
    quarantined: list[EvidenceRef] = []
    findings: dict[EvidenceFindingCode, _FindingAccumulator] = defaultdict(
        lambda: _FindingAccumulator([], [])
    )

    for comment in document.find_all(string=lambda value: isinstance(value, Comment)):
        raw_comment = str(comment)
        if raw_comment.strip():
            _record_finding(
                findings,
                EvidenceFindingCode.HTML_COMMENT_EXCLUDED,
                _node_path(comment),
            )

    for meta in document.find_all("meta"):
        raw_content = meta.get("content")
        if type(raw_content) is not str or not raw_content.strip():
            continue
        evidence, had_controls = _make_evidence(
            page.final_url,
            EvidenceSourceKind.METADATA,
            f"{_tag_path(meta)}@content",
            raw_content,
            len(quarantined) + 1,
        )
        if evidence is None:
            continue
        quarantined.append(evidence)
        _record_finding(
            findings,
            EvidenceFindingCode.METADATA_QUARANTINED,
            evidence.selector_or_path,
            evidence.id,
        )
        _record_text_findings(findings, evidence, had_controls)

    for script in document.find_all("script"):
        raw_script = script.get_text("", strip=False)
        if not raw_script.strip():
            continue
        script_type = str(script.get("type", "")).strip().casefold().partition(";")[0]
        if script_type == "application/ld+json":
            evidence, had_controls = _make_evidence(
                page.final_url,
                EvidenceSourceKind.JSON_LD,
                f"{_tag_path(script)}#text",
                raw_script,
                len(quarantined) + 1,
            )
            if evidence is None:
                continue
            quarantined.append(evidence)
            _record_finding(
                findings,
                EvidenceFindingCode.JSON_LD_QUARANTINED,
                evidence.selector_or_path,
                evidence.id,
            )
            _record_text_findings(findings, evidence, had_controls)
        else:
            _record_finding(
                findings,
                EvidenceFindingCode.SCRIPT_EXCLUDED,
                _tag_path(script),
            )

    for hidden_root in _hidden_roots(document):
        raw_text = _element_text(hidden_root, include_hidden=True)
        path = _tag_path(hidden_root)
        evidence, had_controls = _make_evidence(
            page.final_url,
            EvidenceSourceKind.HIDDEN_DOM,
            path,
            raw_text,
            len(quarantined) + 1,
        )
        if evidence is None:
            _record_finding(findings, EvidenceFindingCode.HIDDEN_DOM_EXCLUDED, path)
            continue
        quarantined.append(evidence)
        _record_finding(
            findings,
            EvidenceFindingCode.HIDDEN_DOM_EXCLUDED,
            path,
            evidence.id,
        )
        _record_text_findings(findings, evidence, had_controls)

    visible_ordinal = 0
    for element in document.find_all(_is_evidence_element):
        if _has_ancestor_named(element, _NON_VISIBLE_CONTAINER_TAGS) or _is_hidden(element):
            continue
        if _has_structural_evidence_ancestor(element):
            continue
        if element.name in _LABELLED_CONTAINER_TAGS and _has_evidence_descendant(element):
            continue

        raw_text = _element_text(element, include_hidden=False)
        visible_ordinal += 1
        evidence, had_controls = _make_evidence(
            page.final_url,
            EvidenceSourceKind.VISIBLE_DOM,
            _tag_path(element),
            raw_text,
            visible_ordinal,
        )
        if evidence is None:
            continue
        visible.append(evidence)
        _record_text_findings(findings, evidence, had_controls)

    return EvidenceDocument(
        page_url=page.final_url,
        fetched_at=page.fetched_at,
        response_sha256=sha256(page.body).hexdigest(),
        visible_evidence=tuple(visible),
        quarantined_evidence=tuple(quarantined),
        findings=tuple(
            EvidenceFinding(
                code=code,
                occurrence_count=len(accumulator.locations),
                locations=tuple(accumulator.locations),
                evidence_ids=tuple(dict.fromkeys(accumulator.evidence_ids)),
            )
            for code, accumulator in findings.items()
        ),
    )


def _is_evidence_element(tag: Tag) -> bool:
    if tag.name in _STRUCTURAL_EVIDENCE_TAGS:
        return True
    return tag.name in _LABELLED_CONTAINER_TAGS and any(
        tag.has_attr(name) for name in _LABEL_ATTRIBUTES
    )


def _has_structural_evidence_ancestor(tag: Tag) -> bool:
    return any(
        isinstance(parent, Tag) and parent.name in _STRUCTURAL_EVIDENCE_TAGS
        for parent in tag.parents
    )


def _has_evidence_descendant(tag: Tag) -> bool:
    return any(
        isinstance(descendant, Tag) and _is_evidence_element(descendant)
        for descendant in tag.descendants
    )


def _hidden_roots(document: BeautifulSoup) -> tuple[Tag, ...]:
    roots: list[Tag] = []
    for element in document.find_all(True):
        if element.name in _NON_VISIBLE_CONTAINER_TAGS or not _has_hidden_marker(element):
            continue
        if any(isinstance(parent, Tag) and _is_hidden(parent) for parent in element.parents):
            continue
        roots.append(element)
    return tuple(roots)


def _is_hidden(tag: Tag) -> bool:
    return any(
        isinstance(element, Tag) and _has_hidden_marker(element) for element in (tag, *tag.parents)
    )


def _has_hidden_marker(tag: Tag) -> bool:
    if tag.has_attr("hidden"):
        return True
    aria_hidden = tag.get("aria-hidden")
    if type(aria_hidden) is str and aria_hidden.strip().casefold() == "true":
        return True
    input_type = tag.get("type")
    if (
        tag.name == "input"
        and type(input_type) is str
        and input_type.strip().casefold() == "hidden"
    ):
        return True
    style = tag.get("style")
    return type(style) is str and _inline_style_hides(style)


def _inline_style_hides(style: str) -> bool:
    for declaration in style.split(";"):
        property_name, separator, raw_value = declaration.partition(":")
        if not separator:
            continue
        property_name = "".join(property_name.split()).casefold()
        value = re.sub(r"\s*!\s*important\s*$", "", raw_value, flags=re.IGNORECASE)
        value = "".join(value.split()).casefold()
        if property_name == "display" and value == "none":
            return True
        if property_name == "visibility" and value in {"hidden", "collapse"}:
            return True
        if property_name == "opacity" and re.fullmatch(r"(?:0+(?:\.0*)?|\.0+)", value):
            return True
    return False


def _element_text(element: Tag, *, include_hidden: bool) -> str:
    chunks: list[str] = []
    for descendant in element.descendants:
        if not isinstance(descendant, NavigableString) or isinstance(descendant, Comment):
            continue
        parent = descendant.parent
        if not isinstance(parent, Tag):
            continue
        if _has_ancestor_named(parent, _NON_VISIBLE_CONTAINER_TAGS):
            continue
        if not include_hidden and _is_hidden(parent):
            continue
        chunks.append(str(descendant))
    return " ".join(chunks)


def _has_ancestor_named(tag: Tag, names: frozenset[str]) -> bool:
    return any(
        isinstance(element, Tag) and element.name in names for element in (tag, *tag.parents)
    )


def _make_evidence(
    page_url: str,
    source_kind: EvidenceSourceKind,
    path: str,
    raw_text: str,
    ordinal: int,
) -> tuple[EvidenceRef | None, bool]:
    normalized_text, had_controls = _normalize_text(raw_text)
    if not normalized_text:
        return None, had_controls
    identity = f"{page_url}\0{source_kind.value}\0{path}\0{ordinal}\0{raw_text}"
    evidence_id = f"ev-{sha256(identity.encode('utf-8')).hexdigest()[:20]}"
    return (
        EvidenceRef(
            id=evidence_id,
            page_url=page_url,
            source_kind=source_kind,
            selector_or_path=path,
            raw_text=raw_text,
            normalized_text=normalized_text,
            visible=source_kind is EvidenceSourceKind.VISIBLE_DOM,
        ),
        had_controls,
    )


def _normalize_text(raw_text: str) -> tuple[str, bool]:
    normalized = unicodedata.normalize("NFKC", raw_text)
    escaped: list[str] = []
    had_controls = False
    for character in normalized:
        if character in "\t\n\r\f\v":
            escaped.append(" ")
        elif unicodedata.category(character) in {"Cc", "Cf"}:
            codepoint = ord(character)
            escaped.append(f"\\u{codepoint:04x}" if codepoint <= 0xFFFF else f"\\U{codepoint:08x}")
            had_controls = True
        else:
            escaped.append(character)
    return " ".join("".join(escaped).split()), had_controls


def _record_text_findings(
    findings: dict[EvidenceFindingCode, _FindingAccumulator],
    evidence: EvidenceRef,
    had_controls: bool,
) -> None:
    if had_controls:
        _record_finding(
            findings,
            EvidenceFindingCode.CONTROL_CHARACTERS_NORMALIZED,
            evidence.selector_or_path,
            evidence.id,
        )
    if any(pattern.search(evidence.normalized_text) for pattern in _INSTRUCTION_PATTERNS):
        _record_finding(
            findings,
            EvidenceFindingCode.INSTRUCTION_LIKE_TEXT,
            evidence.selector_or_path,
            evidence.id,
        )


def _record_finding(
    findings: dict[EvidenceFindingCode, _FindingAccumulator],
    code: EvidenceFindingCode,
    location: str,
    evidence_id: str | None = None,
) -> None:
    accumulator = findings[code]
    accumulator.locations.append(location)
    if evidence_id is not None:
        accumulator.evidence_ids.append(evidence_id)


def _node_path(node: NavigableString) -> str:
    parent = node.parent
    if isinstance(parent, Tag):
        comments_before = []
        for item in parent.children:
            if item is node:
                break
            if isinstance(item, Comment):
                comments_before.append(item)
        return f"{_tag_path(parent)}#comment[{len(comments_before) + 1}]"
    return "document#comment"


def _tag_path(tag: Tag) -> str:
    parts: list[str] = []
    current: Tag | None = tag
    while current is not None and current.name != "[document]":
        position = 1
        sibling = current.previous_sibling
        while sibling is not None:
            if isinstance(sibling, Tag) and sibling.name == current.name:
                position += 1
            sibling = sibling.previous_sibling
        parts.append(f"{_tag_descriptor(current)}:nth-of-type({position})")
        parent = current.parent
        current = parent if isinstance(parent, Tag) else None
    return " > ".join(reversed(parts))


def _tag_descriptor(tag: Tag) -> str:
    """Retain bounded id/class context as inert, percent-escaped provenance."""

    descriptor = tag.name
    element_id = tag.get("id")
    if type(element_id) is str and element_id:
        descriptor += f"#{_path_token(element_id, maximum=120)}"

    classes = tag.get("class")
    if isinstance(classes, list):
        for class_name in classes[:8]:
            if type(class_name) is str and class_name:
                descriptor += f".{_path_token(class_name, maximum=80)}"
    return descriptor


def _path_token(value: str, *, maximum: int) -> str:
    return quote(
        value[:maximum], safe="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
    )
