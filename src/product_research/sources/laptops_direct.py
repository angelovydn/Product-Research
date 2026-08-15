"""Candidate discovery from the trusted Laptops Direct ThinkPad category."""

from __future__ import annotations

from hashlib import sha256
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Comment, Tag

from product_research.fetcher import FetchedPage
from product_research.models import CandidateListing, EvidenceRef, EvidenceSourceKind
from product_research.url_policy import HostRule

SOURCE_NAME = "laptops-direct"
SOURCE_HOSTNAME = "www.laptopsdirect.co.uk"
THINKPAD_CATEGORY_URL = (
    "https://www.laptopsdirect.co.uk/bct/laptops-and-netbooks/laptops/lenovo/thinkpad"
)

_CARD_SELECTOR = "#productList .OfferBox"
_TITLE_LINK_SELECTOR = "h3 a.offerboxtitle[href]"
_DETAIL_PATH_SUFFIX = "/version.asp"
_EXCLUDED_TEXT_PARENTS = frozenset({"script", "style", "template", "noscript"})


class LaptopsDirectSource:
    """Discover inert product candidates from one trusted category page."""

    source = SOURCE_NAME
    seed_url = THINKPAD_CATEGORY_URL
    host_rules = (HostRule(SOURCE_HOSTNAME),)

    def discover_candidates(self, page: FetchedPage) -> tuple[CandidateListing, ...]:
        """Parse genuine product cards without performing any network requests."""

        if type(page) is not FetchedPage:
            raise TypeError("page must be FetchedPage")
        if page.final_url != self.seed_url:
            raise ValueError("page.final_url must match the trusted Laptops Direct seed")

        document = BeautifulSoup(page.body, "html.parser")
        candidates: list[CandidateListing] = []
        seen_urls: set[str] = set()

        for card_index, card in enumerate(document.select(_CARD_SELECTOR), start=1):
            title_link = card.select_one(_TITLE_LINK_SELECTOR)
            if not isinstance(title_link, Tag):
                continue

            raw_title = _listing_card_text(title_link)
            normalized_title = _normalize_text(raw_title)
            raw_href = title_link.get("href")
            if not normalized_title or type(raw_href) is not str:
                continue

            detail_url = _canonical_detail_url(raw_href, page.final_url)
            if detail_url is None or detail_url in seen_urls:
                continue

            evidence_prefix = _evidence_prefix(page.final_url, detail_url)
            selector = f"css:{_CARD_SELECTOR}; card_index={card_index}; css:{_TITLE_LINK_SELECTOR}"
            evidence = (
                EvidenceRef(
                    id=f"{evidence_prefix}-title",
                    page_url=page.final_url,
                    source_kind=EvidenceSourceKind.LISTING_CARD,
                    selector_or_path=selector,
                    raw_text=raw_title,
                    normalized_text=normalized_title,
                    visible=True,
                ),
                EvidenceRef(
                    id=f"{evidence_prefix}-url",
                    page_url=page.final_url,
                    source_kind=EvidenceSourceKind.LISTING_CARD,
                    selector_or_path=f"{selector}@href",
                    raw_text=raw_href,
                    normalized_text=detail_url,
                    visible=True,
                ),
            )
            candidates.append(
                CandidateListing(
                    source=self.source,
                    url=detail_url,
                    listing_title=normalized_title,
                    parent_evidence=evidence,
                )
            )
            seen_urls.add(detail_url)

        return tuple(candidates)


def _canonical_detail_url(raw_href: str, page_url: str) -> str | None:
    if not raw_href or any(
        ord(character) <= 0x20 or ord(character) == 0x7F for character in raw_href
    ):
        return None
    try:
        parsed = urlsplit(urljoin(page_url, raw_href))
        port = parsed.port
    except ValueError:
        return None

    if (
        parsed.scheme.lower() != "https"
        or parsed.hostname != SOURCE_HOSTNAME
        or port not in {None, 443}
        or parsed.username is not None
        or parsed.password is not None
        or not parsed.path.lower().endswith(_DETAIL_PATH_SUFFIX)
    ):
        return None

    return urlunsplit(("https", SOURCE_HOSTNAME, parsed.path, parsed.query, ""))


def _listing_card_text(element: Tag) -> str:
    chunks: list[str] = []
    for string in element.find_all(string=True):
        if isinstance(string, Comment):
            continue
        parent = string.parent
        if isinstance(parent, Tag) and parent.name in _EXCLUDED_TEXT_PARENTS:
            continue
        chunks.append(str(string))
    return " ".join(chunks)


def _normalize_text(value: str) -> str:
    return " ".join(value.split())


def _evidence_prefix(page_url: str, detail_url: str) -> str:
    digest = sha256(f"{page_url}\0{detail_url}".encode()).hexdigest()[:16]
    return f"ld-card-{digest}"
