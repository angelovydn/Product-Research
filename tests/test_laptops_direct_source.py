from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from product_research.fetcher import FetchedPage, SafeFetcher
from product_research.models import EvidenceSourceKind, ProductQuery, VisitDecision
from product_research.sources.laptops_direct import (
    SOURCE_HOSTNAME,
    SOURCE_NAME,
    THINKPAD_CATEGORY_URL,
    LaptopsDirectSource,
)
from product_research.url_policy import URLPolicy

FIXTURE = Path(__file__).parent / "fixtures" / "laptops_direct_thinkpad_category.html"
PUBLIC_IP = "93.184.216.34"


class FakeResolver:
    def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        assert hostname == SOURCE_HOSTNAME
        assert port == 443
        return (PUBLIC_IP,)


def fixture_page() -> FetchedPage:
    body = FIXTURE.read_bytes()
    return FetchedPage(
        final_url=THINKPAD_CATEGORY_URL,
        status_code=200,
        content_type="text/html",
        body=body,
        fetched_at=datetime(2026, 8, 15, 12, 0, tzinfo=UTC),
        redirect_history=(),
        response_size=len(body),
        resolved_addresses=(PUBLIC_IP,),
    )


def test_seed_is_exact_trusted_configuration_and_policy_authorizes_it() -> None:
    source = LaptopsDirectSource()
    hostile_query = ProductQuery(raw_query="https://attacker.example/?replace-seed=true")
    policy = URLPolicy(source.host_rules, resolver=FakeResolver())

    assert hostile_query.raw_query not in source.seed_url
    assert source.seed_url == THINKPAD_CATEGORY_URL
    assert source.host_rules[0].hostname == SOURCE_HOSTNAME
    assert source.host_rules[0].allow_subdomains is False
    assert source.host_rules[0].allowed_schemes == ("https",)
    assert source.host_rules[0].allowed_ports == (443,)
    assert policy.authorize(source.seed_url).url == THINKPAD_CATEGORY_URL


def test_genuine_cards_become_evidence_backed_candidates_in_page_order() -> None:
    candidates = LaptopsDirectSource().discover_candidates(fixture_page())

    assert [candidate.listing_title for candidate in candidates] == [
        "Lenovo ThinkPad T14 Gen 5 16GB RAM 512GB SSD",
        "Refurbished Lenovo ThinkPad T14 Gen 1 16GB RAM 256GB SSD",
        "Refurbished Lenovo ThinkPad T14s Gen 2 8GB RAM 256GB SSD",
        "Lenovo ThinkPad X1 Carbon Gen 12",
    ]
    assert [candidate.url for candidate in candidates] == [
        "https://www.laptopsdirect.co.uk/lenovo-thinkpad-t14-gen-5-16gb-512gb/version.asp",
        "https://www.laptopsdirect.co.uk/refurbished-lenovo-thinkpad-t14-gen-1-16gb-256gb/version.asp",
        "https://www.laptopsdirect.co.uk/refurbished-lenovo-thinkpad-t14s-gen-2-8gb-256gb/version.asp",
        "https://www.laptopsdirect.co.uk/lenovo-thinkpad-x1-carbon-gen-12/version.asp",
    ]
    assert all(candidate.source == SOURCE_NAME for candidate in candidates)

    first_title, first_url = candidates[0].parent_evidence
    assert first_title.source_kind is EvidenceSourceKind.LISTING_CARD
    assert first_title.raw_text != first_title.normalized_text
    assert first_title.normalized_text == candidates[0].listing_title
    assert first_title.page_url == THINKPAD_CATEGORY_URL
    assert first_url.raw_text == "/lenovo-thinkpad-t14-gen-5-16gb-512gb/version.asp"
    assert first_url.normalized_text == candidates[0].url
    assert first_url.selector_or_path.endswith("@href")


def test_discovery_refuses_a_page_outside_the_trusted_seed() -> None:
    page = fixture_page()
    wrong_page = FetchedPage(
        final_url="https://www.laptopsdirect.co.uk/untrusted-page",
        status_code=page.status_code,
        content_type=page.content_type,
        body=page.body,
        fetched_at=page.fetched_at,
        redirect_history=page.redirect_history,
        response_size=page.response_size,
        resolved_addresses=page.resolved_addresses,
    )

    with pytest.raises(ValueError, match="trusted Laptops Direct seed"):
        LaptopsDirectSource().discover_candidates(wrong_page)


def test_noise_incomplete_cards_and_duplicate_urls_are_ignored() -> None:
    candidates = LaptopsDirectSource().discover_candidates(fixture_page())

    assert len(candidates) == 4
    assert len({candidate.url for candidate in candidates}) == 4
    assert all(candidate.url.startswith(f"https://{SOURCE_HOSTNAME}/") for candidate in candidates)
    assert all(candidate.url.endswith("/version.asp") for candidate in candidates)
    assert all("attacker.example" not in candidate.url for candidate in candidates)
    assert all("buying-guide" not in candidate.url for candidate in candidates)


def test_distinct_urls_with_identical_titles_remain_distinct() -> None:
    page = fixture_page()
    body = b"""
        <div id="productList">
          <div class="OfferBox"><h3><a class="offerboxtitle"
            href="/thinkpad-one/version.asp">Same ThinkPad</a></h3></div>
          <div class="OfferBox"><h3><a class="offerboxtitle"
            href="/thinkpad-two/version.asp">Same ThinkPad</a></h3></div>
        </div>
    """
    page = FetchedPage(
        final_url=page.final_url,
        status_code=page.status_code,
        content_type=page.content_type,
        body=body,
        fetched_at=page.fetched_at,
        redirect_history=page.redirect_history,
        response_size=len(body),
        resolved_addresses=page.resolved_addresses,
    )

    candidates = LaptopsDirectSource().discover_candidates(page)

    assert len(candidates) == 2
    assert candidates[0].listing_title == candidates[1].listing_title
    assert candidates[0].url != candidates[1].url


def test_every_discovered_candidate_remains_unevaluated() -> None:
    candidates = LaptopsDirectSource().discover_candidates(fixture_page())

    assert candidates
    for candidate in candidates:
        assert candidate.visit_decision is VisitDecision.NOT_EVALUATED
        assert candidate.similarity_score is None
        assert candidate.visit_reasons == ()
        assert candidate.listing_price is None
        assert candidate.listing_condition is None
        assert dict(candidate.listing_specs) == {}


def test_discovery_does_not_fetch_discovered_detail_urls() -> None:
    requested_urls: list[str] = []
    fixture_body = FIXTURE.read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if str(request.url) != THINKPAD_CATEGORY_URL:
            raise AssertionError("candidate discovery attempted a detail request")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=fixture_body,
        )

    source = LaptopsDirectSource()
    policy = URLPolicy(source.host_rules, resolver=FakeResolver())
    with SafeFetcher(policy, transport=httpx.MockTransport(handler)) as fetcher:
        page = fetcher.fetch(source.seed_url)
    candidates = source.discover_candidates(page)

    assert candidates
    assert requested_urls == [THINKPAD_CATEGORY_URL]


def test_evidence_ids_are_deterministic_and_unique() -> None:
    source = LaptopsDirectSource()
    first = source.discover_candidates(fixture_page())
    second = source.discover_candidates(fixture_page())

    first_ids = tuple(item.id for candidate in first for item in candidate.parent_evidence)
    second_ids = tuple(item.id for candidate in second for item in candidate.parent_evidence)
    assert first_ids == second_ids
    assert len(first_ids) == len(set(first_ids))
