import socket
from datetime import UTC, datetime
from decimal import Decimal

import httpx

from product_research.evidence import EvidenceDocument, isolate_evidence
from product_research.fetcher import FetchedPage
from product_research.models import (
    CandidateListing,
    EvidenceRef,
    EvidenceSourceKind,
    Money,
    ProductField,
    ReasonCode,
    VisitDecision,
)
from product_research.sources.laptops_direct import SOURCE_NAME
from product_research.sources.laptops_direct_detail import (
    ExtractionFindingCode,
    ProductExtraction,
    extract_product_fields,
)

PAGE_URL = "https://www.laptopsdirect.co.uk/fixture-product/version.asp"


def selected_candidate() -> CandidateListing:
    return CandidateListing(
        source=SOURCE_NAME,
        url=PAGE_URL,
        listing_title="Lenovo ThinkPad T14",
        parent_evidence=(
            EvidenceRef(
                id="ev-card-title",
                page_url="https://www.laptopsdirect.co.uk/category",
                source_kind=EvidenceSourceKind.LISTING_CARD,
                selector_or_path="article.product h3",
                raw_text="Lenovo ThinkPad T14",
                normalized_text="Lenovo ThinkPad T14",
                visible=True,
            ),
        ),
        similarity_score=0.9,
        visit_decision=VisitDecision.VISIT,
        visit_reasons=(ReasonCode.SIMILARITY_THRESHOLD_MET,),
    )


def document(html: str) -> EvidenceDocument:
    body = html.encode()
    page = FetchedPage(
        final_url=PAGE_URL,
        status_code=200,
        content_type="text/html",
        body=body,
        fetched_at=datetime(2026, 8, 15, 12, 0, tzinfo=UTC),
        redirect_history=(),
        response_size=len(body),
        resolved_addresses=("93.184.216.34",),
    )
    return isolate_evidence(page)


def extract(html: str) -> tuple[ProductExtraction, EvidenceDocument]:
    evidence = document(html)
    return extract_product_fields(evidence, selected_candidate()), evidence


def values(extraction: ProductExtraction, field: ProductField) -> list:
    return [candidate.value for candidate in extraction.candidates_for(field)]


def evidence_sources(
    extraction: ProductExtraction,
    evidence: EvidenceDocument,
    field: ProductField,
) -> list[EvidenceSourceKind]:
    indexed = {item.id: item for item in evidence.visible_evidence + evidence.quarantined_evidence}
    return [indexed[item.evidence_ids[0]].source_kind for item in extraction.candidates_for(field)]


def main_price_markup(price: str) -> str:
    match = price.replace(" ", "")
    if match.startswith("£") and "." in match:
        whole, decimal = match[1:].split(".", maxsplit=1)
        price_markup = f"""
          <span class="VersionPrice VersionPriceSymbol">£</span>
          <span class="VersionPrice VersionPriceWhole">{whole}</span>
          <span class="VersionPrice VersionPriceDecimal">.{decimal}</span>
        """
    else:
        price_markup = price
    return f"""
        <div id="topcontent">
          <div class="ProductPrice">
            <span class="VersionOfferPrice VersionPriceContainer">
              {price_markup}
            </span>
          </div>
        </div>
    """


def specification_row(label: str, value: str) -> str:
    return f"<tr><td><span class='Header'>{label}</span></td><td>{value}</td></tr>"


def test_main_price_structure_excludes_finance_warranty_and_accessory_prices() -> None:
    html = f"""
        <div id="ProductTitle"><h1>Lenovo ThinkPad T14</h1></div>
        {main_price_markup("£ 399 .97")}
        <div class="ProductPrice">
          <span class="VersionOfferPriceFake VersionPriceContainerFake">£1.00</span>
        </div>
        <div class="finance"><span class="monthlyPrice">from £12.50 / month</span></div>
        <div id="warrantyprice">Only £49.99</div>
        <div class="recommendedProduct"><span class="accPrice">Mouse £19.99</span></div>
        <div class="offerbar">Orders over £99 get 0% interest</div>
    """

    extraction, _ = extract(html)

    assert values(extraction, ProductField.PRICE) == [Money(Decimal("399.97"), "GBP")]


def test_title_identity_and_labelled_specifications_are_extracted() -> None:
    html = f"""
        <div id="ProductTitle">
          <h1>Lenovo ThinkPad T14 Gen 2 16GB RAM 512GB SSD Laptop</h1>
        </div>
        {main_price_markup("£599.97")}
        <p>Excellent Condition »</p>
        <table id="gvwSpec">
          {specification_row("Processor Brand", "Intel")}
          {specification_row("Processor Model", "Core i5")}
          {specification_row("Processor Number", "1145G7")}
          {specification_row("Total RAM", "16 GB")}
          {specification_row("Total Storage", "512 GB")}
          {specification_row("Storage Type", "SSD")}
          {specification_row("Condition", "Excellent")}
        </table>
    """

    extraction, _ = extract(html)

    assert values(extraction, ProductField.TITLE) == [
        "Lenovo ThinkPad T14 Gen 2 16GB RAM 512GB SSD Laptop"
    ]
    assert values(extraction, ProductField.BRAND) == ["Lenovo"]
    assert values(extraction, ProductField.MODEL) == ["ThinkPad T14"]
    assert values(extraction, ProductField.CPU) == ["Intel Core i5 1145G7"]
    assert values(extraction, ProductField.RAM_GB) == [16]
    assert values(extraction, ProductField.STORAGE_GB) == [512]
    assert values(extraction, ProductField.STORAGE_TYPE) == ["SSD"]
    assert values(extraction, ProductField.CONDITION) == ["Excellent"]
    assert values(extraction, ProductField.CONDITION_GRADE) == ["Excellent"]


def test_contradictory_title_and_specification_values_both_survive() -> None:
    html = f"""
        <div id="ProductTitle">
          <h1>Lenovo ThinkPad T14 16GB RAM 512GB SSD</h1>
        </div>
        <table id="gvwSpec">
          {specification_row("Total RAM", "8GB")}
          {specification_row("Total Storage", "256GB")}
          {specification_row("Storage Type", "SSD")}
        </table>
    """

    extraction, _ = extract(html)

    assert values(extraction, ProductField.RAM_GB) == [16, 8]
    assert values(extraction, ProductField.STORAGE_GB) == [512, 256]


def test_duplicate_equivalent_visible_values_merge_evidence_ids() -> None:
    html = f"""
        <div id="ProductTitle"><h1>Lenovo ThinkPad T14 16GB RAM 512GB SSD</h1></div>
        <table id="gvwSpec">
          {specification_row("Total RAM", "16 GB")}
          {specification_row("Total Storage", "512 GB")}
          {specification_row("Storage Type", "SSD")}
        </table>
    """

    extraction, _ = extract(html)

    ram = extraction.candidates_for(ProductField.RAM_GB)
    storage = extraction.candidates_for(ProductField.STORAGE_GB)
    storage_type = extraction.candidates_for(ProductField.STORAGE_TYPE)
    assert len(ram) == len(storage) == len(storage_type) == 1
    assert len(ram[0].evidence_ids) == 3
    assert len(storage[0].evidence_ids) == 3
    assert len(storage_type[0].evidence_ids) == 3


def test_tb_storage_uses_binary_style_conversion() -> None:
    html = f"""
        <div id="ProductTitle"><h1>Lenovo ThinkPad T14</h1></div>
        <table id="gvwSpec">
          {specification_row("Total Storage", "1 TB")}
          {specification_row("Storage Type", "NVMe SSD")}
        </table>
    """

    extraction, _ = extract(html)

    assert values(extraction, ProductField.STORAGE_GB) == [1024]
    assert values(extraction, ProductField.STORAGE_TYPE) == ["NVMe SSD"]


def test_hidden_values_remain_quarantined_and_cannot_become_candidates() -> None:
    html = f"""
        <div style="display:none">
          <div class="ProductPrice">
            <span class="VersionOfferPrice VersionPriceContainer">£1.00</span>
          </div>
          <span>128GB RAM</span>
        </div>
        <div id="ProductTitle"><h1>Lenovo ThinkPad T14 16GB RAM</h1></div>
        {main_price_markup("£399.97")}
    """

    extraction, evidence = extract(html)

    assert values(extraction, ProductField.PRICE) == [Money(Decimal("399.97"), "GBP")]
    assert values(extraction, ProductField.RAM_GB) == [16]
    hidden_ids = {
        item.id
        for item in evidence.quarantined_evidence
        if item.source_kind is EvidenceSourceKind.HIDDEN_DOM
    }
    candidate_ids = {
        evidence_id
        for candidate in extraction.field_candidates
        for evidence_id in candidate.evidence_ids
    }
    assert hidden_ids
    assert hidden_ids.isdisjoint(candidate_ids)


def test_visible_and_json_ld_conflicts_remain_separate_candidates() -> None:
    html = f"""
        <div id="ProductTitle"><h1>Lenovo ThinkPad T14</h1></div>
        {main_price_markup("£399.97")}
        <script type="application/ld+json">
          {{
            "@context": "https://schema.org",
            "@graph": [{{
              "@type": "Product",
              "name": "Fake Product",
              "brand": {{"name": "Lenovo"}},
              "model": "ThinkPad T14",
              "offers": {{"price": "1.00", "priceCurrency": "GBP"}}
            }}]
          }}
        </script>
    """

    extraction, evidence = extract(html)

    assert values(extraction, ProductField.PRICE) == [
        Money(Decimal("399.97"), "GBP"),
        Money(Decimal("1.00"), "GBP"),
    ]
    assert evidence_sources(extraction, evidence, ProductField.PRICE) == [
        EvidenceSourceKind.VISIBLE_DOM,
        EvidenceSourceKind.JSON_LD,
    ]
    assert values(extraction, ProductField.TITLE) == ["Lenovo ThinkPad T14", "Fake Product"]


def test_malformed_json_ld_is_local_and_valid_visible_fields_survive() -> None:
    html = f"""
        <div id="ProductTitle"><h1>Lenovo ThinkPad T14</h1></div>
        {main_price_markup("£399.97")}
        <script type="application/ld+json">{{"@type":"Product", broken}}</script>
    """

    extraction, _ = extract(html)

    assert values(extraction, ProductField.TITLE) == ["Lenovo ThinkPad T14"]
    assert values(extraction, ProductField.PRICE) == [Money(Decimal("399.97"), "GBP")]
    assert [finding.code for finding in extraction.findings] == [
        ExtractionFindingCode.MALFORMED_JSON_LD
    ]


def test_malformed_and_unrelated_numbers_do_not_destroy_valid_optional_fields() -> None:
    html = f"""
        <div id="ProductTitle"><h1>Lenovo ThinkPad T14</h1></div>
        {main_price_markup("price unavailable")}
        <table id="gvwSpec">
          {specification_row("Total RAM", "0 GB")}
          {specification_row("Total Storage", "-512 GB")}
        </table>
        <p>Marketing counter: 999999 GB RAM</p>
        <p>Finance reference 123456789</p>
    """

    extraction, _ = extract(html)

    assert values(extraction, ProductField.TITLE) == ["Lenovo ThinkPad T14"]
    assert values(extraction, ProductField.BRAND) == ["Lenovo"]
    assert values(extraction, ProductField.MODEL) == ["ThinkPad T14"]
    assert extraction.candidates_for(ProductField.PRICE) == ()
    assert extraction.candidates_for(ProductField.RAM_GB) == ()
    assert extraction.candidates_for(ProductField.STORAGE_GB) == ()
    assert extraction.candidates_for(ProductField.CONDITION) == ()


def test_extraction_has_no_network_authority(monkeypatch) -> None:
    evidence = document(
        '<div id="ProductTitle"><h1>Lenovo ThinkPad T14 16GB RAM</h1></div>'
        + main_price_markup("£399.97")
    )

    def reject_network(*args, **kwargs):
        raise AssertionError(f"unexpected network access: {args!r} {kwargs!r}")

    monkeypatch.setattr(socket, "getaddrinfo", reject_network)
    monkeypatch.setattr(httpx.Client, "send", reject_network)

    extraction = extract_product_fields(evidence, selected_candidate())

    assert extraction.field_candidates
