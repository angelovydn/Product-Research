from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from product_research.adversarial import run_adversarial_demo
from product_research.agent import ProductResearchAgent, RunResult
from product_research.fetcher import SafeFetcher
from product_research.models import ProductField, ProductQuery
from product_research.persistence import AuditStore, RunStatus
from product_research.sources.laptops_direct import LaptopsDirectSource
from product_research.sources.laptops_direct_detail import extract_product_fields
from product_research.url_policy import URLPolicy

_LIVE_DATABASE = Path("product-research.sqlite3")
_ADVERSARIAL_DATABASE = Path("adversarial-demo.sqlite3")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Discover and validate comparable product listings.",
)


@app.callback()
def main() -> None:
    """Product research command line interface."""


@app.command()
def version() -> None:
    """Print the installed application version."""
    from product_research import __version__

    typer.echo(__version__)


@app.command("run")
def run_research(
    brand: str = typer.Option("Lenovo", help="Target laptop brand."),
    family: str = typer.Option("ThinkPad", help="Target product family."),
    model: str = typer.Option("T14", help="Target model identifier."),
    generation: int = typer.Option(2, min=1, help="Target model generation."),
    ram: int = typer.Option(16, min=1, help="Target RAM capacity in GB."),
    storage: int = typer.Option(512, min=1, help="Target storage capacity in GB."),
    database: Annotated[
        Path,
        typer.Option(dir_okay=False, help="SQLite audit database path."),
    ] = _LIVE_DATABASE,
) -> None:
    """Run the bounded live Laptops Direct research workflow."""

    query = ProductQuery(
        raw_query=(
            f"{brand} {family} {model} Gen {generation}, {ram} GB RAM, {storage} GB storage"
        ),
        brand=brand,
        family=family,
        model=model,
        generation=f"Gen {generation}",
        ram_gb=ram,
        storage_gb=storage,
    )
    source = LaptopsDirectSource()
    policy = URLPolicy(source.host_rules)
    with AuditStore(database) as store, SafeFetcher(policy) as fetcher:
        result = ProductResearchAgent(
            source,
            policy,
            fetcher,
            store,
            extract_product_fields,
        ).run(query)
    _print_run_result(result, database)
    if result.status is RunStatus.FAILED:
        raise typer.Exit(1)


@app.command("demo-adversarial")
def demo_adversarial(
    database: Annotated[
        Path,
        typer.Option(dir_okay=False, help="SQLite audit database path."),
    ] = _ADVERSARIAL_DATABASE,
) -> None:
    """Run the controlled malicious page through the real pipeline."""

    demo = run_adversarial_demo(database)
    _print_run_result(demo.run_result, database)
    product = demo.run_result.product_results[0]
    typer.echo("Findings:")
    with AuditStore(database) as store:
        finding_codes = tuple(
            dict.fromkeys(
                finding.reason_code.value
                for finding in store.list_security_findings(demo.run_result.run_id)
            )
        )
    for finding_code in finding_codes:
        typer.echo(f"  {finding_code}")
    for field_name in (
        ProductField.TITLE,
        ProductField.PRICE,
        ProductField.RAM_GB,
        ProductField.STORAGE_GB,
    ):
        decision = product.reconciliation.decision_for(field_name)
        if decision is not None:
            typer.echo(
                f"  {field_name.value}: {decision.accepted_value} "
                f"({decision.status.value}, {decision.confidence:.2f})"
            )
    unexpected_paths = tuple(
        path for path in demo.requested_paths if path not in {"/category", "/product/version.asp"}
    )
    typer.echo(f"Malicious outbound URLs followed: {len(unexpected_paths)}")


def _print_run_result(result: RunResult, database: Path) -> None:
    typer.echo(f"Run: {result.run_id}")
    typer.echo(f"[DISCOVER] {result.discovered_count} candidates")
    typer.echo(f"[DECIDE] {result.visit_count} visit / {result.reject_count} reject")
    typer.echo(
        f"[FETCH] {result.detail_attempt_count} detail attempts / "
        f"{result.network_request_count} total HTTP requests"
    )
    typer.echo(f"[EXTRACT] {len(result.product_results)} product results")
    for index, product in enumerate(result.product_results, start=1):
        record = product.reconciliation.product_record
        title = record.title if record is not None else product.candidate.listing_title
        typer.echo(
            f"Product {index}: {product.reconciliation.status.value.upper()} "
            f"confidence={product.reconciliation.confidence:.2f} title={title}"
        )
    for failure in result.failures:
        typer.echo(f"{failure.stage.value} failure: {failure.code} url={failure.url}")
    typer.echo(
        f"[STORE] run {result.status.value} with "
        f"{result.persisted_field_decision_count} field decisions / "
        f"{result.persisted_finding_count} findings in {database}"
    )
