from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from product_research.adversarial import run_adversarial_demo
from product_research.agent import ProductResearchAgent
from product_research.fetcher import SafeFetcher
from product_research.matching import MatchingPolicy
from product_research.models import ProductQuery
from product_research.persistence import AuditStore, RunStatus
from product_research.presentation import TerminalRenderer, build_run_report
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
    matching_policy = MatchingPolicy()
    renderer = TerminalRenderer()
    renderer.render_header(
        query,
        source="Laptops Direct",
        detail_budget=matching_policy.maximum_visits,
    )
    with AuditStore(database) as store, SafeFetcher(policy) as fetcher:
        result = ProductResearchAgent(
            source,
            policy,
            fetcher,
            store,
            extract_product_fields,
            matching_policy=matching_policy,
        ).run(query)
        report = build_run_report(
            store,
            result.run_id,
            database,
            live_result=result,
        )
    renderer.render_run(report)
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
    with AuditStore(database) as store:
        report = build_run_report(
            store,
            demo.run_result.run_id,
            database,
            live_result=demo.run_result,
        )
    TerminalRenderer().render_adversarial(
        report,
        malicious_outbound_request_count=demo.malicious_outbound_request_count,
    )


@app.command("results")
def show_results(
    latest: Annotated[
        bool,
        typer.Option("--latest", help="Show the most recently started stored run."),
    ] = False,
    run_id: Annotated[
        str | None,
        typer.Option("--run", help="Show one specific stored run ID."),
    ] = None,
    database: Annotated[
        Path,
        typer.Option(dir_okay=False, help="Existing SQLite audit database path."),
    ] = _LIVE_DATABASE,
) -> None:
    """Render a stored run without fetching any web pages."""

    if latest and run_id is not None:
        raise typer.BadParameter("choose either --latest or --run")
    _require_existing_database(database)
    with AuditStore(database) as store:
        selected_run_id = run_id or store.get_latest_run_id()
        if selected_run_id is None:
            raise typer.BadParameter("the audit database contains no runs")
        try:
            report = build_run_report(store, selected_run_id, database)
        except KeyError as error:
            raise typer.BadParameter(f"unknown run ID: {selected_run_id}") from error
    TerminalRenderer().render_run(report, include_header=True)


@app.command("inspect")
def inspect_record(
    record_id: Annotated[
        int,
        typer.Option("--record", min=1, help="Stored product record ID."),
    ],
    database: Annotated[
        Path,
        typer.Option(dir_okay=False, help="Existing SQLite audit database path."),
    ] = _LIVE_DATABASE,
) -> None:
    """Inspect one stored product record and its supporting evidence."""

    _require_existing_database(database)
    with AuditStore(database) as store:
        try:
            bundle = store.load_product_bundle(record_id)
        except KeyError as error:
            raise typer.BadParameter(f"unknown record ID: {record_id}") from error
    TerminalRenderer().render_record(bundle)


def _require_existing_database(database: Path) -> None:
    if not database.is_file():
        raise typer.BadParameter(
            f"audit database does not exist: {database}",
            param_hint="--database",
        )
