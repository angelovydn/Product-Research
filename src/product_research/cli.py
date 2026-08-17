from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

from product_research.adversarial import run_adversarial_demo
from product_research.agent import ProductResearchAgent
from product_research.fetcher import SafeFetcher
from product_research.matching import MatchingPolicy
from product_research.models import ProductQuery
from product_research.persistence import AuditStore, RunStatus
from product_research.presentation import (
    RunReport,
    StepThroughRenderer,
    TerminalRenderer,
    build_run_report,
)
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
    step: Annotated[
        bool,
        typer.Option(
            "--step",
            help="Reveal the terminal report section-by-section for presentations.",
        ),
    ] = False,
) -> None:
    """Run the bounded live Laptops Direct research workflow."""

    query = _build_query(brand, family, model, generation, ram, storage)
    matching_policy = MatchingPolicy()
    renderer = TerminalRenderer()
    if not step:
        renderer.render_header(
            query,
            source="Laptops Direct",
            detail_budget=matching_policy.maximum_visits,
        )
    report, status = _complete_live_run(query, database, matching_policy)
    if step and _step_is_interactive(renderer):
        _render_step_run(
            renderer,
            report,
            source="Laptops Direct",
            detail_budget=matching_policy.maximum_visits,
        )
    else:
        if step:
            typer.echo(
                "Step-through mode requires an interactive terminal; rendering the complete report.",
                err=True,
            )
            renderer.render_header(
                query,
                source="Laptops Direct",
                detail_budget=matching_policy.maximum_visits,
            )
        renderer.render_run(report)
    if status is RunStatus.FAILED:
        raise typer.Exit(1)


@app.command("demo-adversarial")
def demo_adversarial(
    database: Annotated[
        Path,
        typer.Option(dir_okay=False, help="SQLite audit database path."),
    ] = _ADVERSARIAL_DATABASE,
    step: Annotated[
        bool,
        typer.Option(
            "--step",
            help="Reveal the terminal report section-by-section for presentations.",
        ),
    ] = False,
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
    renderer = TerminalRenderer()
    if step and _step_is_interactive(renderer):
        _render_step_adversarial(
            renderer,
            report,
            malicious_outbound_request_count=demo.malicious_outbound_request_count,
        )
    else:
        if step:
            typer.echo(
                "Step-through mode requires an interactive terminal; rendering the complete report.",
                err=True,
            )
        renderer.render_adversarial(
            report,
            malicious_outbound_request_count=demo.malicious_outbound_request_count,
        )


@app.command("demo")
def demo_walkthrough(
    brand: str = typer.Option("Lenovo", help="Target laptop brand."),
    family: str = typer.Option("ThinkPad", help="Target product family."),
    model: str = typer.Option("T14", help="Target model identifier."),
    generation: int = typer.Option(2, min=1, help="Target model generation."),
    ram: int = typer.Option(16, min=1, help="Target RAM capacity in GB."),
    storage: int = typer.Option(512, min=1, help="Target storage capacity in GB."),
    database: Annotated[
        Path,
        typer.Option(dir_okay=False, help="SQLite audit database for the live workflow."),
    ] = _LIVE_DATABASE,
    adversarial_database: Annotated[
        Path,
        typer.Option(
            "--adversarial-database",
            dir_okay=False,
            help="SQLite audit database for the controlled adversarial workflow.",
        ),
    ] = _ADVERSARIAL_DATABASE,
) -> None:
    """Run the live and controlled adversarial walkthroughs in one presentation sequence."""

    query = _build_query(brand, family, model, generation, ram, storage)
    matching_policy = MatchingPolicy()
    renderer = TerminalRenderer()
    interactive = _step_is_interactive(renderer)
    report, status = _complete_live_run(query, database, matching_policy)

    if interactive:
        try:
            step_renderer = StepThroughRenderer(
                renderer,
                wait_for_enter=input,
                clear_screen=True,
            )
            step_renderer.render_run(
                report,
                source="Laptops Direct",
                detail_budget=matching_policy.maximum_visits,
            )
            step_renderer.pause_before_adversarial_walkthrough()
        except KeyboardInterrupt as error:
            raise typer.Exit(130) from error
    else:
        typer.echo(
            "Combined demo requires an interactive terminal for step-through; "
            "rendering complete reports.",
            err=True,
        )
        renderer.render_header(
            query,
            source="Laptops Direct",
            detail_budget=matching_policy.maximum_visits,
        )
        renderer.render_run(report)

    adversarial = run_adversarial_demo(adversarial_database)
    with AuditStore(adversarial_database) as store:
        adversarial_report = build_run_report(
            store,
            adversarial.run_result.run_id,
            adversarial_database,
            live_result=adversarial.run_result,
        )
    if interactive:
        _render_step_adversarial(
            renderer,
            adversarial_report,
            malicious_outbound_request_count=adversarial.malicious_outbound_request_count,
        )
    else:
        renderer.render_adversarial(
            adversarial_report,
            malicious_outbound_request_count=adversarial.malicious_outbound_request_count,
        )
    if status is RunStatus.FAILED:
        raise typer.Exit(1)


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


def _build_query(
    brand: str,
    family: str,
    model: str,
    generation: int,
    ram: int,
    storage: int,
) -> ProductQuery:
    return ProductQuery(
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


def _complete_live_run(
    query: ProductQuery,
    database: Path,
    matching_policy: MatchingPolicy,
) -> tuple[RunReport, RunStatus]:
    """Complete the existing live pipeline before handing its report to presentation."""

    source = LaptopsDirectSource()
    policy = URLPolicy(source.host_rules)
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
    return report, result.status


def _require_existing_database(database: Path) -> None:
    if not database.is_file():
        raise typer.BadParameter(
            f"audit database does not exist: {database}",
            param_hint="--database",
        )


def _step_is_interactive(renderer: TerminalRenderer) -> bool:
    """Require both presentation output and input to be interactive before waiting."""

    return renderer.console.is_terminal and sys.stdin.isatty()


def _render_step_run(
    renderer: TerminalRenderer,
    report: RunReport,
    *,
    source: str,
    detail_budget: int,
) -> None:
    """Wait only after the real controller has completed and the report exists."""

    try:
        StepThroughRenderer(
            renderer,
            wait_for_enter=input,
            clear_screen=True,
        ).render_run(
            report,
            source=source,
            detail_budget=detail_budget,
        )
    except KeyboardInterrupt as error:
        raise typer.Exit(130) from error


def _render_step_adversarial(
    renderer: TerminalRenderer,
    report: RunReport,
    *,
    malicious_outbound_request_count: int,
) -> None:
    """Wait only after the adversarial fixture run has completed and been stored."""

    try:
        StepThroughRenderer(
            renderer,
            wait_for_enter=input,
            clear_screen=True,
        ).render_adversarial(
            report,
            malicious_outbound_request_count=malicious_outbound_request_count,
        )
    except KeyboardInterrupt as error:
        raise typer.Exit(130) from error
