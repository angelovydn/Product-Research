import re

from typer.testing import CliRunner

from product_research import cli
from product_research.adversarial import run_adversarial_demo
from product_research.cli import app
from product_research.fetcher import SafeFetcher
from product_research.persistence import AuditStore, RunStatus
from product_research.presentation import build_run_report

runner = CliRunner()
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def plain_terminal_text(text: str) -> str:
    """Remove presentational styling before asserting CLI help semantics."""

    return _ANSI_ESCAPE.sub("", text)


def test_plain_terminal_text_keeps_ansi_styled_option_names_assertable() -> None:
    assert plain_terminal_text("\x1b[1;36m--\x1b[0mbrand") == "--brand"


def test_help_is_available() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    help_text = plain_terminal_text(result.stdout)
    assert "Discover and validate comparable product listings" in help_text
    assert "demo" in help_text


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "0.1.0"


def test_run_help_exposes_structured_query_options() -> None:
    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    help_text = plain_terminal_text(result.stdout)
    for option in ("--brand", "--family", "--model", "--generation", "--ram", "--storage"):
        assert option in help_text
    assert "--step" in help_text
    assert "Reveal the terminal report" in help_text
    assert "presentations" in help_text


def test_results_and_inspect_help_are_available() -> None:
    results = runner.invoke(app, ["results", "--help"])
    inspect = runner.invoke(app, ["inspect", "--help"])

    assert results.exit_code == inspect.exit_code == 0
    results_text = plain_terminal_text(results.stdout)
    inspect_text = plain_terminal_text(inspect.stdout)
    assert "--latest" in results_text and "--run" in results_text
    assert "--record" in inspect_text


def test_adversarial_demo_runs_the_real_pipeline_without_following_links(tmp_path) -> None:
    database = tmp_path / "cli-adversarial.sqlite3"

    result = runner.invoke(
        app,
        ["demo-adversarial", "--database", str(database)],
    )

    assert result.exit_code == 0
    for content in (
        "Controlled adversarial page",
        "HTML comment",
        "Hidden DOM claims",
        "Metadata instruction",
        "Contradictory JSON-LD",
        "Visible instruction-like text",
        "Terminal control characters",
        "REVIEW",
        "Malicious outbound requests followed: 0",
    ):
        assert content in result.stdout
    assert database.is_file()


def test_adversarial_step_in_noninteractive_cli_falls_back_without_waiting(tmp_path) -> None:
    database = tmp_path / "cli-adversarial-step.sqlite3"

    result = runner.invoke(
        app,
        ["demo-adversarial", "--step", "--database", str(database)],
    )

    assert result.exit_code == 0
    assert "Step-through mode requires an interactive terminal" in result.output
    assert "Press Enter" not in result.output
    assert "Controlled adversarial page" in result.stdout
    assert "Malicious outbound requests followed: 0" in result.stdout
    assert database.is_file()


def test_combined_demo_runs_both_reports_without_waiting_in_noninteractive_cli(
    tmp_path,
    monkeypatch,
) -> None:
    seed_database = tmp_path / "seed.sqlite3"
    seed = run_adversarial_demo(seed_database)
    with AuditStore(seed_database) as store:
        seed_report = build_run_report(
            store,
            seed.run_result.run_id,
            seed_database,
            live_result=seed.run_result,
        )

    def fake_live_run(query, database, matching_policy):
        del query, database, matching_policy
        return seed_report, RunStatus.COMPLETED

    monkeypatch.setattr(cli, "_complete_live_run", fake_live_run)
    live_database = tmp_path / "live.sqlite3"
    adversarial_database = tmp_path / "combined-adversarial.sqlite3"
    result = runner.invoke(
        app,
        [
            "demo",
            "--database",
            str(live_database),
            "--adversarial-database",
            str(adversarial_database),
        ],
    )

    assert result.exit_code == 0
    assert "Combined demo requires an interactive terminal" in result.output
    assert "Candidate decisions" in result.output
    assert "Controlled adversarial page" in result.output
    assert "Press Enter" not in result.output
    assert adversarial_database.is_file()


def test_results_latest_and_record_inspection_use_sqlite_without_network(
    tmp_path,
    monkeypatch,
) -> None:
    database = tmp_path / "offline.sqlite3"
    demo = run_adversarial_demo(database)

    def fail_if_called(*args, **kwargs):
        del args, kwargs
        raise AssertionError("offline commands must not call SafeFetcher")

    monkeypatch.setattr(SafeFetcher, "fetch", fail_if_called)
    latest = runner.invoke(
        app,
        ["results", "--latest", "--database", str(database)],
    )
    specific = runner.invoke(
        app,
        ["results", "--run", demo.run_result.run_id, "--database", str(database)],
    )
    with AuditStore(database) as store:
        record_id = store.list_product_record_ids(demo.run_result.run_id)[0]
    inspection = runner.invoke(
        app,
        ["inspect", "--record", str(record_id), "--database", str(database)],
    )

    assert latest.exit_code == specific.exit_code == inspection.exit_code == 0
    assert "SQLite" in latest.stdout and "network" in latest.stdout
    assert demo.run_result.run_id in latest.stdout
    assert "Validated laptop comparison" in specific.stdout
    assert "Field decisions" in inspection.stdout
    assert "Candidate evidence" in inspection.stdout
