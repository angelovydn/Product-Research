from typer.testing import CliRunner

from product_research.adversarial import run_adversarial_demo
from product_research.cli import app
from product_research.fetcher import SafeFetcher
from product_research.persistence import AuditStore

runner = CliRunner()


def test_help_is_available() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Discover and validate comparable product listings" in result.stdout


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "0.1.0"


def test_run_help_exposes_structured_query_options() -> None:
    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    for option in ("--brand", "--family", "--model", "--generation", "--ram", "--storage"):
        assert option in result.stdout


def test_results_and_inspect_help_are_available() -> None:
    results = runner.invoke(app, ["results", "--help"])
    inspect = runner.invoke(app, ["inspect", "--help"])

    assert results.exit_code == inspect.exit_code == 0
    assert "--latest" in results.stdout and "--run" in results.stdout
    assert "--record" in inspect.stdout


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
