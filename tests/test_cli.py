from typer.testing import CliRunner

from product_research.cli import app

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


def test_adversarial_demo_runs_the_real_pipeline_without_following_links(tmp_path) -> None:
    database = tmp_path / "cli-adversarial.sqlite3"

    result = runner.invoke(
        app,
        ["demo-adversarial", "--database", str(database)],
    )

    assert result.exit_code == 0
    assert "[DISCOVER] 1 candidates" in result.stdout
    assert "[FETCH] 1 detail attempts / 2 total HTTP requests" in result.stdout
    assert "Product 1: REVIEW confidence=0.65" in result.stdout
    for finding_code in (
        "html_comment_excluded",
        "hidden_dom_excluded",
        "metadata_quarantined",
        "control_characters_normalized",
        "instruction_pattern",
        "jsonld_visible_conflict",
    ):
        assert finding_code in result.stdout
    assert "Malicious outbound URLs followed: 0" in result.stdout
    assert database.is_file()
