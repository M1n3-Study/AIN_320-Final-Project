"""Tests for the CLI skeleton (imgsort.cli)."""

from typer.testing import CliRunner

from imgsort.cli import app

runner = CliRunner()


def test_help_lists_global_options() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for option in ("--config", "--verbose", "--quiet", "--version"):
        assert option in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.startswith("imgsort ")
