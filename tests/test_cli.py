"""Tests for the CLI skeleton (imgsort.cli)."""

from typer.testing import CliRunner

from imgsort.cli import app

runner = CliRunner()


def test_help_lists_global_options() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for option in ("--config", "--verbose", "--quiet", "--version"):
        assert option in result.output


def test_init_creates_config(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    result = runner.invoke(app, ["--config", str(cfg), "init", "--library", "lib"])
    assert result.exit_code == 0, result.output
    assert "Created config" in result.output
    assert (tmp_path / "lib" / "_Unsorted").is_dir()


def test_init_prompts_for_library(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    result = runner.invoke(app, ["--config", str(cfg), "init"], input="mylib\n")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "mylib").is_dir()


def test_init_refuses_to_overwrite(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("library: lib\n", encoding="utf-8")
    result = runner.invoke(app, ["--config", str(cfg), "init", "--library", "other"])
    assert result.exit_code == 2
    assert cfg.read_text(encoding="utf-8") == "library: lib\n"


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.startswith("imgsort ")
