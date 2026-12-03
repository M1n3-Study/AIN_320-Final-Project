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


def test_index_command(tmp_path, monkeypatch) -> None:
    from imgsort import cli
    from tests.fakes import FakeEmbedder, make_image

    monkeypatch.setattr(cli, "make_embedder", lambda cfg: FakeEmbedder())
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("library: lib\n", encoding="utf-8")
    for i in range(3):
        make_image(tmp_path / "lib" / "Cats" / f"{i}.png", (200, 10 * i, 10))
    make_image(tmp_path / "lib" / "Dogs" / "d.png", (10, 10, 200))

    result = runner.invoke(app, ["--config", str(cfg), "index"])
    assert result.exit_code == 0, result.output
    assert "4 images" in result.output and "4 added" in result.output
    assert "below min_category_size" in result.output  # Dogs has 1 image

    again = runner.invoke(app, ["--config", str(cfg), "index"])
    assert "4 unchanged" in again.output


def test_index_without_library_fails(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("library: lib\n", encoding="utf-8")
    result = runner.invoke(app, ["--config", str(cfg), "index"])
    assert result.exit_code == 2
    assert "imgsort init" in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.startswith("imgsort ")
