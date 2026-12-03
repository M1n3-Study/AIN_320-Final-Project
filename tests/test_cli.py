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


def test_scan_dry_run_command(tmp_path, monkeypatch) -> None:
    from imgsort import cli
    from tests.fakes import FakeEmbedder, make_image

    monkeypatch.setattr(cli, "make_embedder", lambda cfg: FakeEmbedder())
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "library: lib\nsources:\n  - path: Downloads\n"
        "decision: {high_threshold: 0.95, low_threshold: 0.8}\n",
        encoding="utf-8",
    )
    for i in range(3):
        make_image(tmp_path / "lib" / "Reds" / f"{i}.png", (230 - 10 * i, 20, 20))
    new = make_image(tmp_path / "Downloads" / "new.png", (225, 25, 20))

    assert runner.invoke(app, ["--config", str(cfg), "index"]).exit_code == 0
    result = runner.invoke(app, ["--config", str(cfg), "scan", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "DRY RUN" in result.output
    assert "new.png" in result.output and "would move to Reds/" in result.output
    assert new.exists()


def _scan_setup(tmp_path, monkeypatch):
    from imgsort import cli
    from tests.fakes import FakeEmbedder, make_image

    monkeypatch.setattr(cli, "make_embedder", lambda cfg: FakeEmbedder())
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "library: lib\nsources:\n  - path: Downloads\n"
        "decision: {high_threshold: 0.95, low_threshold: 0.8}\n",
        encoding="utf-8",
    )
    for i in range(3):
        make_image(tmp_path / "lib" / "Reds" / f"{i}.png", (230 - 10 * i, 20, 20))
    red = make_image(tmp_path / "Downloads" / "new.png", (225, 25, 20))
    grey = make_image(tmp_path / "Downloads" / "grey.png", (128, 128, 128))
    assert runner.invoke(app, ["--config", str(cfg), "index"]).exit_code == 0
    return cfg, red, grey


def test_first_scan_defaults_to_dry_run_then_applies(tmp_path, monkeypatch) -> None:
    cfg, red, grey = _scan_setup(tmp_path, monkeypatch)

    first = runner.invoke(app, ["--config", str(cfg), "scan"])
    assert first.exit_code == 0, first.output
    assert "First scan" in first.output and "DRY RUN" in first.output
    assert red.exists() and grey.exists()

    second = runner.invoke(app, ["--config", str(cfg), "scan"])
    assert second.exit_code == 0, second.output
    assert "moved to Reds/new.png" in second.output
    assert not red.exists() and not grey.exists()
    assert (tmp_path / "lib" / "Reds" / "new.png").exists()
    assert (tmp_path / "lib" / "_Unsorted" / "grey.png").exists()
    assert "imgsort undo 2" in second.output


def test_scan_apply_explicit(tmp_path, monkeypatch) -> None:
    cfg, red, _ = _scan_setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["--config", str(cfg), "scan", "--apply"])
    assert result.exit_code == 0, result.output
    assert not red.exists()


def test_scan_folder_copies_by_default(tmp_path, monkeypatch) -> None:
    from tests.fakes import make_image

    cfg, _, _ = _scan_setup(tmp_path, monkeypatch)
    usb = make_image(tmp_path / "usb" / "pic.png", (228, 22, 20))
    result = runner.invoke(app, ["--config", str(cfg), "scan", str(tmp_path / "usb"), "--apply"])
    assert result.exit_code == 0, result.output
    assert "copied to Reds/pic.png" in result.output
    assert usb.exists()
    again = runner.invoke(app, ["--config", str(cfg), "-v", "scan", str(tmp_path / "usb"), "--apply"])
    assert "already copied" in again.output
    assert not (tmp_path / "lib" / "Reds" / "pic (1).png").exists()


def test_scan_then_undo_restores_everything(tmp_path, monkeypatch) -> None:
    cfg, red, grey = _scan_setup(tmp_path, monkeypatch)
    assert runner.invoke(app, ["--config", str(cfg), "scan", "--apply"]).exit_code == 0
    assert not red.exists()

    preview = runner.invoke(app, ["--config", str(cfg), "undo", "2", "--dry-run"])
    assert "would undo" in preview.output and not red.exists()

    result = runner.invoke(app, ["--config", str(cfg), "undo", "2"])
    assert result.exit_code == 0, result.output
    assert "Undid 2 of 2" in result.output
    assert red.exists() and grey.exists()
    assert not (tmp_path / "lib" / "Reds" / "new.png").exists()

    assert "Nothing to undo" in runner.invoke(app, ["--config", str(cfg), "undo"]).output


def test_sources_commands(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("library: lib\n", encoding="utf-8")
    base = ["--config", str(cfg), "sources"]
    r = runner.invoke(app, base + ["add", "Pics", "--action", "copy", "--recursive"])
    assert r.exit_code == 0, r.output
    assert "Added source" in r.output and "does not exist yet" in r.output
    listing = runner.invoke(app, base + ["list"])
    assert "Pics" in listing.output and "copy" in listing.output
    assert runner.invoke(app, base + ["disable", "Pics"]).exit_code == 0
    assert runner.invoke(app, base + ["remove", "Pics"]).exit_code == 0
    assert "No sources" in runner.invoke(app, base + ["list"]).output
    bad = runner.invoke(app, base + ["add", "lib"])
    assert bad.exit_code == 2 and "library can never be a source" in bad.output


def test_watch_without_watch_folders_fails(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("library: lib\nsources:\n  - {path: Scans, mode: scan}\n", encoding="utf-8")
    (tmp_path / "lib").mkdir()
    (tmp_path / "Scans").mkdir()
    result = runner.invoke(app, ["--config", str(cfg), "watch"])
    assert result.exit_code == 2
    assert "No folders to watch" in result.output


def test_move_flag_requires_folder(tmp_path, monkeypatch) -> None:
    cfg, _, _ = _scan_setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["--config", str(cfg), "scan", "--move"])
    assert result.exit_code == 2


def test_scan_without_index_fails(tmp_path, monkeypatch) -> None:
    from imgsort import cli
    from tests.fakes import FakeEmbedder

    monkeypatch.setattr(cli, "make_embedder", lambda cfg: FakeEmbedder())
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("library: lib\nsources:\n  - path: Downloads\n", encoding="utf-8")
    (tmp_path / "lib").mkdir()
    result = runner.invoke(app, ["--config", str(cfg), "scan"])
    assert result.exit_code == 2
    assert "imgsort index" in result.output


def test_status_command(tmp_path, monkeypatch) -> None:
    from tests.fakes import make_image

    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "library: lib\nsources:\n  - path: Downloads\nmodel: {device: cpu}\n", encoding="utf-8"
    )
    make_image(tmp_path / "lib" / "Cats" / "a.png")
    result = runner.invoke(app, ["--config", str(cfg), "status"])
    assert result.exit_code == 0, result.output
    assert "Cats" in result.output
    assert "not built yet" in result.output
    assert "Level 0" in result.output
    assert "missing" in result.output  # Downloads does not exist


def test_short_name() -> None:
    from imgsort.cli import short_name

    assert short_name("cat.webp") == "cat.webp"
    long = "a-cute-and-beautiful-orange-tabby-cat-with-curious-eyes-photo.webp"
    out = short_name(long, max_len=30)
    assert len(out) == 30 and out.endswith("….webp") and out.startswith("a-cute")
    assert len(short_name("x" * 100, max_len=20)) == 20


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.startswith("imgsort ")
