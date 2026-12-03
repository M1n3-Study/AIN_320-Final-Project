"""Terminal commands (Architecture.md section 7).

Planned commands: init, sources, index, scan, watch, review, cluster,
undo, train, evaluate, status. Parses arguments, calls the engine,
formats output. Contains no business logic.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from imgsort.config import Config, ConfigError, load_config, resolve_config_path
from imgsort.index.indexer import IndexPlan, update_index
from imgsort.index.store import IndexStore, default_index_path
from imgsort.library import init_project
from imgsort.model.backbone import BackboneError
from imgsort.model.embedder import Embedder, TorchEmbedder

app = typer.Typer(
    name="imgsort",
    help="Smart Image Organizer: sort new images into library categories by similarity.",
    no_args_is_help=True,
    add_completion=False,
)

console = Console()
err_console = Console(stderr=True)


@dataclass
class AppState:
    """Global options shared by all commands (stored in ``ctx.obj``)."""

    config_path: Path
    verbose: bool = False
    quiet: bool = False

    def load(self) -> Config:
        """Load the config, or print the error and exit with code 2."""
        try:
            return load_config(self.config_path)
        except ConfigError as exc:
            err_console.print(f"[red]Config error:[/red] {exc}")
            raise typer.Exit(code=2) from exc


def make_embedder(config: Config) -> Embedder:
    """Build the embedder for this config (tests replace this with a fake)."""
    return TorchEmbedder.from_config(config.model)


def _load_embedder(config: Config, quiet: bool) -> Embedder:
    """Load the model with a spinner, or print the error and exit with code 2."""
    try:
        with console.status("Loading model...", spinner="dots") if not quiet else nullcontext():
            return make_embedder(config)
    except BackboneError as exc:
        err_console.print(f"[red]Model error:[/red] {exc}")
        raise typer.Exit(code=2) from exc


def _require_library(config: Config) -> None:
    if not config.library.is_dir():
        err_console.print(
            f"[red]Library folder not found:[/red] {config.library}. Run [bold]imgsort init[/bold] first."
        )
        raise typer.Exit(code=2)


def _package_version() -> str:
    try:
        return version("imgsort")
    except PackageNotFoundError:
        return "unknown"


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"imgsort {_package_version()}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Config file (default: $IMGSORT_CONFIG or config/config.yaml).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show more detail."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Show only errors and summaries."),
    _version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Smart Image Organizer."""
    if verbose and quiet:
        err_console.print("[red]--verbose and --quiet cannot be used together.[/red]")
        raise typer.Exit(code=2)
    ctx.obj = AppState(config_path=resolve_config_path(config), verbose=verbose, quiet=quiet)


@app.command()
def init(
    ctx: typer.Context,
    library: Optional[str] = typer.Option(
        None, "--library", "-l", help="Library folder (one sub-folder per category)."
    ),
    source: list[str] = typer.Option(
        [], "--source", "-s", help="Source folder to sort images from (repeatable)."
    ),
) -> None:
    """Create the settings file and prepare the library folder."""
    state: AppState = ctx.obj
    if not state.config_path.exists() and library is None:
        library = typer.prompt("Library folder", default="data/library")
    try:
        result = init_project(state.config_path, library=library, sources=source)
    except ConfigError as exc:
        err_console.print(f"[red]Init failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    cfg = result.config
    if result.config_created:
        console.print(f"[green]✓[/green] Created config {result.config_path}")
    else:
        console.print(f"[green]✓[/green] Config {result.config_path} is valid (not changed)")
    lib_note = "created" if result.library_created else "exists"
    console.print(f"[green]✓[/green] Library {cfg.library} ({lib_note})")
    if result.unsorted_created:
        console.print(f"[green]✓[/green] Created {cfg.unsorted_folder}/ in the library")

    if result.categories:
        if not state.quiet:
            console.print(f"Found {len(result.categories)} categories:")
            for cat in result.categories:
                console.print(f"  {cat.name}: {cat.image_count} images")
    else:
        console.print(
            "[yellow]No categories yet.[/yellow] Create one sub-folder per category in the "
            "library and put a few example images in each."
        )

    if not cfg.sources:
        console.print("[yellow]No sources configured.[/yellow] Add them to the config file.")
    elif not state.quiet:
        for src in cfg.sources:
            console.print(f"  source: {src.path} ({src.action})")


@app.command()
def index(
    ctx: typer.Context,
    rebuild: bool = typer.Option(False, "--rebuild", help="Re-embed every image, even unchanged ones."),
    batch_size: int = typer.Option(32, "--batch-size", min=1, help="Images per model batch."),
) -> None:
    """Compute and cache embeddings of all library images (only new or changed ones)."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    embedder = _load_embedder(cfg, state.quiet)
    if state.verbose:
        device = getattr(embedder, "device", "n/a")
        console.print(f"Model {embedder.model_version} on {device}")

    progress = Progress(
        TextColumn("Embedding"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=state.quiet,
        transient=True,
    )
    task = progress.add_task("embed", total=0)

    def on_plan(plan: IndexPlan) -> None:
        progress.update(task, total=len(plan.to_embed))

    with IndexStore(default_index_path(cfg.library)) as store, progress:
        report = update_index(
            cfg,
            embedder,
            store,
            rebuild=rebuild,
            batch_size=batch_size,
            progress=lambda n: progress.advance(task, n),
            on_plan=on_plan,
        )

    for path, err in report.failed.items():
        err_console.print(f"[yellow]Skipped unreadable file:[/yellow] {path} ({err})")
    for version, n in report.dropped_versions.items():
        console.print(f"Removed {n} entries of old model version {version}")

    if not state.quiet and report.category_counts:
        table = Table(title="Index", show_edge=False)
        table.add_column("Category")
        table.add_column("Images", justify="right")
        table.add_column("", style="yellow")
        for cat, n in report.category_counts.items():
            note = f"below min_category_size ({cfg.decision.min_category_size})" if n < cfg.decision.min_category_size else ""
            table.add_row(cat, str(n), note)
        console.print(table)

    console.print(
        f"[green]✓[/green] Index up to date: {report.total} images "
        f"({report.added} added, {report.updated} updated, {report.removed} removed, "
        f"{report.unchanged} unchanged, {len(report.failed)} failed) · model {report.model_version}"
    )
    if report.total == 0:
        console.print(
            "[yellow]The index is empty.[/yellow] Put example images in category folders inside "
            f"{cfg.library}."
        )
