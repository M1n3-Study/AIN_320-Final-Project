"""Terminal commands (Architecture.md section 7).

Planned commands: init, sources, index, scan, watch, review, cluster,
undo, train, evaluate, status. Parses arguments, calls the engine,
formats output. Contains no business logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from imgsort.config import Config, ConfigError, load_config, resolve_config_path
from imgsort.library import init_project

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
