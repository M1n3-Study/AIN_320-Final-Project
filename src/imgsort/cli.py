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
