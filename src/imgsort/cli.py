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
import numpy as np

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from imgsort.config import Config, ConfigError, load_config, resolve_config_path
from imgsort.decision.engine import Decision, Reason
from imgsort.index.indexer import IndexPlan, update_index
from imgsort.ingestion.dedup import build_duplicate_index
from imgsort.index.store import IndexStore, default_index_path
from imgsort.library import init_project
from imgsort.model.backbone import BackboneError
from imgsort.model.embedder import Embedder, TorchEmbedder
from imgsort.actions.activity_log import ActivityLog, default_log_path, new_batch_id
from imgsort.actions.mover import FileOpResult
from imgsort.actions.undo import UndoStatus, plan_undo, undo_last
from imgsort.pipeline import ScanError, ScanItem, apply_scan, run_scan, scan_targets
from imgsort.sources.registry import add_source, list_sources, remove_source, set_enabled
from imgsort.ingestion.job_queue import SettlingQueue
from imgsort.pipeline import ScanTarget
from imgsort.sources.scanner import scan_folder
from imgsort.sources.watcher import SourceWatcher, run_watch, watch_targets
from imgsort.status import collect_status
from imgsort.model.classifier import HeadError
from imgsort.training.registry import ModelRegistry
from imgsort.model.backbone import model_version_for
from imgsort.training.dataset import build_dataset, without
from imgsort.training.evaluate import EvalResult, evaluate as evaluate_decisions, evaluate_unknown, external_test_set
from imgsort.training.trainer import TrainError, train_level1, train_level2
from imgsort.training.compare import compare_backbones, score_set
from imgsort.report import ReportError, eval_dict, plot_backbones, plot_confusion, plot_score_distributions, plot_training_curve, write_json
from imgsort.model.backbone import load_backbone
import torch
from imgsort.actions.categories import merge_categories, rename_category
from imgsort.actions.mover import MoveError
from imgsort.decision.clustering import propose_groups
from imgsort.library import create_category, find_category
from imgsort.review.session import assign, load_review_items, unsorted_images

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
    """Build the embedder for this config and the active model (tests replace this with a fake).

    If the active model is Level 2 (or a head trained on it), its fine-tuned
    backbone weights are loaded.
    """
    weights, version = ModelRegistry(config.models_dir).active_backbone(
        config.model.backbone, config.model.image_size
    )
    return TorchEmbedder.from_config(config.model, weights_file=weights, version=version)


def _load_embedder(config: Config, quiet: bool) -> Embedder:
    """Load the model with a spinner, or print the error and exit with code 2."""
    try:
        with console.status("Loading model...", spinner="dots") if not quiet else nullcontext():
            return make_embedder(config)
    except BackboneError as exc:
        err_console.print(f"[red]Model error:[/red] {exc}")
        raise typer.Exit(code=2) from exc


def current_model_version(config: Config) -> str:
    """Model version the app embeds with (active fine-tuned backbone or the configured
    pretrained one), without loading the model (tests replace this)."""
    return ModelRegistry(config.models_dir).active_backbone(config.model.backbone, config.model.image_size)[1]


def _active_model(config: Config, embedder: Embedder, quiet: bool):
    """(head, fusion_weight) of the active trained model for this backbone, or (None, None)."""
    registry = ModelRegistry(config.models_dir)
    try:
        found = registry.active_head(embedder.model_version)
    except HeadError as exc:
        err_console.print(f"[yellow]Ignoring trained model:[/yellow] {exc}")
        return None, None
    if found is None:
        if registry.active is not None and not quiet:
            console.print(
                f"[yellow]Trained model {registry.active.id} is for another backbone; "
                "using similarity only. Run imgsort train.[/yellow]"
            )
        return None, None
    head, rec = found
    if not quiet:
        console.print(f"[dim]Using trained model {rec.id} (Level {rec.level}, w = {rec.fusion_weight:.1f})[/dim]")
    return head, rec.fusion_weight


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
    _run_index(state, cfg, embedder, rebuild=rebuild, batch_size=batch_size, show_table=True)


def _run_index(
    state: AppState, cfg: Config, embedder: Embedder, rebuild: bool, batch_size: int, show_table: bool
) -> int:
    """Update the library index, print the result and return the number of indexed images."""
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

    if show_table and not state.quiet and report.category_counts:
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
    return report.total


_DECISION_STYLE = {
    Decision.AUTO_SORT: "green",
    Decision.UNCERTAIN: "yellow",
    Decision.UNKNOWN: "red",
}

_REASON_TEXT = {
    Reason.LOW_SIMILARITY: "no confident match",
    Reason.BETWEEN_THRESHOLDS: "uncertain",
    Reason.SMALL_MARGIN: "uncertain: top categories too close",
    Reason.CATEGORY_TOO_SMALL: "uncertain: category has too few images",
    Reason.EMPTY_INDEX: "no categories",
    Reason.CLASSIFIER_UNSURE: "uncertain: classifier not sure",
}


def short_name(name: str, max_len: int = 48) -> str:
    """Shorten a long file name in the middle, keeping its start and extension."""
    if len(name) <= max_len:
        return name
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    tail = f"…{dot}{ext}"
    return stem[: max(1, max_len - len(tail))] + tail


def _print_item(
    item: ScanItem, cfg: Config, verbose: bool, op: FileOpResult | None = None, error: str | None = None
) -> None:
    r = item.result
    style = _DECISION_STYLE[r.decision]
    name = item.path.name if verbose else short_name(item.path.name)
    console.print(f"[bold]\\[image][/bold] {name}   [dim]({item.source})[/dim]")
    scores = " │ ".join(f"{c.category} {c.score:.3f}" for c in r.top)
    console.print(f"        {scores}")
    if error is not None:
        console.print(f"        [red]→ not moved: {error}[/red]")
        return
    if op is not None:
        verb = "copied" if item.action == "copy" else "moved"
        rel = op.destination.relative_to(cfg.library)
        dest = rel.as_posix() if verbose else f"{rel.parent.as_posix()}/{short_name(rel.name)}"
        rename = "  [dim](renamed: name was taken)[/dim]" if op.renamed else ""
        prefix = "" if r.decision == Decision.AUTO_SORT else f"{_REASON_TEXT[r.reason]} → "
        line = f"→ {prefix}{verb} to {dest}{rename}"
    else:
        dest = f"{item.destination.relative_to(cfg.library).as_posix()}/"
        verb = "copy" if item.action == "copy" else "move"
        if r.decision == Decision.AUTO_SORT:
            line = f"→ would {verb} to {dest}"
        else:
            line = f"→ {_REASON_TEXT[r.reason]} → {dest}"
    if verbose and r.margin is not None:
        line += f"  [dim](best {r.best:.3f}, margin {r.margin:.3f})[/dim]"
    console.print(f"        [{style}]{line}[/{style}]")


FIRST_SCAN_META = "first_scan_done"


@app.command()
def scan(
    ctx: typer.Context,
    folder: Optional[Path] = typer.Argument(
        None, help="Scan only this folder (e.g. a USB drive) instead of the configured sources."
    ),
    dry_run: Optional[bool] = typer.Option(
        None,
        "--dry-run/--apply",
        help="Preview only, or move/copy files. Default: dry run for the first scan, then apply.",
        show_default=False,
    ),
    move: bool = typer.Option(
        False, "--move", help="With FOLDER: move files instead of copying them (default: copy)."
    ),
    batch_size: int = typer.Option(32, "--batch-size", min=1, help="Images per model batch."),
) -> None:
    """Sort images from the sources into library categories (or _Unsorted/)."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    targets = _scan_targets_or_exit(cfg, folder, move)
    embedder = _load_embedder(cfg, state.quiet)
    _run_scan(state, cfg, embedder, targets, dry_run=dry_run, batch_size=batch_size)


def _scan_targets_or_exit(cfg: Config, folder: Optional[Path], move: bool):
    """Folders to scan (configured sources, or FOLDER), or print the problem and exit with code 2."""
    if move and folder is None:
        err_console.print("[red]--move only applies to a FOLDER argument;[/red] sources use their own action.")
        raise typer.Exit(code=2)
    try:
        targets = scan_targets(cfg, folder, action="move" if move else "copy")
    except ScanError as exc:
        err_console.print(f"[red]Scan failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    if not targets:
        err_console.print("[red]No enabled sources.[/red] Add one to the config or pass a FOLDER.")
        raise typer.Exit(code=2)
    return targets


def _run_scan(
    state: AppState, cfg: Config, embedder: Embedder, targets, dry_run: Optional[bool], batch_size: int
) -> None:
    """Score the images in the targets, then preview (dry run) or move/copy them, and print a summary."""
    head, fusion_weight = _active_model(cfg, embedder, state.quiet)
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(
        default_log_path(cfg.library)
    ) as log:
        if dry_run is None:
            first = cfg.safety.first_scan_dry_run and log.get_meta(FIRST_SCAN_META) is None
            dry_run = first
            if first and not state.quiet:
                console.print(
                    "[cyan]First scan: running as a dry run for safety.[/cyan] "
                    "Run again (or use --apply) to move files.\n"
                )

        index_data = store.load(embedder.model_version)
        other_versions = [v for v in store.model_versions() if v != embedder.model_version]
        if len(index_data) == 0 and other_versions:
            err_console.print(
                f"[red]Scan failed:[/red] the index was built with {other_versions[0]}, but the model is "
                f"{embedder.model_version}. Run [bold]imgsort index[/bold] to rebuild it."
            )
            raise typer.Exit(code=2)

        progress = Progress(
            TextColumn("Scanning"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
            disable=state.quiet,
            transient=True,
        )
        task = progress.add_task("scan", total=0)
        try:
            with progress:
                report = run_scan(
                    cfg,
                    embedder,
                    index_data,
                    targets,
                    batch_size=batch_size,
                    progress=lambda n: progress.advance(task, n),
                    on_total=lambda total: progress.update(task, total=total),
                    log=log,
                    duplicates=build_duplicate_index(cfg, store),
                    head=head,
                    fusion_weight=fusion_weight,
                )
        except ScanError as exc:
            err_console.print(f"[red]Scan failed:[/red] {exc}")
            raise typer.Exit(code=2) from exc

        applied = None
        if dry_run:
            if not state.quiet:
                console.print("[bold cyan]DRY RUN[/bold cyan]: no files are moved.\n")
                for item in report.items:
                    _print_item(item, cfg, state.verbose)
        else:
            def on_item(item: ScanItem, op: FileOpResult | None, error: str | None) -> None:
                if not state.quiet or error is not None:
                    _print_item(item, cfg, state.verbose, op, error)

            applied = apply_scan(
                cfg, report, store, log, embedder.model_version, new_batch_id(), on_item=on_item
            )
        log.set_meta(FIRST_SCAN_META, "1")

    if not state.quiet:
        for path, match in report.duplicates.items():
            where = match.existing.relative_to(cfg.library) if match.existing.is_relative_to(cfg.library) else match.existing
            console.print(
                f"[dim]Duplicate ({match.kind}) left in place: {short_name(path.name)} = {where}[/dim]"
            )
    for path in report.missing_folders:
        err_console.print(f"[yellow]Source folder not found:[/yellow] {path}")
    for path, err in report.errors.items():
        err_console.print(f"[yellow]Error:[/yellow] {path.name}: {err}")
    if state.verbose:
        for path, why in report.skipped.items():
            console.print(f"[dim]Skipped {path.name}: {why}[/dim]")

    def n_done(decision: Decision) -> str:
        if applied is None:
            return str(report.count(decision))
        return str(sum(1 for a in applied.applied if a.item.result.decision == decision))

    title = "Summary (dry run)" if dry_run else "Summary"
    table = Table(title=title, show_edge=False)
    table.add_column("Result")
    table.add_column("Images", justify="right")
    table.add_row(f"[green]{'Would auto-sort' if dry_run else 'Auto-sorted'}[/green]", n_done(Decision.AUTO_SORT))
    table.add_row("[yellow]Uncertain → _Unsorted[/yellow]", n_done(Decision.UNCERTAIN))
    table.add_row("[red]Unknown → _Unsorted[/red]", n_done(Decision.UNKNOWN))
    table.add_row("Duplicates (left in place)", str(len(report.duplicates)))
    table.add_row("Skipped", str(len(report.skipped)))
    n_errors = len(report.errors) + (len(applied.errors) if applied else 0)
    table.add_row("Errors", str(n_errors))
    console.print()
    console.print(table)
    if applied is not None and applied.applied:
        console.print(
            f"Batch [bold]{applied.batch_id}[/bold]: {len(applied.applied)} files. "
            f"Undo with [bold]imgsort undo {len(applied.applied)}[/bold]."
        )
    if not report.items and not report.errors:
        console.print("[yellow]No images found in the scanned folders.[/yellow]")
    if applied is not None and applied.errors:
        raise typer.Exit(code=1)


@app.command()
def sort(
    ctx: typer.Context,
    folder: Optional[Path] = typer.Argument(
        None, help="Sort only this folder (e.g. a USB drive) instead of the configured sources."
    ),
    dry_run: Optional[bool] = typer.Option(
        None,
        "--dry-run/--apply",
        help="Preview only, or move/copy files. Default: dry run for the first scan, then apply.",
        show_default=False,
    ),
    move: bool = typer.Option(
        False, "--move", help="With FOLDER: move files instead of copying them (default: copy)."
    ),
    batch_size: int = typer.Option(32, "--batch-size", min=1, help="Images per model batch."),
) -> None:
    """One step: update the index (new library images), then scan the sources. Same as index + scan."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    targets = _scan_targets_or_exit(cfg, folder, move)
    embedder = _load_embedder(cfg, state.quiet)
    if not state.quiet:
        console.print("[bold]Step 1/2:[/bold] updating the library index")
    total = _run_index(state, cfg, embedder, rebuild=False, batch_size=batch_size, show_table=state.verbose)
    if total == 0:
        err_console.print("[red]Nothing to sort into:[/red] the library has no example images yet.")
        raise typer.Exit(code=2)
    if not state.quiet:
        console.print("\n[bold]Step 2/2:[/bold] sorting new images")
    _run_scan(state, cfg, embedder, targets, dry_run=dry_run, batch_size=batch_size)


@app.command()
def status(ctx: typer.Context) -> None:
    """Show categories, image counts, model version, index state and sources."""
    state: AppState = ctx.obj
    cfg = state.load()
    st = collect_status(cfg, state.config_path, current_model_version(cfg))

    console.print(f"[bold]Config[/bold]   {st.config_path}")
    lib_note = "" if st.library_exists else "  [red](missing: run imgsort init)[/red]"
    console.print(f"[bold]Library[/bold]  {st.library}{lib_note}")
    level_text = (
        f"Level {st.training_level} (trained model {st.active_model})"
        if st.active_model else "Level 0 (similarity only, no trained model)"
    )
    console.print(f"[bold]Model[/bold]    {st.model_version} on {st.device} · {level_text}")
    if st.model_note:
        console.print(f"         [yellow]{st.model_note}[/yellow]")
    for why in st.retrain_reasons:
        console.print(f"         [cyan]Retraining suggested:[/cyan] {why}. Run [bold]imgsort train[/bold].")
    d = cfg.decision
    console.print(
        f"[bold]Decision[/bold] {d.scoring}, auto-sort ≥ {d.high_threshold}, "
        f"unknown < {d.low_threshold}, margin ≥ {d.min_margin}, "
        f"min {d.min_category_size} images per category"
    )

    if st.categories:
        table = Table(title="Categories", show_edge=False)
        table.add_column("Category")
        table.add_column("On disk", justify="right")
        table.add_column("Indexed", justify="right")
        table.add_column("Auto-sort")
        for c in st.categories:
            usable = "[green]yes[/green]" if c.usable else f"[yellow]no (< {d.min_category_size})[/yellow]"
            table.add_row(c.name, str(c.on_disk), str(c.indexed), usable)
        console.print()
        console.print(table)
    elif st.library_exists:
        console.print("\n[yellow]No categories yet.[/yellow] Create category folders in the library.")
    if st.unsorted_count:
        console.print(f"{cfg.unsorted_folder}/: {st.unsorted_count} images waiting for review")

    console.print()
    if not st.index_exists:
        console.print("[yellow]Index: not built yet.[/yellow] Run [bold]imgsort index[/bold].")
    elif st.index_up_to_date:
        console.print(f"[green]✓[/green] Index up to date: {st.indexed_total} images")
    else:
        console.print(
            f"[yellow]Index needs updating:[/yellow] {st.pending_new_or_changed} new or changed, "
            f"{st.pending_removed} removed. Run [bold]imgsort index[/bold]."
        )
    for v in st.other_index_versions:
        console.print(f"[yellow]Index also holds entries of old model {v}[/yellow] (removed by the next index run)")

    if st.sources:
        table = Table(title="Sources", show_edge=False)
        table.add_column("Folder")
        table.add_column("Action")
        table.add_column("Mode")
        table.add_column("Waiting", justify="right")
        for s in st.sources:
            folder = str(s.path) + (" [dim](recursive)[/dim]" if s.recursive else "")
            if not s.exists:
                waiting = "[red]missing[/red]"
            elif not s.enabled:
                waiting = "[dim]disabled[/dim]"
            else:
                waiting = str(s.waiting)
            table.add_row(folder, s.action, s.mode, waiting)
        console.print()
        console.print(table)
    else:
        console.print("[yellow]No sources configured.[/yellow]")


_UNDO_TEXT = {
    UndoStatus.RESTORED: "[green]restored[/green]",
    UndoStatus.REMOVED_COPY: "[green]copy removed[/green]",
    UndoStatus.MISSING: "[yellow]file missing, nothing restored[/yellow]",
    UndoStatus.KEPT_CHANGED_COPY: "[yellow]copy was changed, kept[/yellow]",
    UndoStatus.FAILED: "[red]failed[/red]",
}


@app.command()
def undo(
    ctx: typer.Context,
    n: int = typer.Argument(1, min=1, help="Number of most recent actions to reverse."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only show what would be undone."),
) -> None:
    """Reverse the last N moves/copies (files go back where they came from)."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    log_path = default_log_path(cfg.library)
    if not log_path.is_file():
        console.print("Nothing to undo.")
        return
    with ActivityLog(log_path) as log, IndexStore(default_index_path(cfg.library)) as store:
        if dry_run:
            actions = plan_undo(log, n)
            if not actions:
                console.print("Nothing to undo.")
                return
            console.print("[bold cyan]DRY RUN[/bold cyan]: would undo")
            for a in actions:
                console.print(f"  {a.kind.value}: {a.dest_path} → {a.source_path.parent}/")
            return
        report = undo_last(cfg, log, store, n)

    if not report.items:
        console.print("Nothing to undo.")
        return
    for item in report.items:
        a = item.action
        name = short_name(a.source_path.name)
        line = f"{_UNDO_TEXT[item.status]} {name}"
        if item.restored_to is not None:
            line += f" → {item.restored_to}"
        elif item.note and item.status != UndoStatus.REMOVED_COPY:
            line += f"  [dim]({item.note})[/dim]"
        console.print(line)
    done = report.count(UndoStatus.RESTORED) + report.count(UndoStatus.REMOVED_COPY)
    console.print(f"\nUndid {done} of {len(report.items)} actions.")
    if report.count(UndoStatus.FAILED):
        raise typer.Exit(code=1)


sources_app = typer.Typer(help="Manage source folders (stored in config.yaml).", no_args_is_help=True)
app.add_typer(sources_app, name="sources")


def _registry_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ConfigError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc


@sources_app.command("list")
def sources_list(ctx: typer.Context) -> None:
    """List source folders."""
    state: AppState = ctx.obj
    sources = _registry_call(list_sources, state.config_path)
    if not sources:
        console.print("No sources configured. Add one with [bold]imgsort sources add PATH[/bold].")
        return
    table = Table(show_edge=False)
    table.add_column("Folder", overflow="fold")
    for col in ("Mode", "Action", "Recursive", "Enabled", "Exists"):
        table.add_column(col)
    for s in sources:
        table.add_row(
            str(s.path),
            s.mode,
            s.action,
            "yes" if s.recursive else "no",
            "yes" if s.enabled else "[dim]no[/dim]",
            "yes" if s.path.is_dir() else "[red]no[/red]",
        )
    console.print(table)


@sources_app.command("add")
def sources_add(
    ctx: typer.Context,
    path: str = typer.Argument(..., help="Folder to sort images from."),
    mode: str = typer.Option("watch", "--mode", help="watch (continuous) or scan (on demand)."),
    action: str = typer.Option("move", "--action", help="move, or copy (when another app expects the file to stay)."),
    recursive: bool = typer.Option(False, "--recursive", help="Include sub-folders."),
    disabled: bool = typer.Option(False, "--disabled", help="Add but keep disabled."),
) -> None:
    """Add a source folder."""
    state: AppState = ctx.obj
    src = _registry_call(
        add_source, state.config_path, path, mode=mode, recursive=recursive, action=action, enabled=not disabled
    )
    console.print(f"[green]✓[/green] Added source {src.path} ({src.mode}, {src.action})")
    if not src.path.is_dir():
        console.print("[yellow]Note: this folder does not exist yet.[/yellow]")
    console.print(f"[dim]Previous config saved as {state.config_path.name}.bak[/dim]")


@sources_app.command("remove")
def sources_remove(ctx: typer.Context, path: str = typer.Argument(..., help="Source folder to remove.")) -> None:
    """Remove a source folder (its files are not touched)."""
    state: AppState = ctx.obj
    removed = _registry_call(remove_source, state.config_path, path)
    console.print(f"[green]✓[/green] Removed source {removed}")


@sources_app.command("enable")
def sources_enable(ctx: typer.Context, path: str = typer.Argument(...)) -> None:
    """Enable a source folder."""
    state: AppState = ctx.obj
    src = _registry_call(set_enabled, state.config_path, path, True)
    console.print(f"[green]✓[/green] Enabled {src.path}")


@sources_app.command("disable")
def sources_disable(ctx: typer.Context, path: str = typer.Argument(...)) -> None:
    """Temporarily disable a source folder."""
    state: AppState = ctx.obj
    src = _registry_call(set_enabled, state.config_path, path, False)
    console.print(f"[green]✓[/green] Disabled {src.path}")


@app.command()
def watch(
    ctx: typer.Context,
    dry_run: Optional[bool] = typer.Option(
        None,
        "--dry-run/--apply",
        help="Preview only, or move/copy files. Default: dry run if no scan has run yet, else apply.",
        show_default=False,
    ),
    backlog: bool = typer.Option(
        False, "--backlog", help="Also sort images already in the folders (default: only new ones)."
    ),
) -> None:
    """Watch the sources and sort new images as they arrive (Ctrl+C to stop)."""
    import logging
    import signal

    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    targets = watch_targets(cfg)
    if not targets:
        err_console.print(
            "[red]No folders to watch.[/red] Sources need mode 'watch', must be enabled and must exist."
        )
        raise typer.Exit(code=2)

    embedder = _load_embedder(cfg, state.quiet)
    head, fusion_weight = _active_model(cfg, embedder, state.quiet)
    log_file = default_log_path(cfg.library).with_name("watch.log")
    file_log = logging.getLogger("imgsort.watch")
    file_log.setLevel(logging.INFO)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    file_log.addHandler(handler)

    stop = {"requested": False}

    def on_sigint(signum, frame) -> None:  # noqa: ARG001
        if stop["requested"]:
            raise KeyboardInterrupt
        stop["requested"] = True
        console.print("\n[yellow]Stopping after the current batch... (Ctrl+C again to force)[/yellow]")

    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(
        default_log_path(cfg.library)
    ) as log:
        if len(store.load(embedder.model_version)) == 0:
            err_console.print("[red]The index is empty.[/red] Run [bold]imgsort index[/bold] first.")
            file_log.removeHandler(handler)
            handler.close()
            raise typer.Exit(code=2)
        if dry_run is None:
            dry_run = cfg.safety.first_scan_dry_run and log.get_meta(FIRST_SCAN_META) is None

        queue: SettlingQueue[ScanTarget] = SettlingQueue(cfg.watch.settle_seconds)
        if backlog:
            for t in targets:
                for path in scan_folder(t.path, cfg.exclude, recursive=t.recursive).candidates:
                    queue.offer(path, t)

        def on_batch(report, applied) -> None:
            ops = {a.item.path: a.op for a in applied.applied} if applied else {}
            errs = applied.errors if applied else {}
            for item in report.items:
                if not state.quiet or item.path in errs:
                    _print_item(item, cfg, state.verbose, ops.get(item.path), errs.get(item.path))
                if item.path in ops:
                    file_log.info("%s %s -> %s (%s)", item.action, item.path, ops[item.path].destination, item.result.decision.value)
                elif item.path in errs:
                    file_log.error("%s: %s", item.path, errs[item.path])
                else:
                    file_log.info("dry-run %s -> %s/ (%s)", item.path, item.destination, item.result.decision.value)
            for path, match in report.duplicates.items():
                if not state.quiet:
                    console.print(f"[dim]Duplicate ({match.kind}) left in place: {short_name(path.name)}[/dim]")
                file_log.info("duplicate %s of %s", path, match.existing)
            for path, err in report.errors.items():
                err_console.print(f"[yellow]Error:[/yellow] {path.name}: {err}")
                file_log.error("%s: %s", path, err)

        watcher = SourceWatcher(cfg, queue)
        mode = "DRY RUN (nothing is moved)" if dry_run else "sorting"
        console.print(f"[bold]Watching[/bold] {len(targets)} folder(s), {mode}. Press Ctrl+C to stop.")
        for t in targets:
            console.print(f"  {t.path} ({t.action}{', recursive' if t.recursive else ''})")
        file_log.info("watch started (%s), folders: %s", mode, ", ".join(str(t.path) for t in targets))

        previous = signal.signal(signal.SIGINT, on_sigint)
        watcher.start()
        try:
            stats = run_watch(
                cfg, embedder, store, log, queue,
                dry_run=dry_run, should_stop=lambda: stop["requested"], on_batch=on_batch,
                head=head, fusion_weight=fusion_weight,
            )
        finally:
            watcher.stop()
            signal.signal(signal.SIGINT, previous)
            log.set_meta(FIRST_SCAN_META, "1")

    verb = "Previewed" if dry_run else "Sorted"
    console.print(
        f"{verb} {stats.sorted if not dry_run else '-'} images in {stats.batches} batches; "
        f"{stats.duplicates} duplicates left in place; {stats.errors} errors. Log: {log_file}"
    )
    file_log.info("watch stopped: %s", stats)
    file_log.removeHandler(handler)
    handler.close()


def _load_review(cfg: Config, state: AppState, embedder: Embedder, store: IndexStore, log: ActivityLog, limit=None):
    progress = Progress(
        TextColumn("Reading _Unsorted"), BarColumn(), MofNCompleteColumn(),
        console=console, disable=state.quiet, transient=True,
    )
    with progress:
        task = progress.add_task("load", total=len(unsorted_images(cfg)) if limit is None else limit)
        loaded = load_review_items(cfg, embedder, store, log, limit=limit,
                                   progress=lambda n: progress.advance(task, n))
    for path, err in loaded.errors.items():
        err_console.print(f"[yellow]Skipped unreadable file:[/yellow] {path.name} ({err})")
    return loaded


def _new_category_flow(cfg: Config, name: str) -> str | None:
    """Create a category from a typed name (the typing is the user's confirmation)."""
    existing = find_category(cfg, name)
    if existing is not None:
        return existing
    try:
        create_category(cfg, name)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        return None
    console.print(f"  [green]✓ Created {name.strip()}/[/green]")
    return name.strip()


@app.command()
def review(
    ctx: typer.Context,
    limit: Optional[int] = typer.Option(None, "--limit", min=1, help="Review at most this many images."),
) -> None:
    """Go through _Unsorted/: choose a category, create a new one, or skip."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    if not unsorted_images(cfg):
        console.print("Nothing to review: _Unsorted/ is empty.")
        return
    embedder = _load_embedder(cfg, state.quiet)
    batch = new_batch_id()
    done = skipped = 0
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(default_log_path(cfg.library)) as log:
        loaded = _load_review(cfg, state, embedder, store, log, limit)
        total = len(loaded.items)
        for i, item in enumerate(loaded.items, 1):
            console.print(f"\n[bold]\\[{i}/{total}][/bold] {short_name(item.path.name)}")
            if item.came_from is not None:
                why = _REASON_TEXT.get(Reason(item.logged_reason), "") if item.logged_reason in Reason._value2member_map_ else ""
                console.print(f"  [dim]from {item.came_from.parent}{' · ' + why if why else ''}[/dim]")
            for n, s in enumerate(item.suggestions, 1):
                console.print(f"  {n}. {s.category:<16} {s.score:.3f}")
            console.print("  [dim]\\[1-3] choose  [n] new category  [s] skip  [o] open image  [q] quit  (or type a category name)[/dim]")
            while True:
                answer = typer.prompt(">", default="s", show_default=False).strip()
                low = answer.lower()
                target = None
                if low == "q":
                    break
                if low in ("s", ""):
                    skipped += 1
                    break
                if low == "o":
                    typer.launch(str(item.path))
                    continue
                if low == "n":
                    name = typer.prompt("  New category name").strip()
                    target = _new_category_flow(cfg, name)
                    if target is None:
                        continue
                elif low.isdigit() and 1 <= int(low) <= len(item.suggestions):
                    target = item.suggestions[int(low) - 1].category
                else:
                    target = find_category(cfg, answer)
                    if target is None:
                        err_console.print(f"  [yellow]No category '{answer}'. Use [n] to create it.[/yellow]")
                        continue
                try:
                    op = assign(cfg, item, target, store, log, embedder.model_version, batch)
                except (ConfigError, MoveError, OSError) as exc:
                    err_console.print(f"  [red]Not moved:[/red] {exc}")
                    break
                console.print(f"  [green]✓ Moved to {target}/{short_name(op.destination.name)}[/green]")
                done += 1
                break
            if low == "q":
                break
    console.print(f"\nReviewed: {done} moved, {skipped} skipped. Undo with [bold]imgsort undo {done}[/bold]." if done else f"\nReviewed: 0 moved, {skipped} skipped.")


@app.command()
def cluster(ctx: typer.Context) -> None:
    """Group similar images in _Unsorted/ and propose them as new categories."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    if len(unsorted_images(cfg)) < 2:
        console.print("Not enough images in _Unsorted/ to group.")
        return
    embedder = _load_embedder(cfg, state.quiet)
    batch = new_batch_id()
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(default_log_path(cfg.library)) as log:
        loaded = _load_review(cfg, state, embedder, store, log)
        items = loaded.items
        vectors = np.stack([it.embedding for it in items]) if items else np.zeros((0, 1), np.float32)
        groups = propose_groups(
            vectors, cfg.clustering.max_distance, cfg.clustering.min_group_size,
            store.load(embedder.model_version),
        )
        if not groups:
            console.print(
                f"No groups of {cfg.clustering.min_group_size}+ similar images found in _Unsorted/ "
                f"({len(items)} images). Use [bold]imgsort review[/bold] to sort them one by one."
            )
            return
        console.print(f"Found {len(groups)} possible new categories in _Unsorted/:")
        for gi, g in enumerate(groups, 1):
            names = ", ".join(short_name(items[m].path.name, 28) for m in g.members[:3])
            more = ", ..." if len(g) > 3 else ""
            console.print(f"  Group {gi}: {len(g)} images, similarity {g.cohesion:.2f} ({names}{more})")
        moved_total = 0
        for gi, g in enumerate(groups, 1):
            members = [items[m] for m in g.members]
            console.print(f"\n[bold]Group {gi}[/bold]: {len(g)} images")
            for it in members:
                console.print(f"  · {short_name(it.path.name)}")
            if g.closest_category is not None:
                console.print(f"  [dim]closest existing category: {g.closest_category} ({g.closest_score:.2f})[/dim]")
            while True:
                name = typer.prompt(
                    f"Name group {gi} (Enter = skip, o = open images)", default="", show_default=False
                ).strip()
                if name.lower() == "o":
                    for it in members:
                        typer.launch(str(it.path))
                    continue
                break
            if not name:
                continue
            existing = find_category(cfg, name)
            if existing is not None:
                if not typer.confirm(f"  Add these {len(g)} images to the existing category '{existing}'?", default=True):
                    continue
                target = existing
            else:
                target = _new_category_flow(cfg, name)
                if target is None:
                    continue
            moved = 0
            for it in members:
                try:
                    assign(cfg, it, target, store, log, embedder.model_version, batch, note="cluster")
                    moved += 1
                except (ConfigError, MoveError, OSError) as exc:
                    err_console.print(f"  [red]Not moved:[/red] {it.path.name}: {exc}")
            moved_total += moved
            console.print(f"  [green]✓ {target}/ now has {moved} more images[/green]")
    if moved_total:
        console.print(f"\nMoved {moved_total} images. Undo with [bold]imgsort undo {moved_total}[/bold].")


category_app = typer.Typer(help="Rename or merge categories.", no_args_is_help=True)
app.add_typer(category_app, name="category")


@category_app.command("rename")
def category_rename(
    ctx: typer.Context,
    old: str = typer.Argument(..., help="Current category name."),
    new: str = typer.Argument(..., help="New category name."),
) -> None:
    """Rename a category folder (never overwrites; undoable)."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(default_log_path(cfg.library)) as log:
        try:
            dst = rename_category(cfg, old, new, store, log, new_batch_id())
        except ConfigError as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=2) from exc
    console.print(f"[green]✓[/green] Renamed {old} → {dst.name}. Undo with [bold]imgsort undo[/bold].")


@category_app.command("merge")
def category_merge(
    ctx: typer.Context,
    source: str = typer.Argument(..., help="Category to empty."),
    target: str = typer.Argument(..., help="Category that receives the images."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Move all images of SOURCE into TARGET (each move undoable)."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    if not yes and not typer.confirm(f"Move all images from '{source}' into '{target}'?", default=False):
        raise typer.Exit(code=1)
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(default_log_path(cfg.library)) as log:
        try:
            report = merge_categories(cfg, source, target, store, log, new_batch_id())
        except ConfigError as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=2) from exc
    for path, err in report.errors.items():
        err_console.print(f"[red]Not moved:[/red] {path.name}: {err}")
    note = f" and removed the empty {source}/ folder" if report.removed_folder else ""
    console.print(f"[green]✓[/green] Moved {len(report.moved)} images into {target}/{note}.")
    if report.moved:
        console.print(f"Undo with [bold]imgsort undo {len(report.moved)}[/bold].")
    if report.errors:
        raise typer.Exit(code=1)


def _eval_row(table: Table, name: str, r: EvalResult) -> None:
    table.add_row(
        name, str(r.n), f"{r.accuracy:.1%}", str(r.auto_correct),
        f"[red]{r.auto_wrong}[/red]" if r.auto_wrong else "0", str(r.to_unsorted),
    )


def _eval_table(title: str) -> Table:
    table = Table(title=title, show_edge=False)
    for col, just in (("Model", "left"), ("Images", "right"), ("Top-1 acc.", "right"),
                      ("Auto ✓", "right"), ("Auto ✗", "right"), ("→ _Unsorted", "right")):
        table.add_column(col, justify=just)
    return table


def _print_confusion(r: EvalResult) -> None:
    if not r.labels:
        return
    table = Table(title="Confusion matrix (rows: true, columns: predicted)", show_edge=False)
    table.add_column("")
    for lab in r.labels:
        table.add_column(lab[:10], justify="right")
    for i, lab in enumerate(r.labels):
        table.add_row(lab[:16], *[f"[bold]{v}[/bold]" if i == j and v else str(v) for j, v in enumerate(r.confusion[i])])
    console.print(table)


def _train_level2(cfg: Config, index_data, registry: ModelRegistry, log: ActivityLog, force: bool, quiet: bool):
    t = cfg.training
    if not quiet:
        console.print(
            f"Level 2: fine-tuning the top {t.unfreeze_blocks} blocks of {cfg.model.backbone} "
            f"(≤ {t.epochs} epochs, early stopping after {t.early_stopping_patience}, batch {t.batch_size}, "
            f"mixed precision {'on' if t.mixed_precision else 'off'})"
        )
    status = console.status("Preparing...", spinner="dots") if not quiet else nullcontext()

    def on_stage(msg: str) -> None:
        if not quiet:
            status.update(msg[:1].upper() + msg[1:] + "...")

    def on_epoch(row: dict) -> None:
        if not quiet:
            console.print(
                f"  epoch {row['epoch']:>2}  loss {row['train_loss']:.3f}  "
                f"val acc {row['val_accuracy']:.1%}  ({row['seconds']:.0f}s)"
            )

    with status:
        result = train_level2(cfg, index_data, registry, log, force=force, on_epoch=on_epoch, on_stage=on_stage)
    ft = result.finetune
    console.print(
        f"Fine-tuning took {ft.seconds:.0f}s on {ft.device}; best epoch {ft.best_epoch} "
        f"(val acc {ft.best_val_accuracy:.1%}){', stopped early' if ft.stopped_early else ''}"
    )
    return result


@app.command()
def train(
    ctx: typer.Context,
    level: int = typer.Option(
        1, "--level", min=1, max=2,
        help="1: classification head on cached embeddings (seconds). "
             "2: fine-tune the top backbone blocks on the images (minutes on a GPU).",
    ),
    force: bool = typer.Option(False, "--force", help="Promote the new model even if it is not better."),
) -> None:
    """Train a model on the library and promote it if it beats the current one."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    version = current_model_version(cfg)
    registry = ModelRegistry(cfg.models_dir)
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(default_log_path(cfg.library)) as log:
        index_data = store.load(version)
        if len(index_data) == 0:
            err_console.print("[red]The index is empty for the current model.[/red] Run [bold]imgsort index[/bold] first.")
            raise typer.Exit(code=2)
        try:
            if level == 1:
                with console.status("Training Level 1 head...", spinner="dots") if not state.quiet else nullcontext():
                    result = train_level1(cfg, index_data, registry, log, force=force)
            else:
                result = _train_level2(cfg, index_data, registry, log, force, state.quiet)
        except (TrainError, BackboneError) as exc:
            err_console.print(f"[red]Cannot train:[/red] {exc}")
            raise typer.Exit(code=2) from exc
        except torch.cuda.OutOfMemoryError as exc:
            err_console.print("[red]The GPU ran out of memory.[/red] Halve training.batch_size in the config and try again.")
            raise typer.Exit(code=2) from exc

        if level == 2 and result.promoted and result.new_index is not None:
            # New backbone version: rebuild the index with it (hard rule 5).
            with console.status("Rebuilding the index for the fine-tuned backbone...", spinner="dots") if not state.quiet else nullcontext():
                report = update_index(cfg, make_embedder(cfg), store, batch_size=cfg.training.batch_size)
            console.print(f"Index rebuilt for {result.record.backbone_version}: {report.total} images")

    ds = result.dataset
    table = Table(title="Dataset (stable split)", show_edge=False)
    for col in ("Category", "Train", "Val", "Test"):
        table.add_column(col, justify="left" if col == "Category" else "right")
    for cat, c in ds.class_counts().items():
        table.add_row(cat, str(c["train"]), str(c["val"]), str(c["test"]))
    console.print(table)
    if ds.excluded:
        console.print(f"[yellow]Not trained (fewer than {cfg.training.min_images_per_category} images, similarity only):[/yellow] "
                      + ", ".join(f"{k} ({v})" for k, v in ds.excluded.items()))
    if ds.corrections:
        console.print(f"User corrections weighted ×{cfg.training.correction_weight}: {ds.corrections}")
    rec = result.record
    console.print(f"Chosen regularisation C = {rec.regularization}, fusion weight w = {rec.fusion_weight:.1f} "
                  "(1.0 = similarity only)")

    t = _eval_table("Test set")
    _eval_row(t, "Level 0 (similarity)", result.test_baseline)
    if result.test_current is not None:
        _eval_row(t, f"current ({registry.active_id if not result.promoted else 'previous'})", result.test_current)
    _eval_row(t, f"new {rec.id} (Level {rec.level})", result.test_new)
    console.print(t)
    if result.promoted:
        console.print(f"[green]✓ Promoted {rec.id}[/green]: {result.reason}.")
    else:
        console.print(f"[yellow]Kept the current model[/yellow]: {rec.id} {result.reason}. "
                      f"Saved anyway; use [bold]imgsort models use {rec.id}[/bold] to switch.")


@app.command()
def evaluate(ctx: typer.Context) -> None:
    """Accuracy, confusion matrix and unknown detection for Level 0 and the active model."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    version = current_model_version(cfg)
    registry = ModelRegistry(cfg.models_dir)
    active = registry.active_head(version)
    sim_label = "Level 0 (similarity)" if "/ft-" not in version else "Similarity only (fine-tuned)"
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(default_log_path(cfg.library)) as log:
        index_data = store.load(version)
        if len(index_data) == 0:
            err_console.print("[red]The index is empty.[/red] Run [bold]imgsort index[/bold] first.")
            raise typer.Exit(code=2)
        ds = build_dataset(cfg, index_data, log)

    best = None
    if len(ds.test):
        ref = without(index_data, set(ds.test.paths))
        t = _eval_table("Library test split (held out from the index)")
        base = evaluate_decisions(ds.test.vectors, ds.test.labels, ref, cfg.decision, None, 1.0)
        _eval_row(t, sim_label, base)
        best = base
        if active is not None:
            head, rec = active
            res = evaluate_decisions(ds.test.vectors, ds.test.labels, ref, cfg.decision, head, rec.fusion_weight)
            _eval_row(t, f"{rec.id} (Level {rec.level})", res)
            best = res
        console.print(t)
    else:
        console.print("[yellow]No library test split yet[/yellow] (categories need "
                      f"{cfg.training.min_images_per_category}+ images).")

    known, unknown = external_test_set(cfg)
    if known or unknown:
        embedder = _load_embedder(cfg, state.quiet)
        head, w = _active_model(cfg, embedder, quiet=True)
        t = _eval_table(f"External test set ({cfg.test_set})")
        if known:
            emb = embedder.embed_paths([p for p, _ in known])
            label_of = dict(known)
            labels = [label_of[p] for p in emb.paths]  # aligned with emb.vectors
            base = evaluate_decisions(emb.vectors, labels, index_data, cfg.decision, None, 1.0)
            _eval_row(t, sim_label, base)
            best = base
            if head is not None:
                res = evaluate_decisions(emb.vectors, labels, index_data, cfg.decision, head, w)
                _eval_row(t, "active model", res)
                best = res
        console.print(t)
        if unknown:
            emb_u = embedder.embed_paths(unknown)
            u0 = evaluate_unknown(emb_u.vectors, index_data, cfg.decision, None, 1.0)
            line = f"Unknown detection ({u0.n} images from unseen categories): Level 0 {u0.rate:.1%}"
            if head is not None:
                u1 = evaluate_unknown(emb_u.vectors, index_data, cfg.decision, head, w)
                line += f", active model {u1.rate:.1%}"
            console.print(line)
    else:
        console.print(f"[dim]No external test set at {cfg.test_set} (category folders + _unknown/).[/dim]")
    if best is not None and state.verbose:
        _print_confusion(best)


models_app = typer.Typer(help="List trained models or choose the active one.", no_args_is_help=True)
app.add_typer(models_app, name="models")


@models_app.command("list")
def models_list(ctx: typer.Context) -> None:
    """List trained models."""
    state: AppState = ctx.obj
    cfg = state.load()
    registry = ModelRegistry(cfg.models_dir)
    if not registry.records:
        console.print("No trained models yet (Level 0: similarity only). Run [bold]imgsort train[/bold].")
        return
    table = Table(show_edge=False)
    for col in ("", "Model", "Level", "Categories", "Train", "w", "Test acc.", "Level 0 acc.", "Backbone"):
        table.add_column(col)
    for r in registry.records:
        table.add_row(
            "[green]●[/green]" if r.id == registry.active_id else "", r.id, str(r.level),
            str(len(r.categories)), str(r.n_train), f"{r.fusion_weight:.1f}",
            f"{r.metrics.get('test_accuracy', 0):.1%}", f"{r.metrics.get('baseline_test_accuracy', 0):.1%}",
            r.backbone_version,
        )
    console.print(table)
    if registry.active_id is None:
        console.print("Active: Level 0 (similarity only)")


@models_app.command("use")
def models_use(ctx: typer.Context, model_id: str = typer.Argument(..., help="Model id (e.g. v2), or 'level0'.")) -> None:
    """Make a model active, or 'level0' for similarity only."""
    state: AppState = ctx.obj
    cfg = state.load()
    registry = ModelRegistry(cfg.models_dir)
    before = registry.active_backbone(cfg.model.backbone, cfg.model.image_size)[1]
    if model_id.lower() in ("level0", "none", "off"):
        registry.deactivate()
        console.print("[green]✓[/green] Using Level 0 (similarity only).")
    else:
        try:
            registry.promote(model_id)
        except KeyError as exc:
            err_console.print(f"[red]No model {model_id}.[/red] See [bold]imgsort models list[/bold].")
            raise typer.Exit(code=2) from exc
        console.print(f"[green]✓[/green] Active model: {model_id}")
    after = registry.active_backbone(cfg.model.backbone, cfg.model.image_size)[1]
    if after != before:
        console.print(
            f"[yellow]The backbone changed ({before} → {after}).[/yellow] "
            "Run [bold]imgsort index[/bold] to rebuild the index before sorting."
        )


def make_named_embedder(config: Config, name: str) -> Embedder:
    """A pretrained embedder for one backbone, for comparisons (tests replace this)."""
    return TorchEmbedder(load_backbone(name, config.model.image_size, config.model.device))


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v:.1%}"


@app.command()
def compare(
    ctx: typer.Context,
    backbones: str = typer.Option(
        "mobilenet_v3_large,efficientnet_b0,resnet50", "--backbones",
        help="Comma-separated backbones (clip_vit_b32 needs the optional clip package).",
    ),
    out: Optional[Path] = typer.Option(None, "--out", help="Also write compare.json and figures here."),
) -> None:
    """Compare pretrained backbones on the library and test set: accuracy, unknown separation, speed.

    The index is not changed. The first run downloads each backbone's weights once.
    """
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    names = [n.strip() for n in backbones.split(",") if n.strip()]
    status = console.status("", spinner="dots") if not state.quiet else nullcontext()
    with status:
        rows = compare_backbones(
            cfg, names, lambda n: make_named_embedder(cfg, n),
            on_backbone=lambda n: status.update(f"Embedding with {n}...") if not state.quiet else None,
        )
    table = Table(title="Backbone comparison (similarity only, threshold-free)", show_edge=False)
    for col in ("Backbone", "Dim", "Images/s", "Leave-one-out acc.", "Test acc.", "Unknown AUC"):
        table.add_column(col, justify="left" if col == "Backbone" else "right")
    for r in rows:
        if r.error:
            table.add_row(r.name, "", "", f"[red]error: {r.error[:60]}[/red]", "", "")
        else:
            table.add_row(
                r.name, str(r.dim), f"{r.images_per_second:.0f}", _pct(r.loo_accuracy),
                _pct(r.test_accuracy), "–" if r.unknown_auc is None else f"{r.unknown_auc:.3f}",
            )
    console.print(table)
    n_lib = next((r.n_library for r in rows if not r.error), 0)
    console.print(f"[dim]{n_lib} library images; test set {cfg.test_set}. "
                  "Unknown AUC 1.0 = known and unknown images perfectly separable by a threshold.[/dim]")
    if out is not None:
        try:
            written = [
                write_json({"backbones": [r.as_dict() for r in rows]}, out / "compare.json"),
                plot_backbones(rows, out / "backbones.png"),
            ]
            for r in rows:
                if r.error is None and len(r.scores.known_best):
                    written.append(plot_score_distributions(
                        r.scores, cfg.decision.low_threshold, cfg.decision.high_threshold,
                        out / f"scores_{r.name}.png", f"{r.name}: best score per test image",
                    ))
        except ReportError as exc:
            err_console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=2) from exc
        for p in written:
            console.print(f"[green]✓[/green] {p}")
    if any(r.error for r in rows):
        raise typer.Exit(code=1)


@app.command()
def report(
    ctx: typer.Context,
    out: Path = typer.Option(Path("reports"), "--out", help="Folder for figures and metrics.json."),
) -> None:
    """Write evaluation figures and metrics for the active model (for the project report)."""
    state: AppState = ctx.obj
    cfg = state.load()
    _require_library(cfg)
    embedder = _load_embedder(cfg, state.quiet)
    head, w = _active_model(cfg, embedder, quiet=True)
    registry = ModelRegistry(cfg.models_dir)
    model_name = registry.active_id or "level0"
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(default_log_path(cfg.library)) as log:
        index_data = store.load(embedder.model_version)
        if len(index_data) == 0:
            err_console.print("[red]The index is empty for the current model.[/red] Run [bold]imgsort index[/bold] first.")
            raise typer.Exit(code=2)
        ds = build_dataset(cfg, index_data, log)

    metrics: dict = {"model": model_name, "model_version": embedder.model_version,
                     "thresholds": {"low": cfg.decision.low_threshold, "high": cfg.decision.high_threshold,
                                    "min_margin": cfg.decision.min_margin, "scoring": cfg.decision.scoring},
                     "library_images": len(index_data)}
    written: list[Path] = []
    try:
        if len(ds.test):
            ref = without(index_data, set(ds.test.paths))
            base = evaluate_decisions(ds.test.vectors, ds.test.labels, ref, cfg.decision, None, 1.0)
            res = evaluate_decisions(ds.test.vectors, ds.test.labels, ref, cfg.decision, head, w) if head else base
            metrics["library_test_split"] = {"similarity_only": eval_dict(base), "active": eval_dict(res)}
            written.append(plot_confusion(res, out / "confusion_library_split.png", f"Library test split ({model_name})"))

        known, unknown = external_test_set(cfg)
        if known or unknown:
            k_emb = embedder.embed_paths([p for p, _ in known])
            k_label = dict(known)
            k_labels = [k_label[p] for p in k_emb.paths]
            u_emb = embedder.embed_paths(unknown)
            ext: dict = {}
            if k_labels:
                base = evaluate_decisions(k_emb.vectors, k_labels, index_data, cfg.decision, None, 1.0)
                res = evaluate_decisions(k_emb.vectors, k_labels, index_data, cfg.decision, head, w) if head else base
                ext["similarity_only"], ext["active"] = eval_dict(base), eval_dict(res)
                written.append(plot_confusion(res, out / "confusion_test_set.png", f"External test set ({model_name})"))
            if len(u_emb.paths):
                ext["unknown_detection"] = {
                    "images": len(u_emb.paths),
                    "similarity_only": evaluate_unknown(u_emb.vectors, index_data, cfg.decision, None, 1.0).rate,
                    "active": evaluate_unknown(u_emb.vectors, index_data, cfg.decision, head, w).rate,
                }
            scores = score_set(cfg, index_data, k_emb.vectors, k_labels, u_emb.vectors)
            ext["unknown_auc"] = scores.unknown_auc
            metrics["external_test_set"] = ext
            written.append(plot_score_distributions(
                scores, cfg.decision.low_threshold, cfg.decision.high_threshold,
                out / "score_distributions.png", f"Best score per test image ({embedder.model_version})",
            ))

        level2 = [r for r in registry.records if r.level == 2 and r.history]
        if level2:
            rec = level2[-1]
            metrics["level2_training"] = {"model": rec.id, "history": rec.history, "metrics": rec.metrics}
            written.append(plot_training_curve(rec.history, out / "level2_training.png", f"Level 2 fine-tuning ({rec.id})"))
        metrics["models"] = [
            {"id": r.id, "level": r.level, "active": r.id == registry.active_id, "fusion_weight": r.fusion_weight,
             "metrics": r.metrics, "backbone_version": r.backbone_version}
            for r in registry.records
        ]
        written.append(write_json(metrics, out / "metrics.json"))
    except ReportError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    for p in written:
        console.print(f"[green]✓[/green] {p}")


if __name__ == "__main__":
    app()
