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

    embedder = _load_embedder(cfg, state.quiet)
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
def status(ctx: typer.Context) -> None:
    """Show categories, image counts, model version, index state and sources."""
    state: AppState = ctx.obj
    cfg = state.load()
    st = collect_status(cfg, state.config_path)

    console.print(f"[bold]Config[/bold]   {st.config_path}")
    lib_note = "" if st.library_exists else "  [red](missing: run imgsort init)[/red]"
    console.print(f"[bold]Library[/bold]  {st.library}{lib_note}")
    console.print(
        f"[bold]Model[/bold]    {st.model_version} on {st.device} · "
        f"Level {st.training_level} (similarity only, no trained model)"
    )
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
