# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Smart Image Organizer** (`imgsort`): a Python **terminal application** that sorts new images from several source folders (Downloads, Desktop, Screenshots, …) into category folders of a library. It uses **image similarity** (pretrained embeddings + cosine similarity) and **transfer learning** (Level 0 → 1 → 2). It is a university final project and runs **fully offline on a laptop**.

Read before making changes:
- `README.md`: goals, key decisions, commands, roadmap
- `Architecture.md`: full design. Section numbers are referenced in module docstrings

## Current status

**All five phases are implemented** (`Architecture.md` section 12): `init`, `index`, `scan`, `status`, `sources`, `watch`, `undo`, `review`, `cluster`, `category`, `train --level 1/2`, `evaluate`. Experiment results and figures are in `reports/experiment/` (library built by `tools/prepare_experiment.py`, config `config/experiment.yaml`). Remaining work is polish, bug fixes and the final report. Keep all tests green.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # CUDA build FIRST
python -c "import torch; print(torch.cuda.is_available())"   # must print True before continuing
pip install -e ".[dev]"
cp config/config.example.yaml config/config.yaml
nbstripout --install               # strip notebook outputs on commit (needs a git repo)
```

## Commands

```bash
pytest                                        # all tests (testpaths = tests/)
pytest tests/test_scoring.py                  # one file
pytest tests/test_scoring.py::test_name -v    # one test
pytest -k margin                              # tests matching a keyword
imgsort --help                                # CLI entry point: imgsort.cli:app (a typer app)
```

`pyproject.toml` already points the `imgsort` script at `imgsort.cli:app`, so `cli.py` must define a module-level `typer.Typer()` named `app`. No linter or formatter is configured yet.

## Hard rules

1. **Never touch real user folders during development or tests.** Use only `data/sample_sources/` and `data/library/`, or temporary directories in tests. Do not run commands against `~/Downloads`, `~/Desktop` or similar unless the user explicitly asks.
2. **Never delete or overwrite user files.** Resolve name clashes (`photo (1).jpg`). Every move or copy is recorded in the activity log and is undoable.
3. **The library folder is never a source.** Enforce this in the source registry.
4. **Engine and CLI are separate.** `cli.py` only parses arguments, calls the engine and formats output. No `print()` or `input()` in engine modules. Return data and let the CLI display it.
5. **Embeddings are versioned by model.** Never compare embeddings from different backbone versions. A backbone change requires a full index rebuild.
6. **Identical preprocessing** for library images, new images and training data (`model/preprocess.py` is the single source).
7. **Never create a category without user confirmation** (`review`, `cluster`).
8. **Notebooks never contain logic the app depends on.** They import from `imgsort`. Logic that works in a notebook is moved into `src/imgsort` with a test.
9. **Offline only.** No network calls at runtime, except the one-time download of pretrained weights.

## Design summary

- **Layers** (`Architecture.md` section 2):
  - Source (`sources/`)
  - Ingestion (`ingestion/`)
  - Intelligence (`model/`, `index/`, `decision/`)
  - Action (`actions/`)
  - Training (`training/`)
  - Terminal (`cli.py`, `review/`)
- **Decision:** category score = best match / top-k mean / centroid. Fused with classifier probability once Level 1 exists (`w × sim + (1 − w) × prob`). Then thresholds + margin decide **auto-sort / uncertain / unknown**. Uncertain and unknown images go to `_Unsorted/`.
- **Unknown categories** (section 5): detect with low similarity, small margin, uncertain classifier. Handle with `_Unsorted/`, `review` (can create a new category), and `cluster` (groups unsorted images and proposes categories). New categories use similarity only until the next training.
- **Training** (section 1.3–1.4, 3.5):
  - Level 1 trains a head on **cached embeddings**, which is cheap (seconds).
  - Level 2 fine-tunes the top backbone blocks.
  - **All levels run locally** on the laptop's RTX 4050 (6 GB VRAM), with mixed precision and the `training:` settings in config (`Architecture.md` section 3.7). Colab / Kaggle is only a fallback.
  - **Tests must run without a GPU** (CPU, fake embedders). Never make a test depend on CUDA.
  - Promote a new model only if it beats the current one on the test set.
- **Sort pipeline** (section 4.1), which spans most packages: `sources/scanner` or `sources/watcher` → `ingestion/filters` (hidden, temp extensions, `min_image_size_px`) → `ingestion/dedup` → `model/preprocess` + `model/embedder` → `decision/scoring` against `index/store` → `decision/engine` (fusion + thresholds) → `actions/mover` + `actions/activity_log`. After a confident sort or a user confirmation, the new embedding is **added to the index**, so categories gain examples without retraining.
- **Index invariants:** every entry stores embedding, category, path and **model version**. Indexing is incremental (only new or changed images). Level 1 leaves the backbone unchanged, so the index stays valid. Level 2 or a backbone switch forces a full rebuild.
- **Safety defaults:** the first `scan` after `init` defaults to dry-run (`safety.first_scan_dry_run`). Categories with fewer than `decision.min_category_size` images are not used for auto-sorting.
- **Training data:** the library is the dataset (folder name = label). User corrections from the activity log are weighted higher.
- **Config:** `config/config.yaml` (git-ignored). Example in `config/config.example.yaml`. No hard-coded paths or thresholds.

## Tech stack

Python 3.10+, PyTorch + torchvision, Pillow, NumPy, watchdog, typer + rich, PyYAML, SQLite (stdlib), imagehash, scikit-learn, pytest. Optional: open_clip_torch, faiss-cpu, pillow-heif, pyinstaller.

## Conventions

- Use `pathlib.Path` everywhere. Keep code cross-platform (Windows / macOS / Linux).
- Use type hints and docstrings on public functions.
- Every engine module gets tests in `tests/` (e.g. `tests/test_scoring.py`). Use tiny generated images or fake embedders in tests, so tests do not download model weights.
- Use device selection `auto` (CUDA → MPS → CPU).
- Keep the CLI output readable: per-image line with top-3 scores and the decision, a summary table, progress bars for long work, exit code 0 on success.
- Clear notebook outputs before committing (`nbstripout`).
- Make small, focused commits per feature.

## When unsure

Check `Architecture.md` first. If the design does not answer the question, ask the user rather than guessing, especially about anything that moves files or changes the library.
