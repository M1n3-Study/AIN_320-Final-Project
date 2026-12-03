# Smart Image Organizer (`imgsort`)

A terminal application that **automatically sorts new images into category folders**, using **image similarity** (pretrained CNN embeddings + cosine similarity) and **transfer learning** (Level 0 → 1 → 2). It runs **fully offline on a laptop**: no image ever leaves the computer.

University final project · Python 3.10+ · PyTorch + torchvision · 251 automated tests

**Documents:** [TUTORIAL.md](TUTORIAL.md) (step-by-step user guide) · [Architecture.md](Architecture.md) (full system design) · [Results](#5-results)

---

## 1. What it does

- The user keeps a **library**: one folder per category (`Cats/`, `Dogs/`, `Food/`, …). The folder name is the label.
- New images arrive in **several source folders**: Downloads, Desktop, Screenshots, a USB drive, …
- For each new image, `imgsort` computes an embedding and **compares it with every category** in the library.
- If it is confident, the image is **moved (or copied) into the best category**. Otherwise it goes to **`_Unsorted/`**, where the user can assign it, **create a new category**, or let the app **cluster** similar images and propose new categories.

```
New image (Downloads, Desktop, Screenshots, ...)
        │
        ▼
Filters (hidden, temporary, tiny files) → duplicate check (SHA-256 + perceptual hash)
        │
        ▼
Pretrained CNN → embedding (feature vector)
        │
        ▼
Cosine similarity per category (+ trained classifier, once trained)
        │
        ▼
Cats 0.79 │ Foods 0.09 │ Dogs 0.07
        │
        ├── confident             → move to Cats/
        └── low score / too close → _Unsorted/ → review or cluster → existing or NEW category
```

**Safety:** files are never deleted or overwritten (name clashes become `photo (1).jpg`). Every move or copy is recorded in an activity log and can be undone. The first scan is always a dry run.

---

## 2. Quick start

**Install** (Linux / macOS; on Windows just run `setup.bat`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
# CPU only:  pip install torch torchvision
pip install -e ".[dev]"
cp config/config.example.yaml config/config.yaml
pytest                      # 251 tests, run on CPU, no model download needed
```

**Use:**

```bash
imgsort init                # create _Unsorted/ in the library, check settings
# put 5-20 example images in each category folder of the library (data/library/ by default)
imgsort sort                # index the library, then sort the sources (1st run: preview only)
imgsort sort                # sort for real
imgsort undo 5              # reverse the last 5 actions
```

The first run downloads the pretrained weights once (about 20 MB). After that everything runs offline. See **[TUTORIAL.md](TUTORIAL.md)** for the full walkthrough.

Example output:

```
$ imgsort sort --dry-run
[image] captivating-close-up-a-curious-cat-s-mesme….webp   (Downloads)
        Cats 0.794 │ Foods 0.088 │ Dogs 0.073
        → would move to Cats/
[image] majestic-siberian-husky_964616-44384.webp   (Downloads)
        Dogs 0.191 │ Cats 0.110 │ Foods 0.031
        → no confident match → _Unsorted/

          Summary (dry run)
 Result                     ┃ Images
━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━
 Would auto-sort            │      5
 Uncertain → _Unsorted      │      2
 Unknown → _Unsorted        │      5
```

---

## 3. Commands

| Command | Purpose |
|---|---|
| `imgsort init` | Choose the library folder, create the settings file and `_Unsorted/` |
| `imgsort sort [FOLDER]` | **One step:** update the index, then sort (`index` + `scan`) |
| `imgsort index` | Compute and cache embeddings of library images (only new or changed ones) |
| `imgsort scan [FOLDER]` | Sort images in the sources, or in one given folder (copies by default) |
| `imgsort watch` | Run continuously and sort new images as they arrive |
| `imgsort sources add / remove / list / enable / disable` | Manage source folders (move or copy, recursive or not) |
| `imgsort review` | Go through `_Unsorted/`: choose a category, create a new one, or skip |
| `imgsort cluster` | Group similar unsorted images and propose them as new categories |
| `imgsort category rename / merge` | Tidy categories |
| `imgsort undo [N]` | Reverse the last N moves/copies |
| `imgsort train [--level 1\|2]` | Train a classifier head (1) or fine-tune the backbone (2); promoted only if better |
| `imgsort evaluate` | Accuracy, confusion matrix and unknown detection on the test set |
| `imgsort compare` | Compare pretrained backbones: accuracy, unknown separation, speed |
| `imgsort report` | Write evaluation figures and metrics for the report |
| `imgsort models list / use` | List trained models or choose the active one |
| `imgsort status` | Categories, image counts, model version, index state, sources |

`scan`, `sort` and `watch` accept `--dry-run` (show decisions, move nothing). Add `-v` for full details, `-c FILE` for another config file.

---

## 4. Method

### Transfer learning in three levels

| Level | What is trained | Cost |
|---|---|---|
| **0** Pretrained only | Nothing: ImageNet backbone embeddings + cosine similarity | Embedding the library once |
| **1** New head | Logistic-regression head on **cached embeddings** | Seconds |
| **2** Fine-tuning | Head + top backbone blocks, on images (mixed precision on GPU) | About 15 s for the experiment on an RTX 4050; minutes on CPU |

Training from scratch is out of scope: too costly for a laptop and unnecessary.

### Decision

1. **Category score** from the image's similarity to the category: best match, top-k mean, or **centroid** (configurable).
2. Once a model is trained, the score is **fused** with the classifier probability: `w × similarity + (1 − w) × probability`.
3. **Thresholds + margin** decide:
   - **auto-sort**: score ≥ high threshold and clear lead over the 2nd category,
   - **uncertain**: between the thresholds, or the top two categories are too close → `_Unsorted/`,
   - **unknown**: score < low threshold → `_Unsorted/`.
4. Categories with too few images are never used for auto-sorting.
5. After each confident sort or user confirmation, the new embedding is **added to the index**, so categories learn from new examples without retraining.

### Key design decisions

| Topic | Decision | Why |
|---|---|---|
| Core approach | **Similarity first** | Works immediately with few examples. New categories need no retraining |
| Unknown images | **Threshold + margin → `_Unsorted/` → review / cluster** | A classifier alone always guesses one of the known labels |
| Index | Every entry stores embedding, category, path and **model version** | Embeddings from different models are never compared |
| Model promotion | A new model becomes active **only if it beats the current one** on the test set | Training can never make sorting worse |
| Preprocessing | One shared module for library, new and training images | Identical inputs everywhere |
| Code organisation | `.py` package for the app; notebooks only call it | Notebooks are poor for apps, tests and Git |
| Engine vs. terminal | The engine returns data; only `cli.py` prints | Engine is fully testable |

Full details: **[Architecture.md](Architecture.md)**.

---

## 5. Results

**Experiment data** (reproducible, fixed seed, built by `tools/prepare_experiment.py`):

| Set | Content |
|---|---|
| Library | 3 categories × 60 images: **Cats**, **Dogs** (Oxford-IIIT Pet), **Foods** (Food-101) |
| Test set | 30 new images per category (never in the library) |
| Unknown images | 60 images of other objects (Caltech-101), which must go to `_Unsorted/` |

**Level 0 (pretrained MobileNetV3-Large, no training), external test set:**

| Metric | Result |
|---|---|
| Top-1 accuracy (best category correct) | **100 %** (90 / 90) |
| Auto-sorted correctly | **84** |
| Auto-sorted **wrongly** | **0** |
| Sent to `_Unsorted/` for review (correct category but not confident) | 6 |
| Unknown images correctly sent to `_Unsorted/` | **100 %** (60 / 60) |
| Unknown-detection AUC | **1.00** |

**Backbone comparison** (threshold-free):

| Backbone | Leave-one-out acc. | Test acc. | Unknown AUC |
|---|---|---|---|
| **MobileNetV3-Large** (default) | 0.99 | **1.00** | **1.00** |
| EfficientNet-B0 | 0.98 | 0.99 | 0.92 |
| ResNet-50 | **1.00** | 0.99 | **1.00** |

All three embed about 130–160 images per second on the RTX 4050. MobileNetV3-Large was kept as the default: it is the smallest model and gives the best unknown separation.

![Backbone comparison](reports/experiment/backbones.png)

The score distribution shows why unknown detection works: images from known categories score clearly higher than unknown images, and the thresholds sit in the gap between them.

![Score distributions](reports/experiment/score_distributions.png)

**Level 1 and Level 2:** both trained successfully (Level 2 fine-tuning took about 15 seconds on the GPU) and reached 100 % test accuracy. They did **not** beat Level 0, which was already at 100 %, so by design neither was promoted. On this clearly separated 3-category experiment, pretrained similarity alone is enough. Training levels matter more for many or visually similar categories.

More figures: [confusion matrix](reports/experiment/confusion_test_set.png) · [Level 2 training curve](reports/experiment/level2_training.png) · per-backbone score plots in [`reports/experiment/`](reports/experiment/). Raw numbers: [`metrics.json`](reports/experiment/metrics.json), [`compare.json`](reports/experiment/compare.json).

**Reproduce:**

```bash
python tools/prepare_experiment.py          # downloads the public datasets (about 1.8 GB) into data/datasets/
imgsort -c config/experiment.yaml index
imgsort -c config/experiment.yaml evaluate
imgsort -c config/experiment.yaml compare
imgsort -c config/experiment.yaml train --level 2
```

The datasets and trained models are **not in this repository** (too large; the tool downloads them).

---

## 6. Project structure

```
├── README.md                 ← this file
├── TUTORIAL.md               ← user guide
├── Architecture.md           ← full system design
├── pyproject.toml            ← package metadata, dependencies, `imgsort` command
├── requirements.txt
├── setup.bat                 ← one-click Windows setup
├── config/
│   ├── config.example.yaml   ← all settings: library, sources, model, thresholds, training
│   └── experiment.yaml       ← settings for the experiment above
├── src/imgsort/              ← the application
│   ├── cli.py                ← terminal commands (parsing and output only)
│   ├── config.py             ← load / validate settings
│   ├── pipeline.py           ← the sort pipeline (scan → decide → act)
│   ├── sources/              ← source registry, folder scanner, watcher
│   ├── ingestion/            ← filters, duplicate detection
│   ├── model/                ← preprocessing, backbones, embedder, classifier head
│   ├── index/                ← embedding index (SQLite, versioned by model)
│   ├── decision/             ← scoring, fusion, thresholds, clustering
│   ├── actions/              ← safe move/copy, activity log, undo
│   ├── review/               ← interactive terminal review
│   └── training/             ← dataset builder, Level 1/2 training, evaluation, model registry
├── tests/                    ← 251 pytest tests (CPU only, fake embedders, tiny generated images)
├── notebooks/                ← 01–06: dataset, backbones, thresholds, head, fine-tuning, evaluation
├── tools/
│   └── prepare_experiment.py ← builds the experiment library and test set
├── reports/experiment/       ← result figures and metrics
├── data/                     ← library, sample sources, datasets (not committed)
└── models/                   ← trained models (not committed)
```

The notebooks import from `src/imgsort`. They never contain logic the app depends on.

---

## 7. Requirements

- **Python 3.10+** on Windows, macOS or Linux.
- Any modern CPU and 8 GB RAM. An **NVIDIA GPU** speeds up embedding and Level 2 training but is optional; the app and all tests run on CPU.
- About 6–7 GB disk for the environment with CUDA PyTorch (about 1 GB CPU-only), plus your images.
- No separate CUDA Toolkit is needed: the CUDA build of PyTorch ships its own runtime.

**Main libraries:** `torch`, `torchvision` (models), `Pillow` (images), `numpy`, `scikit-learn` (Level 1 head, clustering, metrics), `imagehash` (near-duplicates), `watchdog` (folder watching), `typer` + `rich` (terminal), `PyYAML` (settings), `sqlite3` (index and activity log), `matplotlib` (figures), `pytest`. Optional: `open_clip_torch` (CLIP backbone), `pillow-heif` (HEIC photos).

**GPU tips (6 GB VRAM):** keep `training.mixed_precision: true`; start with `training.batch_size: 64` and halve it on a CUDA out-of-memory error; plug the laptop in.

---

## 8. Development

The project was built in five phases, each with its own tests:

| Phase | Scope | Level |
|---|---|---|
| 1. Prototype | Config, embedder, index, scoring, `init`, `index`, `scan --dry-run`, `status` | 0 |
| 2. Multi-source & safety | Source registry, `watch`, filters, duplicates, move/copy, activity log, `undo` | 0 |
| 3. Unknowns & review | `_Unsorted/`, `review`, new categories, `cluster`, category rename/merge | 0 |
| 4. Training | Cached-embedding head, score fusion, model registry, `train --level 1`, `evaluate` | 1 |
| 5. Fine-tuning & report | `train --level 2`, backbone comparison, full evaluation, figures | 2 |

```bash
pytest                                   # all tests
pytest tests/test_scoring.py -v          # one file
```
