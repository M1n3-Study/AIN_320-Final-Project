# Smart Image Organizer

> A terminal application that automatically sorts new images into category folders, based on **image similarity** and **transfer learning**. It runs fully offline on a laptop.
>
> **Status:** design complete, implementation not started.
> Full system design: **[Architecture.md](Architecture.md)** · Guidance for Claude Code: **[CLAUDE.md](CLAUDE.md)**

---

## 1. Goal

- The user keeps a **library**: one folder per category (`Cats/`, `Cars/`, `Food/`, …). The folder name is the label.
- New images appear in **several places** on the computer: Downloads, Desktop, Screenshots, messaging-app folders, cloud-sync folders, USB drives, …
- For each new image, the system **rates its similarity** to the images in every category folder.
- The image is **moved (or copied) into the folder with the best score**.
- If nothing is similar enough, the image goes to **`_Unsorted/`**. There the user can assign it, or **create a new category**.

```
New image (Downloads, Desktop, Screenshots, ...)
        │
        ▼
Pretrained CNN (transfer learning) → embedding (feature vector)
        │
        ▼
Cosine similarity against every library image (+ trained classifier, once available)
        │
        ▼
Cats = 0.91   Cars = 0.42   Food = 0.38
        │
        ├── confident  → move to Cats/
        └── uncertain  → _Unsorted/ → review in terminal → existing or NEW category
```

---

## 2. Key decisions

| Topic | Decision | Why |
|---|---|---|
| Application type | **Terminal (command-line) application** | Fast to build and test. Clear output for the report. Can run in the background with `watch` |
| Language / framework | **Python 3.10+, PyTorch + torchvision** | Standard for transfer learning. Pretrained models available |
| Core approach | **Similarity first** (pretrained embeddings + cosine similarity) | Works immediately with few examples. New categories need no retraining |
| Transfer learning | **Level 0 → 1 → 2** (see below) | Starts working with no training, then improves |
| Training location | **Local laptop GPU (RTX 4050) for all levels.** Colab / Kaggle only as a fallback | Level 0/1 are cheap on any laptop. Level 2 takes minutes on the local GPU |
| Unknown images | **Threshold + margin → `_Unsorted/` → interactive review → new category**, plus clustering of unsorted images | A classifier alone always guesses one of the known labels |
| Code organisation | **`.py` package for the app, `.ipynb` notebooks for experiments only** | Notebooks are good for exploring, but poor for apps, tests and Git |
| Privacy | **Fully offline** | No image leaves the computer |
| Safety | **Never delete or overwrite.** Every action logged and undoable. Dry-run available | Users must trust a tool that moves their files |

### Transfer-learning levels

| Level | What is trained | Cost on a CPU laptop |
|---|---|---|
| **0** Pretrained only | Nothing. Embeddings + similarity | Embedding the library once: minutes |
| **1** New head | A small classifier trained on **cached embeddings** | **Seconds to a few minutes** |
| **2** Fine-tuning | Head + top backbone layers on images | About **5–20 minutes** on the local RTX 4050 (tens of minutes to an hour on CPU only) |

Training **from scratch** is out of scope. It is far too costly for a laptop and unnecessary.

---

## 3. Planned terminal commands

| Command | Purpose |
|---|---|
| `imgsort init` | Choose library folder, create settings file |
| `imgsort sources add / remove / list` | Manage source folders (move or copy, with or without sub-folders) |
| `imgsort index` | Compute and cache embeddings of all library images |
| `imgsort sort [FOLDER]` | One step: update the index with new library images, then scan (`index` + `scan`) |
| `imgsort scan [FOLDER]` | Sort images now in the sources, or in one given folder (e.g. a USB drive) |
| `imgsort watch` | Run continuously and sort new images as they arrive |
| `--dry-run` | Option for `scan` / `watch`: show decisions and scores, move nothing |
| `imgsort review` | Go through `_Unsorted/`: choose a category, create a new one, skip |
| `imgsort cluster` | Group similar unsorted images and propose new categories |
| `imgsort undo [N]` | Reverse the last N actions |
| `imgsort train [--level 1\|2]` | Train the classification head (1) or fine-tune (2) |
| `imgsort evaluate` | Accuracy, confusion matrix and unknown-detection rate on the test set |
| `imgsort status` | Categories, image counts, model version, sources, pending retraining |

Example of the planned output:

```
$ imgsort scan --dry-run
[image] IMG_2045.jpg   (Desktop)
        Cats 0.912 │ Food 0.455 │ Cars 0.401
        → would move to Cats/
[image] IMG_3021.jpg   (Downloads)
        Food 0.482 │ Cats 0.410 │ Cars 0.330
        → no confident match → _Unsorted/
```

---

## 4. Project structure

```
smart-image-organizer/
├── README.md                 ← this file
├── Architecture.md           ← full system design
├── CLAUDE.md                 ← instructions for Claude Code
├── pyproject.toml            ← package metadata, dependencies, `imgsort` command
├── requirements.txt          ← same dependencies, for pip users
├── .gitignore
├── config/
│   └── config.example.yaml   ← example settings (sources, thresholds, model)
├── src/imgsort/              ← the application (all real logic lives here)
│   ├── cli.py                ← terminal commands
│   ├── config.py             ← load / validate settings
│   ├── sources/              ← source registry, folder watcher, scanner
│   ├── ingestion/            ← filters, duplicate detection, job queue
│   ├── model/                ← preprocessing, backbone, embedder, classifier head
│   ├── index/                ← embedding index (cache, versioned by model)
│   ├── decision/             ← scoring, fusion, thresholds, unknown detection, clustering
│   ├── actions/              ← move/copy, activity log, undo
│   ├── review/               ← interactive terminal review
│   └── training/             ← dataset builder, trainer, evaluator, model registry
├── tests/                    ← automated tests (pytest)
├── notebooks/                ← experiments, training analysis, report figures
│   ├── 01_explore_dataset.ipynb
│   ├── 02_compare_backbones.ipynb
│   ├── 03_threshold_tuning.ipynb
│   ├── 04_train_head.ipynb
│   ├── 05_finetune.ipynb
│   └── 06_evaluation.ipynb
├── data/                     ← NOT committed to Git
│   ├── library/              ← category folders (the labelled data)
│   ├── test_set/             ← held-out images with known labels
│   └── sample_sources/       ← fake "Downloads", "Desktop" for safe development
├── models/                   ← saved model versions (NOT committed)
└── reports/
    └── figures/              ← charts for the final report
```

Notebooks **import from `src/imgsort`**. They never contain logic the app depends on.

---

## 5. Requirements

**Hardware:** any modern 4-core CPU, 8 GB RAM (16 GB recommended). Development machine: laptop with an **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)**, used for embedding and all training levels. The app still runs on CPU only (slower).

**Storage:** the Python environment with CUDA PyTorch takes about **6–7 GB**. Keep **12–15 GB free during installation** (pip downloads and caches). Add space for the image library, test set and saved models.

**Software:** Python 3.10+, Git, a virtual environment (venv/conda), VS Code or PyCharm, a terminal. A **recent NVIDIA driver** is required for the GPU. A separate **CUDA Toolkit is not needed**: the CUDA build of PyTorch ships its own CUDA runtime.

**Main libraries:**

| Purpose | Library |
|---|---|
| Deep learning, pretrained models | `torch`, `torchvision` |
| Images | `Pillow` (+ `pillow-heif` for HEIC) |
| Vectors | `numpy` |
| Folder watching | `watchdog` |
| Terminal commands / output | `typer`, `rich` |
| Settings file | `PyYAML` |
| Activity log | `sqlite3` (built in) |
| Duplicates | `imagehash` |
| Level-1 head, clustering, metrics | `scikit-learn` |
| Report charts | `matplotlib` |
| Tests | `pytest` |
| Optional | `open_clip_torch` (CLIP), `faiss-cpu` (large libraries), `pyinstaller` (executable) |

**Data:** 3–10 clearly different categories. About 20+ images each for similarity sorting, 100+ each for training. A **separate test set** that includes some images from categories *not* in the library (to test unknown detection).

**Team knowledge:** Python and `pathlib`; PyTorch basics; transfer learning (backbone, head, freezing, fine-tuning); embeddings and cosine similarity; train/val/test split, accuracy, confusion matrix; command-line tool structure.

---

## 6. Setup

Run the steps in this order. Installing the CUDA build of PyTorch **before** the project makes sure pip does not pull the CPU-only build.

```bash
# 1. Check the NVIDIA driver (must list the RTX 4050)
nvidia-smi

# 2. Virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip

# 3. CUDA build of PyTorch FIRST (check pytorch.org "Get Started" for the current command)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 4. Confirm the GPU is visible: must print True and the GPU name
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 5. The project and dev tools (keeps the CUDA torch already installed)
pip install -e ".[dev]"

# 6. Settings and notebook hygiene
cp config/config.example.yaml config/config.yaml
nbstripout --install

# 7. Tests (run on CPU; no GPU needed)
pytest
```

**GPU training tips (6 GB VRAM):**
- Keep **mixed precision** on (`training.mixed_precision: true`). It roughly halves memory use and speeds up training.
- Start with `training.batch_size: 64`. If you get a CUDA out-of-memory error, halve it (32, then 16).
- Plug the laptop into power. On battery the GPU is throttled.
- Close other GPU-heavy programs (games, video editors, other notebooks) while training.
- If data loading is the bottleneck (GPU usage low), raise `training.num_workers`. On Windows, use `0` if workers cause errors.

---

## 7. Development roadmap

| Phase | Scope | Level |
|---|---|---|
| 1. Prototype | `init`, `index`, `scan --dry-run` on one source; nearest-neighbour + threshold | 0 |
| 2. Multi-source | Source registry, `watch`, filters, duplicates, move/copy, activity log, `undo` | 0 |
| 3. Unknowns & review | Margin check, `_Unsorted/`, `review`, new categories, `cluster` | 0 |
| 4. Training | Cached-embedding head training, hybrid decisions, model registry, `train --level 1`, `evaluate` | 1 |
| 5. Fine-tuning & report | `train --level 2`, compare backbones, full evaluation, figures | 2 |

---

## 8. Evaluation plan

- **Accuracy:** % of test images sorted into the correct folder
- **Confusion matrix:** which categories are mixed up
- **Unknown detection:** % of images from unseen categories correctly sent to `_Unsorted/`
- **Threshold trade-off:** correct sorts vs. wrongly sorted vs. sent to `_Unsorted/`
- **Scoring method:** best match vs. top-k vs. centroid
- **Level 0 vs. 1 vs. 2:** accuracy against training time
- **Examples per category:** 5 / 10 / 20 / 50 / …
- **Speed:** time per image on CPU (and GPU if available)

---

## 9. Decisions made

1. **Dataset:** Oxford-IIIT Pet (Cats, Dogs) and part of Food-101 (Foods) for the library and test set, plus Caltech-101 objects as unknown images. Built reproducibly (fixed seed) by `python tools/prepare_experiment.py` (`config/experiment.yaml`). The datasets are not in the repository (too large; downloaded by the tool). Results in `reports/experiment/`.
2. **Backbones:** MobileNetV3-Large (default), EfficientNet-B0 and ResNet-50 compared. CLIP ViT-B/32 is supported as an option (`model.backbone: clip_vit_b32`).
3. **Sources:** each source chooses `move` or `copy` in config. Use `copy` for folders where an app expects the file to stay (e.g. Telegram downloads).
4. **OS:** cross-platform (Linux, Windows with `setup.bat`, macOS).

---

## 10. Working with Claude Code

This repository is prepared for development with Claude Code on a local machine. Claude Code reads **[CLAUDE.md](CLAUDE.md)** automatically. It summarises the design, the rules (e.g. never touch real user folders during development), and the order of the phases. All five phases are implemented.
