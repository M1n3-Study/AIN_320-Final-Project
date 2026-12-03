# Architecture — Smart Image Organizer with Transfer Learning

> Companion document to [README.md](README.md).
> **Status:** design complete, implementation not started.

The system is a **terminal application** that:

1. **Collects** new images from several source folders (Downloads, Desktop, Screenshots, messaging apps, USB drives, …).
2. **Understands** each image with a neural network built by **transfer learning**.
3. **Decides** which category folder it belongs to, using **image similarity** and, once trained, a **classifier**. It also detects images that belong to **no existing category**.
4. **Moves or copies** the image, and **learns** from the user's corrections and new categories.

---

## 1. Transfer learning: the core concept

### 1.1 What it is

Training an image model from scratch needs millions of images and a lot of GPU time. **Transfer learning** reuses a model already trained on a large dataset (e.g. ImageNet: 1.2M images, 1000 classes) and adapts it to our task.

```
Early layers   →  edges, colours, textures        (useful for ANY image task)
Middle layers  →  shapes, patterns, parts         (mostly reusable)
Late layers    →  object-level features           (partly reusable)
Final layer    →  1000 ImageNet classes           (NOT useful for us → replaced)
```

We keep the reusable layers (the **backbone**) and add our own task-specific parts (the **heads**).

### 1.2 Structure of the model

```mermaid
flowchart LR
    IMG[Input image<br/>224×224 RGB] --> BB

    subgraph BB[Backbone — pretrained, reused]
        direction LR
        L1[Early conv layers<br/>edges / colours] --> L2[Middle layers<br/>shapes / parts] --> L3[Late layers<br/>objects]
    end

    BB --> FV[Feature vector<br/>e.g. 1280 or 2048 numbers]

    FV --> EH[Embedding head<br/>normalisation / projection]
    FV --> CH[Classification head<br/>one output per category]

    EH --> EMB[Embedding<br/>→ SIMILARITY]
    CH --> PROB[Class probabilities<br/>→ CLASSIFICATION]
```

- **Backbone:** pretrained CNN (MobileNetV3, EfficientNet-B0, ResNet-50) or CLIP's image encoder.
- **Embedding head:** produces a normalised vector. Similar images point in similar directions.
- **Classification head:** one output per user category. It only exists after training (Level 1+).

### 1.3 The three levels of transfer learning

| Level | What is trained | Cost on a CPU laptop | When |
|---|---|---|---|
| **0. Feature extraction** | Nothing | Embed library once: minutes | Day one |
| **1. New head** (backbone frozen) | Classification head only, on **cached embeddings** | **Seconds to a few minutes** | ~50+ images per category |
| **2. Fine-tuning** (top layers unfrozen) | Head + last backbone blocks, small learning rate | Tens of minutes to ~1 hour on CPU; **~5–20 minutes on the local RTX 4050** | After Level 1; promoted only if it beats Level 1 |

The system **works at Level 0** from the start and **improves to Level 1 and 2** as the library grows.

### 1.4 Keeping training cost low (local training)

The money cost of local training is negligible: free software, free pretrained weights, a few cents of electricity. The real cost is **time**, and most of it can be avoided:

1. **Cached-embedding training (Level 1).** The frozen backbone always gives the same output for the same image. So every library image is embedded **once** (needed for similarity anyway), and the head is trained on those vectors instead of on images. Training a small classifier (a linear layer, or logistic regression) on a few thousand vectors takes **seconds** on a CPU.
2. **Small backbone:** MobileNetV3 or EfficientNet-B0 are several times faster than ResNet-50.
3. **Smaller input size** (e.g. 160×160) for experiments.
4. **Few epochs + early stopping:** transfer learning usually converges within 5–10 epochs.
5. **Partial unfreezing:** for Level 2, unfreeze only the last one or two blocks.
6. **Curated data:** a few hundred varied images per category beat thousands of near-duplicates.
7. **Local GPU first:** all levels, including Level 2, run on the laptop's RTX 4050 (section 3.7). Colab / Kaggle is only a fallback if the local GPU is unavailable; the model file is then brought back. Sorting always stays local.
8. **Mixed precision** on the GPU roughly halves memory use and speeds up training.

Training **from scratch is out of scope**.

---

## 2. High-level architecture

```mermaid
flowchart TB
    subgraph SRC[1 · Source Layer]
        S1[Downloads]
        S2[Desktop]
        S3[Screenshots]
        S4[Messaging apps]
        S5[Cloud-sync folders]
        S6[USB / SD card]
    end

    subgraph ING[2 · Ingestion Layer]
        W[Folder Watcher<br/>real-time events]
        SC[Scanner<br/>on-demand / backlog]
        F[Filter & Validator<br/>type · size · complete · excluded]
        D[Duplicate Detector]
        Q[(Job Queue)]
    end

    subgraph AI[3 · Intelligence Layer]
        P[Preprocessor<br/>resize · normalise]
        M[Transfer-learning Model<br/>backbone + heads]
        IDX[(Embedding Index<br/>versioned by model)]
        DE[Decision Engine<br/>similarity + classifier<br/>threshold + margin]
        UNK[Unknown Handler<br/>open-set · clustering]
    end

    subgraph ACT[4 · Action Layer]
        A[File Mover / Copier]
        LOG[(Activity Log<br/>undo history)]
    end

    subgraph LIB[Image Library]
        C1[Cats/]
        C2[Cars/]
        C3[Food/]
        CU[_Unsorted/]
    end

    subgraph TRN[5 · Training Pipeline — offline]
        DS[Dataset Builder]
        TR[Trainer<br/>Level 1 / Level 2]
        EV[Evaluator]
        REG[(Model Registry)]
    end

    CLI[6 · Terminal Interface<br/>scan · watch · review · cluster · undo · train · evaluate]
    CFG[(Configuration)]

    SRC --> W & SC
    W & SC --> F --> D --> Q --> P --> M --> DE
    IDX --> DE
    DE -->|confident| A
    DE -->|uncertain / unknown| UNK --> A
    A --> LIB
    A --> LOG
    A -->|new example| IDX

    CLI -->|review / new category| UNK
    CLI -->|undo| LOG
    LIB --> DS --> TR --> EV --> REG
    REG -->|promote model| M
    REG -->|rebuild| IDX
    CFG -.-> SRC & F & DE & A
```

| # | Layer | Responsibility |
|---|---|---|
| 1 | **Source** | Configurable list of folders where images arrive |
| 2 | **Ingestion** | Detect, validate, de-duplicate and queue new images |
| 3 | **Intelligence** | Preprocess, embed, score, decide, detect unknowns |
| 4 | **Action** | Move/copy files, log everything, support undo |
| 5 | **Training** (offline) | Build dataset from library, train Level 1/2, evaluate, version models |
| 6 | **Terminal interface** | All user interaction through commands |

---

## 3. Components in detail

### 3.1 Source layer

A **Source Registry** stores the list of source folders, each with its own settings:

| Setting | Example | Purpose |
|---|---|---|
| Path | `~/Downloads`, `~/Desktop`, `~/Downloads/Telegram Desktop` | Where to look |
| Mode | `watch` / `scan` | Continuous vs. on demand |
| Recursive | `true` / `false` | Include sub-folders |
| Action | `move` / `copy` | Copy when another app expects the file to stay |
| Enabled | `true` / `false` | Temporarily disable |

Typical sources: browser downloads, Desktop, Screenshots, Pictures / camera imports, messaging-app save folders (Telegram, WhatsApp, LINE), cloud-sync folders (OneDrive, Google Drive, Dropbox, iCloud), removable drives, and the export folders of image editors or scanners.

Rules:
- The **library folder is always excluded**, so files are never re-sorted in a loop.
- Hidden, system, application-data and cache folders are excluded by default.
- **Removable drives** are only scanned on demand, never watched.
- **Cloud online-only placeholders** are skipped unless the user allows downloading them.
- Whole-disk scanning is not the default. It is slow and picks up icons and application images.
- On first start the user chooses whether to sort the **existing backlog** or only new images.

### 3.2 Ingestion layer

| Component | Role |
|---|---|
| **Folder Watcher** | OS file events (created / renamed) for all `watch` sources |
| **Scanner** | One-time walk: backlog, removable drives, `scan FOLDER` |
| **Filter & Validator** | Image extensions only (jpg, png, webp, heic, …). Ignore tiny images (icons), temporary download files (`.crdownload`, `.part`) and corrupt files. Wait until the file size is stable |
| **Duplicate Detector** | Exact duplicates by file hash. Near-duplicates by perceptual hash or very high embedding similarity |
| **Job Queue** | Buffers bursts (e.g. 300 phone photos) so the laptop stays responsive |

### 3.3 Intelligence layer

**Preprocessor.** RGB, fixed size, the same normalisation as the backbone's original training. The **identical preprocessing** must be used for library images, new images and training data.

**Transfer-learning model.** Outputs an embedding, plus class probabilities after Level 1+. Uses CUDA / Apple Silicon if available, otherwise CPU.

**Embedding Index.**
- Embedding, category, file path and **model version** for every library image.
- Incremental: only new or changed images are embedded.
- In-memory comparison for thousands of images. Vector index (FAISS) for 100k+.

**Decision Engine.**

*Signal A: similarity (always available).* Cosine similarity to every library image. Category score options:
- **best single match** (nearest neighbour, the original project idea),
- **mean of top-k matches** (robust to one odd example),
- **similarity to category centroid** (fastest).

*Signal B: classifier (Level 1+).* Probability per category.

*Fusion:*
```
final_score(c) = w × similarity_score(c) + (1 − w) × classifier_probability(c)
```
`w = 1.0` means similarity only (Level 0). `w` is tuned on the validation set. Categories created after the last training run are scored by **similarity only**.

*Confidence levels:*

| Condition | Decision |
|---|---|
| Best score ≥ high threshold **and** margin to 2nd category ≥ minimum margin | **Auto-sort** |
| Between thresholds, or small margin | **Uncertain**: `_Unsorted/` with top-3 suggestions |
| Best score < low threshold | **Unknown**: `_Unsorted/`, candidate for a new category (section 5) |

### 3.4 Action layer

| Component | Role |
|---|---|
| **File Mover / Copier** | Move or copy per source setting. Resolve name clashes (`photo (1).jpg`). Never delete or overwrite |
| **Activity Log** | For every action: original path, destination, scores, decision, model version, time. Used for `undo`, `status` and evaluation |

After a confident sort or a user confirmation, the image's embedding is **added to the index**, so categories gain examples without retraining.

### 3.5 Training pipeline (offline)

```mermaid
flowchart LR
    LIB[(Library folders<br/>= labelled data)] --> DB[Dataset Builder<br/>train / val / test split<br/>class balance check]
    LOG[(User corrections<br/>from Activity Log)] --> DB
    DB --> L1[Level 1<br/>train head on<br/>cached embeddings]
    DB --> AUG[Augmentation<br/>flip · crop · colour] --> L2[Level 2 optional<br/>unfreeze top blocks<br/>small learning rate]
    L1 --> EV[Evaluator<br/>accuracy · confusion matrix<br/>unknown detection]
    L2 --> EV
    EV -->|better than current| REG[(Model Registry)]
    EV -->|worse| KEEP[Keep current model]
    REG --> REIDX[Rebuild index<br/>if backbone changed]
```

- **The library is the dataset.** Folder name = label.
- **User corrections are the most valuable labels.** They are weighted higher.
- A new model is **promoted only if it beats the current one** on the test set.
- **Class imbalance** is handled with balanced sampling or class weights.
- **Level 1 does not change the backbone**, so the index stays valid. **Level 2 changes the backbone**, so the index must be rebuilt.

**Training settings** (`training:` in `config.yaml`):

| Setting | Default | Notes |
|---|---|---|
| `batch_size` | 64 | Fits 6 GB VRAM with mixed precision at 224×224. Halve it on a CUDA out-of-memory error |
| `epochs` | 10 | Maximum passes over the data |
| `early_stopping_patience` | 3 | Stop when validation accuracy has not improved for this many epochs |
| `mixed_precision` | true | Automatic mixed precision on CUDA. Ignored on CPU |
| `unfreeze_blocks` | 2 | Level 2: number of top backbone blocks to unfreeze |
| `lr_head` / `lr_backbone` | 1e-3 / 1e-4 | The unfrozen backbone uses a smaller learning rate than the head |
| `num_workers` | 4 | Data-loading worker processes. Use 0 on Windows if workers cause errors |

### 3.6 Configuration and storage

| Store | Contents | Location |
|---|---|---|
| **Configuration** | Library path, sources, thresholds, margin, scoring method, `w`, backbone | `config.yaml` |
| **Embedding Index** | Vectors + category + path + model version | Library folder (hidden file) or app data folder |
| **Activity Log** | Decisions, moves, corrections, undo history | SQLite database |
| **Model Registry** | Model versions, date, dataset size, test results | `models/` |
| **Image Library** | Category folders: the user-visible result | User-chosen folder |

### 3.7 Runtime environment

| Item | Choice |
|---|---|
| Machine | Development laptop with an **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** |
| Where things run | The app (index, scan, watch, review) **and all training levels (0, 1, 2)** run locally |
| Device selection | `model.device: auto` picks CUDA → MPS → CPU. Everything still works on CPU, only slower |
| PyTorch build | CUDA build of PyTorch, installed before the project. Needs a recent NVIDIA driver; no separate CUDA Toolkit |
| Fallback | Colab / Kaggle only if the local GPU is unavailable. The trained model file is copied back into `models/` |
| Tests | Never require a GPU. They use fake embedders and run on CPU |

---

## 4. Main data flows

### 4.1 Sorting a new image

```mermaid
sequenceDiagram
    participant OS as Source folder
    participant W as Watcher / Scanner
    participant F as Filter + Dedup
    participant M as Model
    participant I as Embedding Index
    participant D as Decision Engine
    participant A as Mover
    participant L as Activity Log

    OS->>W: new file (e.g. photo.jpg on Desktop)
    W->>F: candidate
    F->>F: image? complete? not excluded? not duplicate?
    F->>M: valid image
    M->>D: embedding (+ class probabilities)
    I->>D: library embeddings per category
    D->>D: scores → fusion → threshold + margin
    alt confident
        D->>A: move/copy to Cats/
        A->>I: add embedding to Cats
    else uncertain or unknown
        D->>A: move/copy to _Unsorted/ + suggestions
    end
    A->>L: record paths, scores, decision, model version
```

### 4.2 User correction (`review`)

1. User sees an image from `_Unsorted/` with its top-3 suggestions.
2. User picks a category, creates a new one, or skips.
3. File is moved. The index is updated immediately.
4. The correction is logged and weighted higher in the next training run.

### 4.3 Retraining (`train`)

1. `status` suggests retraining when, for example, 20% more images, 50+ corrections or a new category exist since the last training.
2. Pipeline runs (section 3.5) → evaluated → promoted if better.
3. If the backbone changed (Level 2): the index is rebuilt.

---

## 5. Handling images that match no existing label (open-set)

A classifier always picks one of the labels it knows. Even a guitar photo becomes "Cats" or "Cars", sometimes with high confidence. The system therefore separates **detecting** unknowns from **handling** them.

### 5.1 Detection

An image is treated as **unknown** if any of these holds:
- **Low similarity:** the best library match is below the low threshold. This is the most reliable signal, because nothing in the library looks like it.
- **Small margin:** the top two categories are nearly tied.
- **Uncertain classifier** (Level 1+): low top probability, or probabilities spread over many classes.

### 5.2 Handling: options from simple to smart

| Option | Description | Role in project |
|---|---|---|
| **A. `_Unsorted/`** | Never force a bad match. Keep the image with its top suggestions | Baseline (Phase 3) |
| **B. Interactive review** | `imgsort review`: choose a category, **create a new one** by typing a name, skip, or open the image. **Creating the folder creates the label** | Core (Phase 3) |
| **C. Clustering** | `imgsort cluster` groups similar images in `_Unsorted/` (e.g. 15 guitar photos) and proposes each group as one new category. The user names a group once | "Smart" feature (Phase 3) |
| **D. Name suggestion** | With CLIP, compare the image to a list of candidate words offline and suggest a name ("Guitars?"). The user confirms | Optional extra |

Example review session:

```
[image] IMG_3021.jpg      (no confident match)
  1. Food     0.48
  2. Cats     0.41
  3. Cars     0.33
  [1-3] choose   [n] new category   [s] skip   [o] open image
> n
  New category name: Guitars
  ✓ Created Guitars/ and moved IMG_3021.jpg
```

Example clustering:

```
$ imgsort cluster
Found 3 possible new categories in _Unsorted/:
  Group 1: 15 images (IMG_3021.jpg, IMG_3022.jpg, ...)
  Group 2:  6 images
  Group 3:  4 images
Name group 1 (Enter = skip): Guitars
✓ Created Guitars/ with 15 images
```

### 5.3 Effect of a new label on the system

| Part | Effect |
|---|---|
| Similarity sorting | Works **immediately**. The new folder joins the index |
| Classifier head | Does not know the new label. The decision engine uses **similarity only** for it until retraining |
| Retraining | `status` reports "N new categories since last training". Level 1 retraining takes seconds |

### 5.4 Rules

- **Never create a category without user confirmation.**
- **Minimum size:** a category is used for automatic sorting only once it has at least 3–5 images.
- **Optional `Other/` category** for images that will never fit, so `_Unsorted/` does not grow forever.
- **Rename and merge** must be supported (e.g. `Guitar` and `Guitars`).
- **Evaluation:** the test set includes images from unseen categories, to measure how often the system correctly answers "unknown".

---

## 6. Model lifecycle and versioning

```
v0  Pretrained backbone only          → similarity only (w = 1.0)
v1  + classification head (Level 1)   → hybrid decisions
v2  + fine-tuned top layers (Level 2) → better embeddings and classifier
v3+ retrained with new data, corrections, new categories
```

**Rule:** embeddings from different backbone versions must never be compared. A backbone change (Level 2, or switching e.g. ResNet → CLIP) always triggers a **full index rebuild**. For a few thousand images this takes minutes.

---

## 7. Terminal application design

### 7.1 Separation of engine and interface

```
 Terminal commands (cli.py)      ← thin: parse arguments, print results
          │
          ▼
 Core engine (imgsort package)   ← all logic, no printing, no input()
          │
   model · index · decisions · file actions · log · training
```

- The engine has **no terminal-specific code**, so it can be tested, used from notebooks, and given a GUI later.
- The CLI only parses arguments, calls the engine, and formats output (tables, colours, progress bars).

### 7.2 Commands

| Command | Engine functions used |
|---|---|
| `init` | Config creation, library validation |
| `sources add / remove / list` | Source registry |
| `index` | Embedder, index store |
| `scan [FOLDER] [--dry-run]` | Scanner → ingestion → decision → actions |
| `watch [--dry-run]` | Watcher → queue → same pipeline, long-running |
| `review` | Unknown handler, actions, index update |
| `cluster` | Clustering of `_Unsorted/` embeddings, category creation |
| `undo [N]` | Activity log, actions |
| `train [--level 1\|2]` | Dataset builder, trainer, evaluator, registry |
| `evaluate` | Evaluator on the test set |
| `status` | Config, index, registry, log summary |

### 7.3 Terminal conventions

- **Dry-run first:** the first `scan` after `init` defaults to dry-run.
- **Readable output:** per-image line with top-3 scores and the decision. Summary table at the end (sorted / unsorted / skipped / errors).
- **Progress bars** for `index`, `scan` and `train`.
- **Exit codes:** `0` success, non-zero on errors (usable in scripts).
- **`--verbose` / `--quiet`** options. A log file is written for `watch`.
- **Ctrl+C** stops `watch` cleanly, finishing the current file first.

---

## 8. Code structure

### 8.1 Repository layout and layer mapping

| Folder | Architecture layer |
|---|---|
| `src/imgsort/sources/` | 1 · Source layer (registry, watcher, scanner) |
| `src/imgsort/ingestion/` | 2 · Ingestion (filters, duplicates, queue) |
| `src/imgsort/model/` | 3 · Model (preprocess, backbone, embedder, classifier head) |
| `src/imgsort/index/` | 3 · Embedding index |
| `src/imgsort/decision/` | 3 · Decision engine, unknown detection, clustering |
| `src/imgsort/actions/` | 4 · Mover / copier, activity log, undo |
| `src/imgsort/review/` | 6 · Interactive review logic |
| `src/imgsort/training/` | 5 · Dataset, trainer, evaluator, registry |
| `src/imgsort/cli.py` | 6 · Terminal commands |
| `src/imgsort/config.py` | Configuration |
| `tests/` | Automated tests per module |
| `notebooks/` | Experiments and report figures |
| `data/` | Library, test set, sample sources (not in Git) |
| `models/` | Model registry (not in Git) |
| `reports/experiment/` | Report charts and metrics (`imgsort report`, `imgsort compare`) |

### 8.2 Notebooks vs. Python files

| | `.py` package (`src/imgsort`) | Notebooks (`notebooks/`) |
|---|---|---|
| Purpose | The application | Experiments, analysis, report figures |
| Contains | All logic the app depends on | Calls into `imgsort`, plots, notes |
| Tested | Yes (pytest) | No |
| Git | Normal code review | Outputs cleared before commit |

Workflow: try an idea in a notebook, move the working logic into `src/imgsort`, then import it back. Notebooks are numbered and focused. "Restart & run all" before trusting a result.

Planned notebooks:

| Notebook | Purpose |
|---|---|
| `01_explore_dataset` | Categories, counts, sample images, class balance |
| `02_compare_backbones` | MobileNet vs. EfficientNet vs. ResNet vs. CLIP: speed and similarity quality |
| `03_threshold_tuning` | Score distributions (correct / wrong / unknown), choose thresholds and margin |
| `04_train_head` | Level 1 on cached embeddings |
| `05_finetune` | Level 2, locally or on Colab / Kaggle |
| `06_evaluation` | Final metrics, confusion matrix, unknown detection, figures for the report |

---

## 9. Non-functional requirements

| Area | Requirement |
|---|---|
| Performance | About 1 s or less per image on CPU. `watch` must not noticeably slow the laptop |
| Privacy | Fully offline. No image or embedding leaves the device |
| Safety | Never delete or overwrite. Every action logged and undoable. Dry-run available |
| Reliability | Persist queue, index and log across restarts. Skip unreadable files without crashing |
| Portability | One OS first. Paths and file watching abstracted for Windows / macOS / Linux later |
| Scalability | Tens of thousands of library images. FAISS beyond that |
| Testability | Engine fully testable without a terminal and without real user folders |

---

## 10. Technology choices

| Concern | Choice | Alternatives |
|---|---|---|
| Language | Python 3.10+ | — |
| Deep learning | PyTorch + torchvision | TensorFlow / Keras |
| Backbone (default) | MobileNetV3 or EfficientNet-B0 (decide in notebook 02) | ResNet-50, CLIP ViT |
| Level-1 head | Linear layer or logistic regression on cached embeddings | Small MLP |
| Clustering | scikit-learn (e.g. agglomerative / DBSCAN on cosine distance) | HDBSCAN |
| File watching | `watchdog` | Polling |
| CLI | `typer` + `rich` | `click`, `argparse` |
| Config | YAML | TOML |
| Log / undo | SQLite (built in) | JSON lines |
| Duplicates | File hash + `imagehash` | Embedding similarity only |
| Tests | `pytest` | — |
| Packaging (optional) | `pyinstaller` | — |

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Image sorted into the wrong folder | Threshold + margin, `_Unsorted/`, `review`, `undo`, dry-run |
| Classifier confidently wrong on unknown images | Similarity-based unknown detection, test set with unseen categories |
| One bad example attracts wrong matches | Top-k / centroid scoring. User can remove examples |
| Re-sorting loop | Library always excluded from sources |
| Moving files another app needs | Per-source `copy` mode |
| Partial / locked downloads | Stable-size check, ignore temp extensions, retry |
| Cloud placeholders triggering downloads | Skip unless allowed |
| Messy auto-created categories | Never create without confirmation. Minimum size. Rename / merge |
| Class imbalance | Balanced sampling / class weights |
| New model worse | Evaluate before promotion. Keep old versions |
| Mixing embeddings of different versions | Index stores model version. Rebuild on backbone change |
| Damaging real user folders during development | Develop only against `data/sample_sources/` |
| GPU out of memory (6 GB VRAM) | Mixed precision, smaller batch size, fewer unfrozen blocks |
| Training too slow locally | Cached-embedding Level 1. Level 2 on the local GPU with mixed precision. Colab / Kaggle as fallback |

---

## 12. Development phases

| Phase | Scope | Commands delivered | Level |
|---|---|---|---|
| **1. Prototype** | Config, embedder, index, nearest-neighbour + threshold, one source | `init`, `index`, `scan --dry-run`, `status` | 0 |
| **2. Multi-source & safety** | Source registry, watcher, filters, duplicates, move/copy, activity log | `sources`, `scan`, `watch`, `undo` | 0 |
| **3. Unknowns & review** | Margin, `_Unsorted/`, interactive review, new categories, clustering | `review`, `cluster` | 0 |
| **4. Training** | Dataset builder, cached-embedding head, hybrid fusion, registry, evaluator | `train --level 1`, `evaluate` | 1 |
| **5. Fine-tuning & report** | Level 2, backbone comparison, full evaluation, figures | `train --level 2` | 2 |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **Transfer learning** | Reusing a model trained on a large dataset and adapting it to a new task |
| **Backbone** | Pretrained part of the network that extracts features |
| **Head** | Small task-specific layer on top of the backbone |
| **Freezing** | Not updating a layer's weights during training |
| **Fine-tuning** | Training some backbone layers with a small learning rate |
| **Embedding** | Vector of numbers representing an image's content |
| **Cached embeddings** | Embeddings computed once and stored, reused for similarity and Level-1 training |
| **Cosine similarity** | How similar two embeddings are (1.0 = same direction) |
| **Nearest neighbour** | The single most similar library image |
| **Centroid** | Average embedding of a category |
| **Threshold / margin** | Minimum score, and minimum lead over the 2nd category, for an automatic decision |
| **Open-set recognition** | Recognising that an input belongs to none of the known classes |
| **Clustering** | Grouping similar items without labels, used to propose new categories |
| **Zero-shot (CLIP)** | Matching an image to text labels the model was never explicitly trained on |
| **Data augmentation** | Random flips, crops and colour changes during training |
| **Model registry** | Storage of model versions and their evaluation results |
| **Dry-run** | Showing decisions without changing any files |
