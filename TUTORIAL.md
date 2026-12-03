# Tutorial: Using the Smart Image Organizer (`imgsort`)

This guide takes you from a fresh install to images being sorted automatically. Commands are shown for **Windows**. On macOS / Linux, the commands are the same once the virtual environment is active (`source .venv/bin/activate`).

---

## 1. How it works (in one minute)

- Your **library** is a folder with one sub-folder per **category** (`Cats/`, `Receipts/`, `Screenshots/`, …). The folder name is the label.
- **Sources** are folders where new images arrive (e.g. `Downloads`, `Desktop`).
- `imgsort` compares each new image with the images already in your library (image similarity) and:
  - **auto-sorts** it into a category when it is confident,
  - puts it in **`_Unsorted/`** (inside the library) when it is unsure or the image fits no category.
- Nothing is ever deleted or overwritten. Every move is logged and can be undone.

---

## 2. Install (once)

From the project folder, run:

```bat
setup.bat
```

It creates `.venv`, installs PyTorch (GPU build if an NVIDIA driver is found, CPU otherwise) and the app, and creates `config\config.yaml`. Use `setup.bat cpu` to force the CPU version.

Then, **every time you open a new terminal**:

```bat
.venv\Scripts\activate
```

Check that it works:

```bat
imgsort --version
imgsort --help
```

---

## 3. Build your library

The app can only sort into categories that already exist. Create them yourself:

```
data\library\
├── Cats\          ← put 10–20 example cat photos here
├── Receipts\      ← 10–20 example receipts
├── Screenshots\   ← 10–20 example screenshots
└── Memes\         ← ...
```

Tips:
- **3–10 clearly different categories** work best.
- At least **3 images** per category are needed before it is used for auto-sorting (`decision.min_category_size`). **10–20+** gives much better results.
- Supported files: `.jpg .jpeg .png .webp .bmp .gif .tif .tiff .heic .heif`. Images smaller than 64 px are ignored (icons).

To use a different library folder, change `library:` in `config\config.yaml`, or run:

```bat
imgsort init --library "D:\Pictures\Sorted"
```

`init` checks the settings, creates `_Unsorted\` inside the library and lists the categories it finds.

---

## 4. Index the library

```bat
imgsort index
```

This computes an "embedding" (a numeric fingerprint) for every library image and caches it. The **first run downloads the pretrained model weights once** (needs internet). After that, everything runs offline.

Run `imgsort index` again whenever you add images to the library by hand. It only processes new or changed images. `imgsort index --rebuild` redoes everything.

Check the state at any time:

```bat
imgsort status
```

---

## 5. Choose your source folders

By default, the sources are the test folders `data\sample_sources\Downloads` and `data\sample_sources\Desktop`. **Start with these**: copy a few test images into them and try the steps below before using your real folders.

When you are ready to use your real Downloads folder:

```bat
imgsort sources add "~/Downloads" --action copy
imgsort sources list
```

- `--action copy` leaves the original in Downloads (safest for a first try). Switch to `move` later (remove and re-add the source with `--action move`, or edit `config\config.yaml`).
- `--recursive` also includes sub-folders.
- `imgsort sources disable <path>` / `enable <path>` pauses a source; `remove <path>` forgets it (files are not touched).

> The library folder can never be a source. The app refuses it.

---

## 6. Sort images

### Option A: one-time scan

**Shortcut:** `imgsort sort` runs `index` and then `scan` in one step, so images you added to the library by hand are used right away. It takes the same options as `scan` (`--dry-run`, `--apply`, a FOLDER, `--move`).

```bat
imgsort scan
```

**The very first scan is always a dry run.** It shows what it *would* do and moves nothing. Read the output:

```
photo_123.jpg   Cats 0.86 | Memes 0.52 | Receipts 0.31   → Cats
IMG_0042.png    Receipts 0.61 | Screenshots 0.58 | ...   → _Unsorted (uncertain)
```

Each line shows the top-3 categories with their similarity scores and the decision. A summary table follows.

If it looks good, run it for real:

```bat
imgsort scan --apply
```

(From the second scan on, `imgsort scan` applies by default. Use `--dry-run` to preview again.)

Scan any other folder once (e.g. a USB stick) without adding it as a source. It **copies** by default:

```bat
imgsort scan "E:\DCIM"
imgsort scan "E:\DCIM" --move
```

### Option B: keep watching (automatic)

```bat
imgsort watch
```

It keeps running and sorts every new image as soon as it lands in a source folder (it waits until the download has finished). Stop it with **Ctrl+C**.

- `imgsort watch --backlog` also sorts the images that were already in the folders.
- Like `scan`, it does a dry run if no scan has been run yet. Use `--apply` to skip that.

**Duplicates** (same image, or a resized / re-compressed copy of one already in the library) are left in place and listed in the output.

---

## 7. Undo mistakes

```bat
imgsort undo            # reverse the last move
imgsort undo 20         # reverse the last 20 moves
imgsort undo 20 --dry-run   # only show what would be undone
```

Files go back exactly where they came from.

---

## 8. Handle `_Unsorted/`

### Review one by one

```bat
imgsort review
```

For each image you see the best-guess categories:

```
[1/12] IMG_0042.png
  from C:\Users\you\Downloads · uncertain
  1. Receipts      0.612
  2. Screenshots   0.583
  3. Memes         0.401
  [1-3] choose  [n] new category  [s] skip  [o] open image  [q] quit  (or type a category name)
```

- `1`–`3`: move to that category
- type a category name: move there
- `n`: create a **new category** (asks for a name)
- `o`: open the image to look at it
- `s`: skip, `q`: quit

Your choices are added to the index immediately, so the app gets better right away. They also count extra in training.

### Let the app suggest new categories

```bat
imgsort cluster
```

It groups similar images in `_Unsorted/` and shows each group. Type a name to create that category (or an existing name to add to it), `o` to open the images, or Enter to skip. Nothing is created without your confirmation.

### Tidy categories

```bat
imgsort category rename Memes Funny
imgsort category merge Screenshot Screenshots
```

---

## 9. Train a smarter model (optional)

Level 0 (similarity only) works out of the box. Once you have **10+ images per category** you can train:

```bat
imgsort train              # Level 1: small classifier on cached embeddings (seconds)
imgsort train --level 2    # Level 2: fine-tune part of the model (minutes on a GPU)
```

The new model is only activated if it beats the current one on the held-out test images (`--force` activates it anyway). After Level 2, the index is rebuilt automatically for the new model.

```bat
imgsort models list        # see all trained models
imgsort models use v2      # switch to a model
imgsort models use level0  # go back to similarity only
```

On Windows, if training stops with data-loading errors, set `training.num_workers: 0` in `config\config.yaml`.

---

## 10. Measure accuracy (for the report)

Put labelled test images in `data\test_set\<Category>\`, and images from categories that are **not** in your library in `data\test_set\_unknown\`. Then:

```bat
imgsort evaluate                 # accuracy, confusion matrix, unknown detection
imgsort compare                  # compare backbones (mobilenet, efficientnet, resnet)
imgsort report --out reports     # write figures + metrics.json
```

---

## 11. Tuning settings

All settings live in `config\config.yaml`. The most useful ones:

| Setting | Default | Effect |
|---|---|---|
| `decision.high_threshold` | 0.75 | Raise → fewer auto-sorts, fewer mistakes |
| `decision.low_threshold` | 0.55 | Below this an image is treated as "unknown" |
| `decision.min_margin` | 0.05 | How far the best category must lead the 2nd |
| `decision.scoring` | best_match | `best_match`, `top_k` or `centroid` |
| `decision.min_category_size` | 3 | Smaller categories are not used for auto-sorting |
| `model.backbone` | mobilenet_v3_large | Changing it requires `imgsort index --rebuild` |
| `model.device` | auto | `auto`, `cpu`, `cuda`, `mps` |

Too many images going to `_Unsorted/`? Add more examples to your categories (and `imgsort index`), or lower `high_threshold` a little. Too many wrong sorts? Raise it.

Global options work with any command: `-v` (more detail), `-q` (quiet), `-c path\to\other.yaml` (another config).

---

## 12. Quick reference

| I want to… | Command |
|---|---|
| See what's set up | `imgsort status` |
| Add new library images to the index | `imgsort index` |
| **Everything in one step** (index new library images, then sort) | `imgsort sort` (preview: `imgsort sort --dry-run`) |
| Preview sorting | `imgsort scan --dry-run` |
| Sort now | `imgsort scan --apply` |
| Sort automatically | `imgsort watch` |
| Undo | `imgsort undo [N]` |
| Sort `_Unsorted/` by hand | `imgsort review` |
| Find new categories | `imgsort cluster` |
| Add / list sources | `imgsort sources add <path>` / `imgsort sources list` |
| Train | `imgsort train [--level 2]` |
| Help for any command | `imgsort <command> --help` |

---

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `imgsort` is not recognized | Activate the environment: `.venv\Scripts\activate` |
| "No categories" / nothing gets sorted | Add sub-folders with example images to the library, then `imgsort index` |
| Everything goes to `_Unsorted/` | Categories need more examples (≥ 3, ideally 10–20+), or lower `decision.high_threshold` |
| Scan did nothing | The first scan is a dry run. Run `imgsort scan --apply` |
| First `index` fails offline | It needs internet once to download the model weights |
| CUDA out of memory while training | Halve `training.batch_size` (64 → 32 → 16) |
| Training data-loading errors on Windows | `training.num_workers: 0` |
