---
marp: true
title: Smart Image Organizer
paginate: true
---

<!--
SLIDE.md: presentation for 2 presenters (about 15 minutes + questions).
Slides are separated by "---". Works as plain Markdown, or as a slide deck with Marp
(VS Code "Marp for VS Code" extension → Export to PDF / PPTX).
Figures are in reports/experiment/ (regenerate: imgsort -c config/experiment.yaml report --out reports/experiment
and imgsort -c config/experiment.yaml compare --out reports/experiment).

Split:
  Presenter 1 (slides 1–8):  problem, idea, where the data comes from, workflow
  Presenter 2 (slides 9–17): decisions, unknown images, training, results, demo, wrap-up
-->

# Smart Image Organizer
### Sorting images automatically with image similarity and transfer learning

`imgsort`: an offline terminal application

Presenter 1 · Presenter 2

<!-- Presenter 1 (~30 s): Greet, introduce both presenters, one sentence: "We built an app that sorts
the images piling up in Downloads and Desktop into the right folders, using a pretrained neural network,
fully offline on a laptop." -->

---

## The problem
*Presenter 1*

- Images pile up in **Downloads, Desktop, Screenshots, chat apps**
- Sorting them by hand is slow and never gets done
- Rule-based tools sort by **file name or date**, not by **what is in the picture**
- Cloud photo apps send private images to a server

**Goal:** sort images by their *content*, safely, **without internet**, on a normal laptop

<!-- Presenter 1 (~1 min): Make it relatable: "Everyone has a Downloads folder with hundreds of images."
Stress the two constraints: content-based and offline/private. -->

---

## The idea in one picture
*Presenter 1*

```
   New image                Library (your folders)
  (Downloads)         Cats/   Dogs/   Foods/   ...
       │                 │       │       │
       ▼                 ▼       ▼       ▼
  ┌──────────────── pretrained network ────────────────┐
  │        image  →  embedding (960 numbers)           │
  └────────────────────────────────────────────────────┘
       │                          │
       └──── compare: how similar? ┘
                    │
     clear winner → move to that folder
     not sure     → _Unsorted/ (you decide)
```

**Transfer learning:** we reuse a network already trained on 1.2 million images
instead of training one from scratch.

<!-- Presenter 1 (~1.5 min): Explain an embedding simply: "The network turns each image into a list
of 960 numbers that describes what it shows. Similar images get similar numbers." The library
folders ARE the categories: folder name = label. -->

---

## Where does the data come from? (1/2): in everyday use
*Presenter 1*

| Data | Source | Role |
|---|---|---|
| **New images** | Source folders: Downloads, Desktop, Screenshots, … (`imgsort sources add`) | What gets sorted |
| **Labelled examples** | **Your own library**: each folder is a category (`Cats/`, `Dogs/`, …) | What new images are compared with; training data |
| **Corrections** | Your choices in `review` / `cluster`, saved in the activity log | Most valuable labels, weighted ×2 in training |
| **Pretrained knowledge** | MobileNetV3 weights trained on **ImageNet** (1.2 M images, 1000 classes), downloaded **once** | Turns images into embeddings |

**The library *is* the dataset.** No separate labelling step. Nothing leaves the laptop.

<!-- Presenter 1 (~1.5 min): The key message: the user's own folders provide the labels. The only
download ever is the pretrained weights (once); after that the app runs fully offline. -->

---

## Where does the data come from? (2/2): for testing and evaluation
*Presenter 1*

Three **public research datasets**, downloaded once by `tools/prepare_experiment.py`:

| Dataset | What | Used as |
|---|---|---|
| **Oxford-IIIT Pet** (Univ. of Oxford) | 7,390 photos, 37 cat & dog breeds | **Cats**, **Dogs** |
| **Food-101** (ETH Zürich) | 101 dishes; we streamed 10 dishes × 100 images (468 MB instead of 5 GB) | **Foods** |
| **Caltech-101** (Caltech) | Everyday objects: planes, cars, guitars, chairs, … | **Unknown** images (no matching category) |

Fixed random seed, balanced over breeds / dishes / object types:

| Per category | Library (examples) | Test set (never seen) | Inbox (demo) |
|---|---|---|---|
| Cats / Dogs / Foods | 60 each | 30 each | 5 each |
| Unknown objects | n/a | 60 | 5 |

<!-- Presenter 1 (~1.5 min): Why public datasets: reproducible, properly labelled, and we never had to
use anyone's private photos. Test images are never in the library, so results are honest. The unknown
set tests the hard question: what happens with an image that fits no folder? -->

---

## Workflow (1/3): setup
*Presenter 1*

```
imgsort init              →  create config + library folder
imgsort sources add ~/Downloads
imgsort index             →  embed every library image ONCE, store in an index (SQLite)
imgsort status            →  categories, counts, model, sources
```

- Index stores: **embedding + category + path + model version**
- **Incremental:** only new or changed images are embedded again
- The **library can never be a source** (prevents sorting loops)

<!-- Presenter 1 (~1 min): Indexing 180 images takes seconds on the GPU. Model version matters: embeddings
from different networks are never compared. -->

---

## Workflow (2/3): sorting a new image
*Presenter 1*

```
source folder ─► filters ─► duplicate check ─► preprocess ─► embedding
 (scan / watch)  hidden,     exact (SHA-256)    resize,        (pretrained
                 .part,      near (perceptual   crop,           network)
                 icons       hash)              normalise          │
                                                                   ▼
             activity log ◄── move / copy ◄── decision ◄── compare with
             (undoable)       (never           engine       each category
                               overwrite)                   (similarity)
```

- `scan`: one pass · `watch`: keeps running and sorts files as they arrive
- After a confident sort the new embedding **joins the index**, so categories improve without retraining

<!-- Presenter 1 (~1.5 min): Walk the pipeline left to right. Filters skip half-downloaded files and icons.
Duplicates are left where they are. Every action is logged so it can be undone. -->

---

## Workflow (3/3): safety first
*Presenter 1*

- **First scan is a dry run**: shows what *would* happen, moves nothing
- **Never deletes or overwrites**: a clash becomes `photo (1).jpg`
- **Everything is undoable**: `imgsort undo 20` puts files back where they came from
- **Copy mode** for apps that expect files to stay (e.g. chat downloads)
- **Never creates a category on its own**: always asks the user

*Hand-over to Presenter 2: "So how does it decide where an image goes?"*

<!-- Presenter 1 (~45 s): These rules matter because the app touches real user files. Then hand over. -->

---

## How the decision is made
*Presenter 2*

For each category: a **similarity score** (cosine similarity to the category centre)

| Situation | Decision |
|---|---|
| Best score ≥ **0.40** and clear lead (margin ≥ 0.10) over 2nd | **Auto-sort** into that folder |
| Between **0.25** and 0.40, or categories too close | **Uncertain** → `_Unsorted/` |
| Best score < **0.25** | **Unknown** → `_Unsorted/` |

Example output:
```
foods_pork_chop_2931040.jpg   Foods 0.763 │ Dogs 0.162 │ Cats 0.150   → Foods/
```

<!-- Presenter 2 (~1.5 min): Read the example line: the app always shows the top-3 scores, so the user can
see why. Thresholds were chosen from score distributions (next slides). Categories with fewer than 3 images
are never auto-sorted into. -->

---

## Images that fit no category
*Presenter 2*

**Detected** when: similarity is low, the top two categories are too close, or the classifier is unsure

**Handled** by:
1. `_Unsorted/` folder: nothing is forced into a wrong folder
2. `imgsort review`: go through them, pick a category, **create a new one**, or skip
3. `imgsort cluster`: groups similar unsorted images and **proposes new categories**
   (e.g. 5 guitar photos → "create category *Guitars*?")

New categories work **immediately** (similarity), before any retraining.

<!-- Presenter 2 (~1.5 min): This is the "open-set" problem: real users download things we never planned
for. Our answer: detect, park in _Unsorted, let the user decide, learn from it. -->

---

## Transfer learning: three levels
*Presenter 2*

| Level | What is trained | Time on our laptop (RTX 4050) |
|---|---|---|
| **0 · Feature extraction** | Nothing: pretrained network + similarity | Works from day one |
| **1 · New head** | Small classifier on the **saved embeddings** | **~2 seconds** |
| **2 · Fine-tuning** | Top 2 network blocks + head, with augmentation | **~15 seconds** (mixed precision) |

- Level 1 and 2 are **combined** with similarity: `w × similarity + (1 − w) × classifier`
- Data split by file-path hash: **70 % train / 15 % validation / 15 % test**, stable as the library grows
- **A new model is only used if it beats the current one on the test set**

<!-- Presenter 2 (~1.5 min): Level 1 is cheap because the network's output is already cached. Level 2 actually
changes the network, so the index is rebuilt. Promotion rule = safety: training can never make things worse. -->

---

## Results: sorting accuracy
*Presenter 2*

On **90 test images never seen before** (30 cats, 30 dogs, 30 foods):

| | Auto-sorted correctly | Auto-sorted **wrong** | Sent to `_Unsorted/` |
|---|---|---|---|
| Level 0 (similarity) | 84 | **0** | 6 |
| Level 2 (fine-tuned) | 86 | **0** | 4 |

On **60 unknown images** (planes, cars, guitars, …): **100 %** kept out of all categories

![h:250](reports/experiment/confusion_test_set.png)

<!-- Presenter 2 (~1.5 min): Zero wrong sorts is the number that matters most: a wrong move is worse than
asking. Level 2 was a bit better (fewer images to _Unsorted) but tied on accuracy, so the promotion rule
kept Level 0: the conservative rule worked as designed. -->

---

## Results: why the thresholds work
*Presenter 2*

![h:330](reports/experiment/score_distributions.png)

- Lowest score of a **known** image: **0.364** · highest score of an **unknown** image: **0.304**
- The two groups **never overlap**; both thresholds sit in the gap

<!-- Presenter 2 (~1 min): Grey = unknown images, green = known. Stricter thresholds only send more good images
to _Unsorted without catching more unknowns (0.35/0.50 → 23 unsorted instead of 6). -->

---

## Results: which pretrained network?
*Presenter 2*

![h:280](reports/experiment/backbones.png)

| Network | Accuracy (test) | Unknown separation (AUC) | Speed |
|---|---|---|---|
| **MobileNetV3** (chosen) | 100 % | **1.00** | fast |
| EfficientNet-B0 | 98.9 % | 0.92 | fast |
| ResNet-50 | 98.9 % | 1.00 | ~25 % slower |

<!-- Presenter 2 (~1 min): AUC 1.0 = a threshold exists that separates known from unknown perfectly.
MobileNetV3 is small, fast and the best overall, so it stays the default. -->

---

## Live demo
*Presenter 2*

```bash
imgsort -c config/experiment.yaml status
imgsort -c config/experiment.yaml scan --dry-run   # preview: top-3 scores per image
imgsort -c config/experiment.yaml scan --apply     # copy into the library
imgsort -c config/experiment.yaml review           # decide on _Unsorted/
imgsort -c config/experiment.yaml undo 20          # everything back
imgsort -c config/experiment.yaml train --level 2  # fine-tune on the GPU (~15 s)
```

<!-- Presenter 2 (~2–3 min): Run in a terminal with a large font. Prepared beforehand: activate .venv,
run `undo` if a previous scan was applied, so the demo starts clean. If the demo fails, show the
screenshots / figures instead. Backup plan: the dry-run output is enough to show the idea. -->

---

## Engineering & quality
*Presenter 2*

- **Python** · PyTorch + torchvision · SQLite · typer + rich (terminal UI) · scikit-learn
- Layered design: sources → ingestion → intelligence → actions, with a **separate terminal interface**
- **248 automated tests**, no GPU needed (fake embedder)
- Runs **fully offline**; Windows / macOS / Linux code; GPU optional (CPU works, slower)
- Notebooks for experiments only; all logic lives in the tested package

<!-- Presenter 2 (~45 s): Keep short; mention that every phase was committed and tested. -->

---

## Summary
*Presenter 1 + Presenter 2*

- Sorts images by **what they show**, offline, using **transfer learning**
- **Data:** your own folders as labels + ImageNet-pretrained network; evaluated on **Oxford Pets, Food-101, Caltech-101**
- **Safe:** dry run, undo, never overwrites, unsure images go to `_Unsorted/`
- **Results:** 0 wrong auto-sorts, 100 % of unknown images caught
- **Learns:** from corrections, new categories, and Level 1 / 2 training

**Future work:** harder categories (e.g. similar dog breeds), CLIP backbone, desktop GUI, installer

### Thank you! Questions?

<!-- Both (~1 min): Presenter 1 says the first two bullets, Presenter 2 the rest. -->

---

## Backup: likely questions

| Question | Short answer |
|---|---|
| Why not train a network from scratch? | Needs huge data and time; transfer learning works with ~60 images per category |
| Why did training not help much? | Cats / dogs / food are easy to separate; Level 0 was already 100 %. Training matters for similar categories |
| What if it sorts something wrong? | `undo`; corrections in `review` are learned and weighted ×2 |
| Does it send my photos anywhere? | No, fully offline. Only the network weights are downloaded once |
| How fast is it? | ~150 images/s embedding on the laptop GPU; Level 1 training ~2 s, Level 2 ~15 s |
| What about duplicates? | Exact (SHA-256) and resized copies (perceptual hash) are detected and left in place |
| Where do thresholds come from? | Score distributions on test images (notebook 03, `imgsort report`) |

<!-- Not presented: keep open for Q&A. -->
