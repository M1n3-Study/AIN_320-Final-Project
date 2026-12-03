"""Build the experiment library and test set from public datasets (development tool).

Not part of the app: it needs the internet once, to download

- Oxford-IIIT Pet  (cats and dogs; cat breeds have capitalised file names),
- Food-101         (dishes),
- Caltech-101      (everyday objects, used as "unknown" images),

into ``data/datasets/``. It then **copies** a reproducible (fixed seed),
balanced selection into

    data/experiment/library/{Cats,Dogs,Foods}/      training library
    data/experiment/test_set/{Cats,Dogs,Foods}/     labelled test images
    data/experiment/test_set/_unknown/              images from unseen categories
    data/experiment/inbox/                          new images for scan/watch demos

Images in the test set and inbox are never in the library. Downloaded files
are never modified. Run:

    python tools/prepare_experiment.py [--per-class 60] [--test-per-class 30]
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "data" / "datasets"
OUT = ROOT / "data" / "experiment"
SEED = 42

FOOD_DISHES = [
    "pizza", "hamburger", "sushi", "ramen", "fried_rice", "pho", "ice_cream",
    "caesar_salad", "dumplings", "pancakes", "steak", "spaghetti_bolognese",
]
# Caltech-101 classes with nothing cat-, dog- or food-like (dalmatian, wild_cat, pizza... excluded).
UNKNOWN_CLASSES = [
    "airplanes", "Motorbikes", "car_side", "chair", "laptop", "umbrella", "watch",
    "camera", "electric_guitar", "grand_piano", "ferry", "helicopter", "lamp",
    "scissors", "stop_sign", "pagoda", "headphone", "cellphone", "wheelchair", "anchor",
]


def download() -> None:
    from torchvision import datasets

    DATASETS.mkdir(parents=True, exist_ok=True)
    print("Oxford-IIIT Pet ...", flush=True)
    datasets.OxfordIIITPet(DATASETS, download=True)
    print("Caltech-101 ...", flush=True)
    datasets.Caltech101(DATASETS, download=True)
    print("Food-101 (large) ...", flush=True)
    datasets.Food101(DATASETS, download=True)


def pets_by_species() -> dict[str, list[Path]]:
    images = sorted((DATASETS / "oxford-iiit-pet" / "images").glob("*.jpg"))
    out: dict[str, list[Path]] = {"Cats": [], "Dogs": []}
    for p in images:
        out["Cats" if p.name[0].isupper() else "Dogs"].append(p)
    return out


def balanced(groups: dict[str, list[Path]], n: int, rng: random.Random) -> list[Path]:
    """Pick ``n`` files spread evenly over the groups (breeds / dishes / classes)."""
    pools = {k: rng.sample(v, len(v)) for k, v in sorted(groups.items()) if v}
    picked: list[Path] = []
    while len(picked) < n and any(pools.values()):
        for k in list(pools):
            if pools[k] and len(picked) < n:
                picked.append(pools[k].pop())
    return picked


def copy_all(files: list[Path], dest: Path, prefix: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        target = dest / f"{prefix}_{f.parent.name}_{f.name}"
        if not target.exists():  # never overwrite
            shutil.copy2(f, target)


def build(per_class: int, test_per_class: int, inbox_per_class: int, unknown: int) -> None:
    rng = random.Random(SEED)
    if OUT.exists() and any(OUT.rglob("*.jpg")):
        raise SystemExit(f"{OUT} already contains images; remove it first to rebuild.")

    pets = pets_by_species()
    pet_groups = {
        species: {b: [p for p in files if p.name.rsplit("_", 1)[0] == b]
                  for b in {p.name.rsplit("_", 1)[0] for p in files}}
        for species, files in pets.items()
    }
    food_root = DATASETS / "food-101" / "images"
    food_groups = {d: sorted((food_root / d).glob("*.jpg")) for d in FOOD_DISHES}

    total = per_class + test_per_class + inbox_per_class
    for category, groups in (("Cats", pet_groups["Cats"]), ("Dogs", pet_groups["Dogs"]), ("Foods", food_groups)):
        chosen = balanced(groups, total, rng)
        rng.shuffle(chosen)
        lib, test, inbox = chosen[:per_class], chosen[per_class:per_class + test_per_class], chosen[per_class + test_per_class:]
        copy_all(lib, OUT / "library" / category, category.lower())
        copy_all(test, OUT / "test_set" / category, category.lower())
        copy_all(inbox, OUT / "inbox", category.lower())
        print(f"{category}: library {len(lib)}, test {len(test)}, inbox {len(inbox)}")

    cal_root = DATASETS / "caltech101" / "101_ObjectCategories"
    cal_groups = {c: sorted((cal_root / c).glob("*.jpg")) for c in UNKNOWN_CLASSES}
    chosen = balanced(cal_groups, unknown + inbox_per_class, rng)
    copy_all(chosen[:unknown], OUT / "test_set" / "_unknown", "unknown")
    copy_all(chosen[unknown:], OUT / "inbox", "unknown")
    print(f"Unknown: test {unknown}, inbox {len(chosen) - unknown}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=60, help="library images per category")
    ap.add_argument("--test-per-class", type=int, default=30, help="test images per category")
    ap.add_argument("--inbox-per-class", type=int, default=5, help="new images per category for demos")
    ap.add_argument("--unknown", type=int, default=60, help="unknown test images")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    if not args.skip_download:
        download()
    build(args.per_class, args.test_per_class, args.inbox_per_class, args.unknown)


if __name__ == "__main__":
    main()
