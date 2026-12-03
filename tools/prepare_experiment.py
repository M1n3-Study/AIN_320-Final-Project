"""Build the experiment library and test set from public datasets (development tool).

Not part of the app: it needs the internet once, to download

- Oxford-IIIT Pet  (cats and dogs; cat breeds have capitalised file names),
- Food-101         (dishes; streamed, only the first few dishes are kept,
                    so the 5 GB archive need not be downloaded in full),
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
    python tools/prepare_experiment.py --download pets,caltech   # only some downloads
    python tools/prepare_experiment.py --download food --no-build
"""

from __future__ import annotations

import argparse
import random
import shutil
import tarfile
import urllib.request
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


FOOD_URL = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
FOOD_PARTIAL = DATASETS / "food-101-partial" / "images"


def stream_food101(n_dishes: int = 10, per_dish: int = 100, max_bytes: int = 1_500_000_000) -> None:
    """Stream the Food-101 archive and keep ``per_dish`` images of the first ``n_dishes`` dishes.

    Stops as soon as enough dishes are complete (or after ``max_bytes``), so
    only part of the 5 GB archive is downloaded. Members are written by hand
    (dish folder + base name, .jpg only): nothing from the archive decides
    where files go.
    """
    counts: dict[str, int] = {}
    with urllib.request.urlopen(FOOD_URL, timeout=60) as resp:
        counted = _CountingReader(resp)
        with tarfile.open(fileobj=counted, mode="r|gz") as tar:
            for member in tar:
                parts = member.name.split("/")
                if not member.isfile() or len(parts) != 4 or parts[1] != "images" or not parts[3].endswith(".jpg"):
                    continue
                dish, name = parts[2], parts[3]
                if not dish.replace("_", "").isalnum() or counts.get(dish, 0) >= per_dish:
                    continue
                if dish not in counts and len(counts) >= n_dishes:
                    continue
                data = tar.extractfile(member)
                if data is None:
                    continue
                out = FOOD_PARTIAL / dish / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data.read())
                counts[dish] = counts.get(dish, 0) + 1
                if len(counts) >= n_dishes and all(n >= per_dish for n in counts.values()):
                    break
                if counted.bytes > max_bytes:
                    print(f"Stopped at the {max_bytes // 10**6} MB cap", flush=True)
                    break
    print(f"Food-101: {sum(counts.values())} images from {len(counts)} dishes, "
          f"{counted.bytes // 10**6} MB downloaded", flush=True)


class _CountingReader:
    def __init__(self, raw) -> None:
        self.raw, self.bytes = raw, 0

    def read(self, n: int = -1) -> bytes:
        chunk = self.raw.read(n)
        self.bytes += len(chunk)
        return chunk


def download(which: set[str]) -> None:
    from torchvision import datasets

    DATASETS.mkdir(parents=True, exist_ok=True)
    if "pets" in which:
        print("Oxford-IIIT Pet ...", flush=True)
        datasets.OxfordIIITPet(DATASETS, download=True)
    if "caltech" in which:
        print("Caltech-101 ...", flush=True)
        datasets.Caltech101(DATASETS, download=True)
    if "food" in which:
        print("Food-101 (partial, streamed) ...", flush=True)
        stream_food101()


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
    full = DATASETS / "food-101" / "images"
    if full.is_dir():
        food_groups = {d: sorted((full / d).glob("*.jpg")) for d in FOOD_DISHES}
    else:  # partial download: whichever dishes came first in the archive
        food_groups = {d.name: sorted(d.glob("*.jpg")) for d in sorted(FOOD_PARTIAL.iterdir()) if d.is_dir()}

    total = per_class + test_per_class + inbox_per_class
    for category, groups in (("Cats", pet_groups["Cats"]), ("Dogs", pet_groups["Dogs"]), ("Foods", food_groups)):
        chosen = balanced(groups, total, rng)
        rng.shuffle(chosen)
        lib, test, inbox = chosen[:per_class], chosen[per_class:per_class + test_per_class], chosen[per_class + test_per_class:]
        copy_all(lib, OUT / "library" / category, category.lower())
        copy_all(test, OUT / "test_set" / category, category.lower())
        copy_all(inbox, OUT / "inbox", category.lower())
        print(f"{category}: library {len(lib)}, test {len(test)}, inbox {len(inbox)}")

    build_unknown(unknown, inbox_per_class)


def build_unknown(unknown: int, inbox_per_class: int) -> None:
    """Add Caltech-101 images as unknown test images and inbox images (can run later)."""
    rng = random.Random(SEED + 1)
    cal_root = DATASETS / "caltech101" / "101_ObjectCategories"
    if not cal_root.is_dir():
        print("Caltech-101 not available yet: skipped unknown images "
              "(run again later with --download '' --unknown-only)")
        return
    if (OUT / "test_set" / "_unknown").is_dir():
        raise SystemExit("Unknown images already added.")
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
    ap.add_argument("--download", default="pets,caltech,food",
                    help="comma-separated: pets, caltech, food (empty: no downloads)")
    ap.add_argument("--no-build", action="store_true", help="only download")
    ap.add_argument("--unknown-only", action="store_true", help="only add the Caltech unknown images")
    args = ap.parse_args()
    download({w.strip() for w in args.download.split(",") if w.strip()})
    if args.unknown_only:
        build_unknown(args.unknown, args.inbox_per_class)
    elif not args.no_build:
        build(args.per_class, args.test_per_class, args.inbox_per_class, args.unknown)


if __name__ == "__main__":
    main()
