"""Download TrashNet and create a stratified train/val/test split.

Only dataset-resized.zip is used. The Hugging Face repository also holds the same
photos in full resolution: load_dataset() would return both copies of each image,
which could then end up in both the training and the test sets.

Usage, from the repository root: python -m src.training.download_dataset
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from src.api.config import CLASS_NAMES
from src.api.preprocessing import InvalidImageError, load_image

REPO_ID = "garythung/trashnet"
REVISION = "94cd17ebfd6702bf62281d3c89f22ff649815b46"
ARCHIVE_NAME = "dataset-resized.zip"

DATA_DIR = Path(os.getenv("ECOSORT_DATA_DIR", "data/trashnet"))
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def download_archive() -> Path:
    # Imported here so that --archive works without this dependency.
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO_ID, ARCHIVE_NAME, repo_type="dataset", revision=REVISION))


def read_images(archive_path: Path) -> tuple[dict[str, dict[str, bytes]], int]:
    """Return {class: {file name: content}} and the number of skipped files.

    Unreadable images and exact duplicates are skipped.
    """
    images: dict[str, dict[str, bytes]] = defaultdict(dict)
    seen: set[str] = set()
    skipped = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in sorted(archive.namelist()):
            path = PurePosixPath(member)
            if (
                "__MACOSX" in path.parts
                or path.parent.name not in CLASS_NAMES
                or path.suffix.lower() not in IMAGE_SUFFIXES
            ):
                continue
            data = archive.read(member)
            digest = hashlib.sha256(data).hexdigest()
            try:
                load_image(data)
            except InvalidImageError:
                print(f"Skipped unreadable image: {member}")
                skipped += 1
                continue
            if digest in seen:
                print(f"Skipped duplicate image: {member}")
                skipped += 1
                continue
            seen.add(digest)
            images[path.parent.name][path.name] = data

    missing = [name for name in CLASS_NAMES if not images[name]]
    if missing:
        raise ValueError(f"No image found for classes: {missing}")
    return images, skipped


def split_names(
    names: list[str], val_ratio: float, test_ratio: float, rng: random.Random
) -> dict[str, list[str]]:
    """Shuffle and split the files of one class."""
    shuffled = sorted(names)
    rng.shuffle(shuffled)
    n_val = round(len(shuffled) * val_ratio)
    n_test = round(len(shuffled) * test_ratio)
    return {
        "val": shuffled[:n_val],
        "test": shuffled[n_val : n_val + n_test],
        "train": shuffled[n_val + n_test :],
    }


def prepare(archive_path: Path, output: Path, val_ratio: float, test_ratio: float, seed: int):
    images, skipped = read_images(archive_path)
    for split in SPLITS:
        shutil.rmtree(output / split, ignore_errors=True)

    rng = random.Random(seed)
    counts: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
    for class_name in CLASS_NAMES:
        files = images[class_name]
        for split, names in split_names(list(files), val_ratio, test_ratio, rng).items():
            folder = output / split / class_name
            folder.mkdir(parents=True, exist_ok=True)
            for name in names:
                (folder / name).write_bytes(files[name])
            counts[split][class_name] = len(names)

    summary = {
        "source": f"{REPO_ID}@{REVISION}/{ARCHIVE_NAME}",
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "skipped": skipped,
        "counts": counts,
    }
    # Written last: its presence means that the dataset is complete.
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    parser.add_argument("--archive", type=Path, help="local zip to use instead of downloading")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="rebuild an existing dataset")
    args = parser.parse_args()
    if min(args.val_ratio, args.test_ratio) <= 0 or args.val_ratio + args.test_ratio >= 1:
        parser.error("ratios must be positive and their sum below 1")

    summary_path = args.output / "summary.json"
    if summary_path.exists() and not args.force:
        print(f"Dataset already prepared in {args.output} (use --force to rebuild)")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary_path.unlink(missing_ok=True)
        summary = prepare(
            args.archive or download_archive(),
            args.output,
            args.val_ratio,
            args.test_ratio,
            args.seed,
        )

    print(f"{'class':<12}" + "".join(f"{split:>8}" for split in SPLITS))
    for name in CLASS_NAMES:
        print(f"{name:<12}" + "".join(f"{summary['counts'][s][name]:>8}" for s in SPLITS))
    totals = [sum(summary["counts"][split].values()) for split in SPLITS]
    print(f"{'total':<12}" + "".join(f"{total:>8}" for total in totals))


if __name__ == "__main__":
    main()
