"""FruitNet Good/Bad layout used by this reimplementation.

Expected tree, produced by ``scripts/download_fruitnet.py``::

    data/fruitnet/apple/good/*.jpg
    data/fruitnet/apple/bad/*.jpg
    ...

Banana and the Mixed-quality folders are not part of the defect task.
Lime is kept under ``lime`` and reported as the lemon stand-in.
"""

from __future__ import annotations

import re
from pathlib import Path

from fruitcv.config import FRUITS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Clock time written into FruitNet filenames, with or without an underscore.
_CLOCK = re.compile(r"(20\d{6})[_]?(\d{6})")
# Camera counters such as IMG_8297.JPG, used when no clock time is present.
_COUNTER = re.compile(r"IMG_(\d+)", re.IGNORECASE)


def burst_id(path: str, fruit: str, quality: str) -> str:
    """Group near-duplicate frames of the same capture.

    FruitNet filenames are phone bursts: several files share a clock minute,
    or a run of ``IMG_####`` counters. Holding out images at random puts those
    frames on both sides of the split. This id keeps a burst together.
    """
    name = Path(path).name
    clock = _CLOCK.search(name)
    if clock is not None:
        minute = clock.group(1) + clock.group(2)[:4]
        return f"{fruit}|{quality}|{minute}"
    counter = _COUNTER.search(name)
    if counter is not None:
        bucket = int(counter.group(1)) // 8
        return f"{fruit}|{quality}|seq{bucket}"
    return f"{fruit}|{quality}|{name}"

_FRUIT_KEYS = (
    ("pomegranate", "pomegranate"),
    ("orange", "orange"),
    ("guava", "guava"),
    ("apple", "apple"),
    ("lemon", "lime"),
    ("lime", "lime"),
)


def classify_archive_path(name: str) -> tuple[str, str] | None:
    """Map a FruitNet archive member to ``(fruit, quality)``.

    Mixed-quality images and banana are skipped. The class folder name is
    what decides, so a "Good Quality" parent does not override an
    ``Apple_Bad`` directory.
    """
    normalized = name.replace("\\", "/")
    if normalized.endswith("/"):
        return None
    suffix = Path(normalized).suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        return None
    parts = [part.lower() for part in normalized.split("/") if part]
    if any("mixed" in part or "banana" in part for part in parts):
        return None
    fruit = None
    quality = None
    # Walk directories from the archive root toward the file so a class
    # folder such as Apple_Bad wins over a parent named "Good Quality_Fruits".
    for part in parts[:-1]:
        for key, canonical in _FRUIT_KEYS:
            if key in part:
                fruit = canonical
                break
        if any(token in part for token in ("bad", "rotten", "defect")):
            quality = "bad"
        elif any(token in part for token in ("good", "fresh")):
            quality = "good"
    if fruit is None or quality is None:
        return None
    return fruit, quality


def list_samples(root: Path) -> list[dict]:
    """Return one record per image: path, fruit, quality, label."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"No FruitNet directory at {root}. Run scripts/download_fruitnet.py first."
        )
    samples: list[dict] = []
    missing: list[str] = []
    for fruit in FRUITS:
        for quality, label in (("good", 0), ("bad", 1)):
            folder = root / fruit / quality
            if not folder.is_dir():
                missing.append(str(folder))
                continue
            paths = sorted(
                path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
            )
            if not paths:
                missing.append(str(folder))
            for path in paths:
                samples.append(
                    {
                        "path": str(path.resolve()),
                        "fruit": fruit,
                        "quality": quality,
                        "label": label,
                    }
                )
    if missing:
        raise FileNotFoundError(
            "FruitNet is incomplete. Missing or empty folders:\n" + "\n".join(missing)
        )
    return samples


def count_samples(samples: list[dict]) -> dict:
    """Nested counts ``{fruit: {good: n, bad: n}}`` plus a total."""
    counts: dict = {fruit: {"good": 0, "bad": 0} for fruit in FRUITS}
    for sample in samples:
        counts[sample["fruit"]][sample["quality"]] += 1
    counts["total"] = {
        "good": sum(counts[fruit]["good"] for fruit in FRUITS),
        "bad": sum(counts[fruit]["bad"] for fruit in FRUITS),
        "images": len(samples),
    }
    return counts
