#!/usr/bin/env python3
"""Download FruitNet (CC BY 4.0) and keep the five fruits used for the defect task.

The archive is about 3.2 GB. It is written under ``data/`` and is not part of
the git tree. Banana and Mixed quality are ignored. Lime is stored as lime
and used as the stand-in for lemon.

Source: Meshram & Patil, Mendeley Data, DOI 10.17632/b6fftwbr2v.3.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fruitcv.dataset import FRUITS, classify_archive_path, count_samples, list_samples

# Version 3 file identified from the dataset linkset on 2 Dec 2026.
DEFAULT_PAGE = "https://data.mendeley.com/datasets/b6fftwbr2v/3/linkset"
FALLBACK_URL = (
    "https://data.mendeley.com/public-files/datasets/b6fftwbr2v/files/"
    "532e56bf-d855-4afd-86fd-2c8c425eb32c/file_downloaded"
)
FALLBACK_BYTES = 3253463240
USER_AGENT = "fruit-grading-cv/1.0 (research reimplementation; CC BY 4.0 dataset)"


def resolve_zip_url(page: str) -> str:
    """Read the version-3 linkset and return the zip download URL."""
    request = urllib.request.Request(page, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"Linkset lookup failed ({exc}). Using the known version-3 file URL.", file=sys.stderr)
        return FALLBACK_URL
    for block in payload.get("linkset", []):
        for item in block.get("item", []):
            media = item.get("type", "")
            href = item.get("href", "")
            if "zip" in media and "/files/" in href:
                file_id = href.rstrip("/").split("/")[-1]
                return (
                    "https://data.mendeley.com/public-files/datasets/b6fftwbr2v/files/"
                    f"{file_id}/file_downloaded"
                )
    print("No zip item in the linkset. Using the known version-3 file URL.", file=sys.stderr)
    return FALLBACK_URL


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = destination.stat().st_size if destination.exists() else 0
    if existing == FALLBACK_BYTES and url == FALLBACK_URL:
        print(f"Archive already complete: {destination} ({existing} bytes)")
        return
    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"Resuming {destination.name} at {existing} bytes")
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        status = getattr(response, "status", 200)
        mode = "ab" if status == 206 else "wb"
        if status != 206 and existing > 0:
            print("Server ignored the range request. Downloading from the start.")
        total = response.headers.get("Content-Length")
        remaining = int(total) if total else None
        print(f"Downloading {url}")
        if remaining:
            print(f"  this response: {remaining / 1e9:.2f} GB")
        written = 0
        with destination.open(mode) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                if written % (64 * 1024 * 1024) < 1024 * 1024:
                    print(f"  wrote {written / 1e9:.2f} GB this session", flush=True)
    print(f"Archive size now {destination.stat().st_size} bytes")


def extract_task_images(archive: Path, root: Path) -> dict:
    """Extract apple, guava, lime, orange, and pomegranate, Good and Bad only."""
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    kept = 0
    skipped = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            mapped = classify_archive_path(info.filename)
            if mapped is None:
                skipped += 1
                continue
            fruit, quality = mapped
            filename = Path(info.filename.replace("\\", "/")).name
            target_dir = root / fruit / quality
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / filename
            if target.exists():
                target = target_dir / f"{kept}_{filename}"
            with zf.open(info) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            kept += 1
            if kept % 1000 == 0:
                print(f"  extracted {kept} images", flush=True)
    print(f"Extracted {kept} images. Ignored {skipped} other archive members.")
    samples = list_samples(root)
    return count_samples(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fruitnet"))
    parser.add_argument("--archive", type=Path, default=Path("data/FruitNetDataset.zip"))
    parser.add_argument("--url", default="")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    url = args.url or resolve_zip_url(DEFAULT_PAGE)
    if not args.skip_download:
        download(url, args.archive)
    if not args.archive.exists():
        raise SystemExit(f"Archive not found: {args.archive}")
    counts = extract_task_images(args.archive, args.data)
    print(json.dumps(counts, indent=2))
    print("FruitNet is ready. The archive and images stay in data/ and are gitignored.")
    print("Cite Meshram & Patil 2022, DOI 10.17632/b6fftwbr2v.3, CC BY 4.0.")
    missing = [fruit for fruit in FRUITS if counts[fruit]["good"] == 0 or counts[fruit]["bad"] == 0]
    if missing:
        raise SystemExit(f"Extraction did not find both classes for: {missing}")


if __name__ == "__main__":
    main()
