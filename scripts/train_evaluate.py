#!/usr/bin/env python3
"""Extract FruitNet features, compare the five classifiers, and save the demo model.

Outputs are labelled as a reimplementation on FruitNet. Thesis numbers are not
written by this script.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import joblib
import numpy as np
from tqdm import tqdm

from fruitcv import FEATURE_VERSION
from fruitcv.config import FRUITS, SEED
from fruitcv.dataset import burst_id, count_samples, list_samples
from fruitcv.experiment import (
    FEATURE_SET_ORDER,
    build_results_document,
    choose_demo_classifier,
    evaluate_feature_sets,
    evaluate_per_fruit,
    render_markdown,
    split_by_burst,
    write_json,
)
from fruitcv.features import FEATURE_NAMES
from fruitcv.pipeline import featurize_path, process_image
from fruitcv.plots import (
    save_accuracy_bars,
    save_confusion_grid,
    save_per_fruit_bars,
    save_pipeline_panel,
    save_roc,
    save_segmentation_sheet,
)

CACHE_NAME = f"features_{FEATURE_VERSION}.npz"


def extract_features(samples: list[dict], cache: Path, workers: int):
    paths = [sample["path"] for sample in samples]
    if cache.exists():
        stored = np.load(cache, allow_pickle=False)
        requested = stored["requested"].astype(str).tolist() if "requested" in stored.files else []
        if requested == paths and stored["features"].shape[1] == len(FEATURE_NAMES):
            print(f"Loaded feature cache {cache} ({len(paths)} images)")
            return (
                stored["features"].astype(np.float64),
                stored["scalar"].astype(np.float64),
                stored["labels"].astype(np.int64),
                stored["fruits"].astype(str),
                stored["paths"].astype(str),
                int(stored["failed"]),
            )
        print("Feature cache does not match this image list. Recomputing.")

    print(f"Extracting features from {len(paths)} images with {workers} threads", flush=True)
    features = []
    scalars = []
    labels = []
    fruits = []
    kept_paths = []
    failed = 0
    first_error = None
    done = 0
    # A process pool forked after OpenCV has started its own threads deadlocks.
    # The wavelet and threshold calls release the GIL, so threads are enough.
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sample, result in tqdm(
            zip(samples, pool.map(featurize_path, paths)),
            total=len(paths),
        ):
            done += 1
            if done % 2000 == 0:
                print(f"featurized {done}/{len(paths)}", flush=True)
            status = result[0]
            if status != "ok":
                failed += 1
                if first_error is None:
                    first_error = result
                continue
            _status, vector, scalar = result
            features.append(vector)
            scalars.append(scalar)
            labels.append(sample["label"])
            fruits.append(sample["fruit"])
            kept_paths.append(sample["path"])
    if failed:
        print(f"Skipped {failed} unreadable images. First error: {first_error}")
    if len(features) < 50:
        raise RuntimeError(f"Too few images featurized ({len(features)}). First error: {first_error}")
    feature_matrix = np.vstack(features).astype(np.float32)
    scalar_vector = np.asarray(scalars, dtype=np.float32)
    label_vector = np.asarray(labels, dtype=np.int64)
    fruit_vector = np.asarray(fruits)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        features=feature_matrix,
        scalar=scalar_vector,
        labels=label_vector,
        fruits=fruit_vector,
        paths=np.asarray(kept_paths),
        requested=np.asarray(paths),
        failed=np.int64(failed),
    )
    return (
        feature_matrix,
        scalar_vector.astype(np.float64),
        label_vector,
        fruit_vector,
        np.asarray(kept_paths),
        failed,
    )


def _read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_figures(samples: list[dict], figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    sheet = []
    panel = {}
    for fruit in FRUITS:
        for quality in ("good", "bad"):
            match = next(sample for sample in samples if sample["fruit"] == fruit and sample["quality"] == quality)
            processed = process_image(_read_rgb(match["path"]))
            sheet.append(
                {
                    "overlay": processed.overlay,
                    "segmentation": processed.segmentation,
                    "fruit": fruit,
                    "quality": quality,
                }
            )
            if fruit == "apple":
                panel[quality] = {
                    "preprocessed": processed.preprocessed,
                    "mask": processed.mask,
                    "overlay": processed.overlay,
                    "subbands": processed.subbands,
                }
    save_segmentation_sheet(sheet, figure_dir / "segmentation_check.png")
    if "good" in panel and "bad" in panel:
        save_pipeline_panel(panel["good"], panel["bad"], figure_dir / "pipeline_example.png")


def copy_examples(samples: list[dict], destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for fruit in FRUITS:
        for quality in ("good", "bad"):
            match = next(sample for sample in samples if sample["fruit"] == fruit and sample["quality"] == quality)
            shutil.copyfile(match["path"], destination / f"{fruit}_{quality}.jpg")
    attribution = destination / "ATTRIBUTION.md"
    attribution.write_text(
        "\n".join(
            [
                "# Example images",
                "",
                "These ten photographs are a preview of FruitNet, not the dataset.",
                "They are included so the demo and the README can show a real input.",
                "",
                "Source: Vishal Meshram and Kailas Patil, FruitNet.",
                "Article: Meshram, V., & Patil, K. (2022). Data in Brief, 40, 107686.",
                "https://doi.org/10.1016/j.dib.2021.107686",
                "Data: https://doi.org/10.17632/b6fftwbr2v.3",
                "Licence: CC BY 4.0.",
                "",
                "Lime stands in for lemon. The files are renamed `fruit_quality.jpg`.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fruitnet"))
    parser.add_argument("--cache", type=Path, default=Path("data") / CACHE_NAME)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--model", type=Path, default=Path("models/defect_classifier.joblib"))
    parser.add_argument("--examples", type=Path, default=Path("examples"))
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for a smoke run. Do not use for reported metrics.")
    args = parser.parse_args()

    samples = list_samples(args.data)
    if args.limit:
        rng = np.random.default_rng(SEED)
        rng.shuffle(samples)
        samples = samples[: args.limit]
        print(f"Smoke limit: {len(samples)} images. Do not publish these metrics.")
    counts = count_samples(samples)
    print("Counts:", counts)

    figure_dir = args.results / "figures"
    if not args.limit:
        print("Writing a segmentation contact sheet before the long training run.")
        save_figures(samples, figure_dir)
        copy_examples(samples, args.examples)

    features, scalar, labels, fruits, paths, failed = extract_features(samples, args.cache, args.workers)
    qualities = np.where(labels == 0, "good", "bad")
    groups = np.array([burst_id(path, fruit, quality) for path, fruit, quality in zip(paths, fruits, qualities)])
    train_idx, test_idx = split_by_burst(groups, fruits, labels)
    print(
        f"Split: train {len(train_idx)} images / {len(set(groups[train_idx]))} bursts; "
        f"test {len(test_idx)} images / {len(set(groups[test_idx]))} bursts"
    )

    print("Pooled comparison")
    pooled = evaluate_feature_sets(
        features, scalar, labels, train_idx, test_idx, FEATURE_SET_ORDER, groups=groups
    )
    print("Per-fruit comparison (combined features)")
    per_fruit = evaluate_per_fruit(features, labels, fruits, train_idx, test_idx, groups=groups)
    demo_name = choose_demo_classifier(pooled["combined"])
    print(f"Demo classifier: {demo_name}")

    document = build_results_document(
        counts=counts,
        pooled=pooled,
        per_fruit=per_fruit,
        demo_name=demo_name,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        n_failed=failed,
        n_train_groups=int(len(set(groups[train_idx]))),
        n_test_groups=int(len(set(groups[test_idx]))),
    )
    args.results.mkdir(parents=True, exist_ok=True)
    write_json(args.results / "fruitnet_metrics.json", document)
    (args.results / "RESULTS.md").write_text(render_markdown(document), encoding="utf-8")

    save_accuracy_bars(pooled, figure_dir / "accuracy_by_features.png")
    save_confusion_grid(pooled["combined"], figure_dir / "confusion_combined.png")
    save_roc(pooled["combined"], figure_dir / "roc_combined.png")
    save_per_fruit_bars(per_fruit, figure_dir / "accuracy_per_fruit.png")

    pipeline = pooled["combined"][demo_name]["model"]
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "classifier": demo_name,
            "feature_set": "combined",
            "feature_names": list(FEATURE_NAMES),
            "class_names": ["good", "bad"],
            "label": "reimplementation on FruitNet",
        },
        args.model,
        compress=3,
    )
    card = {
        "label": "reimplementation on FruitNet",
        "classifier": demo_name,
        "feature_set": "combined",
        "class_names": ["good", "bad"],
        "positive_class": "bad",
        "test": document["demo_model"]["test"],
        "n_train": document["protocol"]["n_train"],
        "n_test": document["protocol"]["n_test"],
        "note": "Held-out FruitNet metrics for this file. Not a thesis result.",
    }
    write_json(args.model.parent / "model_card.json", card)
    size_mb = args.model.stat().st_size / 1e6
    print(f"Saved {args.model} ({size_mb:.1f} MB)")
    print(f"Wrote {args.results / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
