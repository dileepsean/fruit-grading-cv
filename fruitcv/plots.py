"""Figures for the FruitNet reimplementation. Every title says so."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fruitcv.config import CLASSIFIER_NAMES, FRUIT_DISPLAY

TITLE = "Reimplementation on FruitNet"


def _percent(value: float) -> float:
    return 100.0 * float(value)


def save_accuracy_bars(pooled: dict, path: Path) -> None:
    """Grouped bars: held-out accuracy by classifier, one group per feature set."""
    feature_sets = list(pooled.keys())
    x = np.arange(len(feature_sets))
    width = 0.15
    colors = {
        "SVM": "#1f4e79",
        "KNN": "#5b8fa8",
        "RF": "#2f6f4e",
        "DT": "#c47b2b",
        "ANN": "#8c3a3a",
    }
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for index, name in enumerate(CLASSIFIER_NAMES):
        heights = [_percent(pooled[feature][name]["test"]["accuracy"]) for feature in feature_sets]
        ax.bar(x + (index - 2) * width, heights, width, label=name, color=colors[name])
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_xticks(x, [_pretty_feature(name) for name in feature_sets], rotation=12)
    ax.set_ylim(0, 100)
    ax.set_title(f"{TITLE}: held-out accuracy by feature set")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_confusion_grid(pooled_combined: dict, path: Path) -> None:
    """One confusion matrix per classifier for the combined feature set."""
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.2))
    for ax, name in zip(axes, CLASSIFIER_NAMES):
        matrix = np.array(pooled_combined[name]["test"]["confusion_matrix"], dtype=float)
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], ["Good", "Defect"])
        ax.set_yticks([0, 1], ["Good", "Defect"])
        ax.set_xlabel("Predicted")
        ax.set_title(name)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f"{int(matrix[row, col])}", ha="center", va="center", color="black")
    axes[0].set_ylabel("True")
    fig.suptitle(f"{TITLE}: combined features, held-out confusion matrices", y=1.05)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_roc(pooled_combined: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for name in CLASSIFIER_NAMES:
        roc = pooled_combined[name].get("roc") or {}
        fpr = roc.get("fpr") or []
        tpr = roc.get("tpr") or []
        auc = roc.get("auc")
        if not fpr:
            continue
        label = name if auc is None else f"{name} (AUC {auc:.3f})"
        ax.plot(fpr, tpr, label=label, linewidth=1.8)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (defect)")
    ax.set_title(f"{TITLE}: ROC, combined features")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_per_fruit_bars(per_fruit: dict, path: Path) -> None:
    fruits = list(per_fruit.keys())
    x = np.arange(len(fruits))
    width = 0.15
    colors = {
        "SVM": "#1f4e79",
        "KNN": "#5b8fa8",
        "RF": "#2f6f4e",
        "DT": "#c47b2b",
        "ANN": "#8c3a3a",
    }
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for index, name in enumerate(CLASSIFIER_NAMES):
        heights = [_percent(per_fruit[fruit][name]["test"]["accuracy"]) for fruit in fruits]
        ax.bar(x + (index - 2) * width, heights, width, label=name, color=colors[name])
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_xticks(x, [FRUIT_DISPLAY[fruit] for fruit in fruits], rotation=12)
    ax.set_ylim(0, 100)
    ax.set_title(f"{TITLE}: per-fruit models, combined features")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_pipeline_panel(good: dict, bad: dict, path: Path) -> None:
    """Two example images: preprocessed, mask, overlay, and the four db1 bands."""
    fig, axes = plt.subplots(2, 7, figsize=(14, 4.6))
    for row, (title, item) in enumerate((("Good", good), ("Defect", bad))):
        images = [
            ("Preprocessed", item["preprocessed"]),
            ("Otsu mask", item["mask"]),
            ("Contour", item["overlay"]),
            ("db1 A", item["subbands"]["A"]),
            ("db1 H", item["subbands"]["H"]),
            ("db1 V", item["subbands"]["V"]),
            ("db1 D", item["subbands"]["D"]),
        ]
        for col, (label, image) in enumerate(images):
            ax = axes[row, col]
            if image.ndim == 2:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(image)
            ax.set_title(label if row == 0 else "", fontsize=9)
            ax.axis("off")
        axes[row, 0].set_ylabel(title, fontsize=10)
    fig.suptitle(f"{TITLE}: preprocessing, segmentation, db1 sub-bands", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_segmentation_sheet(items: list[dict], path: Path) -> None:
    """Contact sheet of mask overlays used to check Otsu on FruitNet."""
    columns = 4
    rows = int(np.ceil(len(items) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.1 * rows))
    axes = np.atleast_2d(axes)
    for index, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if index >= len(items):
            continue
        item = items[index]
        ax.imshow(item["overlay"])
        info = item["segmentation"]
        ax.set_title(
            f"{item['fruit']} {item['quality']}\n{info['rule']}  {info['coverage']:.0%}",
            fontsize=8,
        )
    fig.suptitle(f"{TITLE}: segmentation check", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _pretty_feature(name: str) -> str:
    return {
        "appendix_scalar": "Appendix scalar",
        "db1": "db1 energy+var",
        "sym4": "sym4 energy+var",
        "colour": "Colour",
        "combined": "Combined",
    }.get(name, name)
