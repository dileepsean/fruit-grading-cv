"""Train, cross-validate, and score the five classifiers on cached features.

The split is a stratified 80/20 hold-out on the joint key (fruit, quality),
seed 42. Five-fold stratified cross-validation runs on the training portion
only. Reported test metrics come from a model refit on that training portion
and scored once on the hold-out. Nothing here is a thesis accuracy.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pywt
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from fruitcv import __version__, FEATURE_VERSION
from fruitcv.config import (
    CLASSIFIER_NAMES,
    CLASS_NAMES,
    CV_FOLDS,
    FRUIT_DISPLAY,
    FRUITS,
    IMAGE_SIZE,
    KNN_K,
    MEDIAN_KSIZE,
    MLP_HIDDEN,
    RF_TREES,
    SEED,
    SVM_C,
    SVM_KERNEL,
    TEST_SIZE,
)
from fruitcv.features import FEATURE_NAMES, FEATURE_SLICES
from fruitcv.metrics import binary_metrics, mean_std, roc_metrics
from fruitcv.modeling import fit_classifier, positive_scores

FEATURE_SET_ORDER = ("appendix_scalar", "db1", "sym4", "colour", "combined")
FEATURE_SET_NOTES = {
    "appendix_scalar": "One number: mean of the sym4 level-2 vertical-detail energies. This is the FG.txt / FR.txt feature the appendix SVM script stored.",
    "db1": "Single-level db1 (Haar) energy and variance of A, H, V, D. Thesis prose, family taken from dwt2(...,'db1').",
    "sym4": "Level-2 sym4 energy and variance of A2, H2, V2, D2, H1, V1, D1. Family and depth taken from wavedec2(...,2,'sym4').",
    "colour": "Mean and standard deviation of colour on the segmented fruit. Not a feature vector in the thesis; added for this reimplementation.",
    "combined": "db1 + sym4 + colour + foreground fraction. Primary feature set for the demo model.",
}


def feature_matrix(feature_set: str, features: np.ndarray, appendix_scalar: np.ndarray) -> np.ndarray:
    if feature_set == "appendix_scalar":
        return np.asarray(appendix_scalar, dtype=np.float64).reshape(-1, 1)
    if feature_set not in FEATURE_SLICES:
        raise KeyError(feature_set)
    return np.asarray(features[:, FEATURE_SLICES[feature_set]], dtype=np.float64)


def split_by_burst(
    groups: np.ndarray,
    fruits: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out 20% of bursts. Every frame of a burst stays on one side."""
    order: list[str] = []
    seen: set[str] = set()
    for group in groups:
        if group not in seen:
            seen.add(str(group))
            order.append(str(group))
    first_index = {}
    for index, group in enumerate(groups):
        first_index.setdefault(str(group), index)
    strata = np.array(
        [f"{fruits[first_index[group]]}_{int(labels[first_index[group]])}" for group in order]
    )
    train_groups, test_groups = train_test_split(
        np.array(order),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=strata,
    )
    train_set = set(train_groups.tolist())
    test_set = set(test_groups.tolist())
    train_idx = np.array([i for i, group in enumerate(groups) if str(group) in train_set])
    test_idx = np.array([i for i, group in enumerate(groups) if str(group) in test_set])
    return train_idx, test_idx


def _fold_splits(x_train, y_train, groups_train):
    minimum_class = int(np.min(np.bincount(y_train.astype(int), minlength=2)))
    if minimum_class < CV_FOLDS:
        return []
    if groups_train is not None:
        unique_groups = len(set(groups_train.tolist()))
        if unique_groups < CV_FOLDS:
            return []
        folder = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
        try:
            return list(folder.split(x_train, y_train, groups_train))
        except ValueError:
            return []
    folder = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    return list(folder.split(x_train, y_train))


def _evaluate_once(name: str, x_train, y_train, x_test, y_test, groups_train=None) -> dict:
    fold_rows = []
    for train_fold, test_fold in _fold_splits(x_train, y_train, groups_train):
        model = fit_classifier(name, x_train[train_fold], y_train[train_fold])
        predicted = model.predict(x_train[test_fold])
        fold_rows.append(binary_metrics(y_train[test_fold], predicted))
    model = fit_classifier(name, x_train, y_train)
    predicted = model.predict(x_test)
    scores = positive_scores(model, x_test)
    test_metrics = binary_metrics(y_test, predicted)
    roc = roc_metrics(y_test, scores)
    test_metrics["auc"] = roc["auc"]
    return {
        "cv": mean_std(fold_rows) if fold_rows else None,
        "test": test_metrics,
        "roc": roc,
        "model": model,
    }


def evaluate_feature_sets(
    features: np.ndarray,
    appendix_scalar: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    feature_sets: tuple[str, ...] = FEATURE_SET_ORDER,
    groups: np.ndarray | None = None,
) -> dict:
    """Cross-validate and test every classifier on each feature set."""
    report = {}
    for feature_set in feature_sets:
        matrix = feature_matrix(feature_set, features, appendix_scalar)
        x_train, x_test = matrix[train_idx], matrix[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
        groups_train = None if groups is None else groups[train_idx]
        report[feature_set] = {}
        for name in CLASSIFIER_NAMES:
            fitted = _evaluate_once(name, x_train, y_train, x_test, y_test, groups_train)
            report[feature_set][name] = fitted
            print(
                f"  {feature_set:16} {name:4}  "
                f"test acc {100 * fitted['test']['accuracy']:.1f}%  "
                f"F1 {100 * fitted['test']['f1']:.1f}%  "
                f"AUC {fitted['test']['auc']}",
                flush=True,
            )
    return report


def evaluate_per_fruit(
    features: np.ndarray,
    labels: np.ndarray,
    fruits: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray | None = None,
) -> dict:
    """A separate combined-feature model for each fruit, on the global split."""
    matrix = feature_matrix("combined", features, np.zeros(len(labels)))
    report = {}
    for fruit in FRUITS:
        fruit_train = train_idx[fruits[train_idx] == fruit]
        fruit_test = test_idx[fruits[test_idx] == fruit]
        groups_train = None if groups is None else groups[fruit_train]
        report[fruit] = {}
        for name in CLASSIFIER_NAMES:
            fitted = _evaluate_once(
                name,
                matrix[fruit_train],
                labels[fruit_train],
                matrix[fruit_test],
                labels[fruit_test],
                groups_train,
            )
            report[fruit][name] = fitted
        best = max(CLASSIFIER_NAMES, key=lambda name: report[fruit][name]["test"]["accuracy"])
        print(
            f"  per-fruit {fruit:12} best {best}  "
            f"acc {100 * report[fruit][best]['test']['accuracy']:.1f}%",
            flush=True,
        )
    return report


def choose_demo_classifier(pooled_combined: dict) -> str:
    """Highest held-out accuracy, then F1, then a fixed name order."""
    def sort_key(name: str):
        test = pooled_combined[name]["test"]
        return (test["accuracy"], test["f1"], -CLASSIFIER_NAMES.index(name))

    return max(CLASSIFIER_NAMES, key=sort_key)


def public_record(fitted: dict, *, keep_curve: bool = True) -> dict:
    """Drop the live estimator and keep metrics."""
    roc = fitted["roc"]
    curve = {"auc": roc.get("auc")}
    if keep_curve:
        curve["fpr"] = roc.get("fpr")
        curve["tpr"] = roc.get("tpr")
    return {
        "cv": fitted["cv"],
        "test": fitted["test"],
        "roc": curve,
    }


def build_results_document(
    *,
    counts: dict,
    pooled: dict,
    per_fruit: dict,
    demo_name: str,
    n_train: int,
    n_test: int,
    n_failed: int,
    n_train_groups: int = 0,
    n_test_groups: int = 0,
) -> dict:
    return {
        "label": "reimplementation on FruitNet",
        "warning": "These metrics were measured on FruitNet. They are not the thesis or CJAST accuracies.",
        "software_version": __version__,
        "feature_version": FEATURE_VERSION,
        "libraries": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "PyWavelets": pywt.__version__,
        },
        "dataset": {
            "name": "FruitNet",
            "citation": "Meshram, V., & Patil, K. (2022). Data in Brief, 40, 107686.",
            "doi_article": "10.1016/j.dib.2021.107686",
            "doi_data": "10.17632/b6fftwbr2v.3",
            "licence": "CC BY 4.0",
            "fruits": list(FRUITS),
            "lime_note": "Lime is used as the stand-in for the thesis lemon class. Banana and Mixed quality are excluded.",
            "counts": counts,
            "images_skipped": n_failed,
        },
        "task": {
            "name": "defect",
            "classes": list(CLASS_NAMES),
            "positive_class": "bad",
            "sensitivity": "recall of bad / defect",
            "specificity": "recall of good",
            "f1": "F1 of the bad / defect class",
            "mature_vs_immature": "Not evaluated. FruitNet has no mature/immature labels, and that task was not invented.",
        },
        "protocol": {
            "split": (
                "20% of capture bursts held out, stratified by fruit and quality, "
                f"seed {SEED}. A burst is one clock-minute of frames, or eight consecutive "
                "IMG_#### frames when the filename has no clock time. Frames from the same "
                "burst stay on one side of the split."
            ),
            "n_train": n_train,
            "n_test": n_test,
            "n_train_groups": n_train_groups,
            "n_test_groups": n_test_groups,
            "cross_validation": (
                f"{CV_FOLDS}-fold stratified group CV on the training bursts only"
            ),
            "image_size": IMAGE_SIZE,
            "median_ksize": MEDIAN_KSIZE,
            "svm": {"kernel": SVM_KERNEL, "C": SVM_C, "class_weight": "balanced"},
            "knn": {"k": KNN_K, "metric": "euclidean"},
            "random_forest": {"n_estimators": RF_TREES, "class_weight": "balanced_subsample"},
            "decision_tree": {"class_weight": "balanced", "max_depth": None},
            "ann": {"hidden_layer_sizes": list(MLP_HIDDEN), "activation": "relu", "solver": "adam"},
            "feature_sets": FEATURE_SET_NOTES,
        },
        "pooled": {
            feature_set: {
                name: public_record(pooled[feature_set][name], keep_curve=False)
                for name in CLASSIFIER_NAMES
            }
            for feature_set in pooled
        },
        "per_fruit_combined": {
            fruit: {
                name: public_record(per_fruit[fruit][name], keep_curve=False)
                for name in CLASSIFIER_NAMES
            }
            for fruit in per_fruit
        },
        "demo_model": {
            "classifier": demo_name,
            "feature_set": "combined",
            "trained_on": "training split only",
            "test": pooled["combined"][demo_name]["test"],
        },
    }


def render_markdown(document: dict) -> str:
    """Standalone results page. It does not quote thesis accuracies."""
    lines = [
        "# Reimplementation on FruitNet",
        "",
        "These figures were produced by `scripts/train_evaluate.py` on the public FruitNet dataset (Meshram & Patil, 2022, *Data in Brief* 40:107686, CC BY 4.0, DOI 10.17632/b6fftwbr2v.3).",
        "They are **not** the accuracies reported in the ANGRAU thesis or in the CJAST 2021 paper. Those are quoted only in `docs/original_thesis_results.md`.",
        "",
        "Positive class: **bad / defect**. Sensitivity is recall of defect. Specificity is recall of good. F1 is the defect-class F1.",
        "Lime is the stand-in for lemon. Banana and Mixed quality were not used. Mature versus immature was not run: FruitNet has no such labels.",
        "",
        f"Split: {document['protocol']['split']}",
        f"Train images: {document['protocol']['n_train']} "
        f"({document['protocol'].get('n_train_groups', '—')} bursts). "
        f"Test images: {document['protocol']['n_test']} "
        f"({document['protocol'].get('n_test_groups', '—')} bursts).",
        f"Cross-validation: {document['protocol']['cross_validation']}.",
        "",
        "## How many images",
        "",
        "| Fruit | Good | Bad |",
        "|---|---:|---:|",
    ]
    counts = document["dataset"]["counts"]
    for fruit in FRUITS:
        lines.append(
            f"| {FRUIT_DISPLAY[fruit]} | {counts[fruit]['good']} | {counts[fruit]['bad']} |"
        )
    total = counts["total"]
    lines.append(f"| **Total** | **{total['good']}** | **{total['bad']}** |")
    lines.append("")
    cell_counts = [counts[fruit][quality] for fruit in FRUITS for quality in ("good", "bad")]
    if cell_counts and min(cell_counts) > 0 and max(cell_counts) > 2 * min(cell_counts):
        lines.append(
            "The class folders are not the same size. "
            f"The largest cell has {max(cell_counts)} images and the smallest has {min(cell_counts)}. "
            "Pooled accuracy follows that distribution. "
            "The per-fruit table, and the unweighted mean under it, give each fruit an equal vote."
        )
        lines.append("")
    lines.append("## Held-out test, all five fruits pooled")
    lines.append("")
    lines.append("| Feature set | Classifier | Accuracy | Sensitivity | Specificity | F1 | Macro-F1 | AUC |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for feature_set, note in FEATURE_SET_NOTES.items():
        if feature_set not in document["pooled"]:
            continue
        for name in CLASSIFIER_NAMES:
            test = document["pooled"][feature_set][name]["test"]
            lines.append(
                "| {fs} | {name} | {accuracy} | {sensitivity} | {specificity} | {f1} | {macro} | {auc} |".format(
                    fs=feature_set,
                    name=name,
                    accuracy=_pct(test["accuracy"]),
                    sensitivity=_pct(test["sensitivity"]),
                    specificity=_pct(test["specificity"]),
                    f1=_pct(test["f1"]),
                    macro=_pct(test["macro_f1"]),
                    auc=_auc(test.get("auc")),
                )
            )
        lines.append(f"| | | | | | | | |")
    # Remove the trailing empty spacer row's visual noise by leaving it; a blank table row is ugly.
    # The renderer below filters blank rows instead.
    lines = [line for line in lines if line != "| | | | | | | | |"]
    lines.extend(
        [
            "",
            "Feature sets:",
            "",
        ]
    )
    for feature_set, note in FEATURE_SET_NOTES.items():
        lines.append(f"- **{feature_set}.** {note}")
    lines.extend(
        [
            "",
            "## Cross-validation on the training split",
            "",
            "Mean ± standard deviation across folds, combined features.",
            "",
            "| Classifier | Accuracy | Sensitivity | Specificity | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name in CLASSIFIER_NAMES:
        cv = document["pooled"]["combined"][name]["cv"]
        if not cv:
            lines.append(f"| {name} | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {name} | {_pm(cv['accuracy'])} | {_pm(cv['sensitivity'])} | {_pm(cv['specificity'])} | {_pm(cv['f1'])} |"
        )
    lines.extend(
        [
            "",
            "## Per fruit, combined features, held-out test",
            "",
            "Each fruit has its own model, trained only on that fruit's training images from the same global split.",
            "",
            "| Fruit | Classifier | Accuracy | Sensitivity | Specificity | F1 | Test images |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for fruit in FRUITS:
        if fruit not in document["per_fruit_combined"]:
            continue
        for name in CLASSIFIER_NAMES:
            test = document["per_fruit_combined"][fruit][name]["test"]
            lines.append(
                f"| {FRUIT_DISPLAY[fruit]} | {name} | {_pct(test['accuracy'])} | {_pct(test['sensitivity'])} | {_pct(test['specificity'])} | {_pct(test['f1'])} | {test['support']} |"
            )
    lines.extend(
        [
            "",
            "Unweighted mean of those per-fruit held-out accuracies (each fruit counts once):",
            "",
            "| Classifier | Mean accuracy |",
            "|---|---:|",
        ]
    )
    for name in CLASSIFIER_NAMES:
        values = [
            document["per_fruit_combined"][fruit][name]["test"]["accuracy"]
            for fruit in FRUITS
            if fruit in document["per_fruit_combined"]
        ]
        if values:
            lines.append(f"| {name} | {_pct(sum(values) / len(values))} |")
    demo = document["demo_model"]
    lines.extend(
        [
            "",
            "## Demo model",
            "",
            f"The file `models/defect_classifier.joblib` is **{demo['classifier']}** on the **combined** features, fit on the training split only.",
            f"Its held-out test accuracy is {_pct(demo['test']['accuracy'])}, sensitivity {_pct(demo['test']['sensitivity'])}, specificity {_pct(demo['test']['specificity'])}, defect F1 {_pct(demo['test']['f1'])}.",
            "That file is a FruitNet reimplementation weight, not a copy of the MATLAB model.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def _auc(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _pm(summary: dict) -> str:
    return f"{100.0 * summary['mean']:.1f} ± {100.0 * summary['std']:.1f}"
