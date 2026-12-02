"""Accuracy, sensitivity, specificity, and F1 for the defect task.

Chapter III §3.8 and the 2021 paper's equation (1):

    accuracy = (Tp + Tn) / (Tp + Tn + Fp + Fn)

Positive class is the defective fruit (label 1, "bad"):

- sensitivity = Tp / (Tp + Fn) = recall of bad fruit
- specificity = Tn / (Tn + Fp) = recall of good fruit
- F1 is the positive-class F1

The thesis does not state which class is positive. This definition is fixed
for every number this repository reports.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, positive: int = 1) -> dict:
    """Confusion counts and the four thesis summary metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    negative = 0 if positive == 1 else 1
    tp = int(np.sum((y_true == positive) & (y_pred == positive)))
    tn = int(np.sum((y_true == negative) & (y_pred == negative)))
    fp = int(np.sum((y_true == negative) & (y_pred == positive)))
    fn = int(np.sum((y_true == positive) & (y_pred == negative)))
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1_positive = (2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support": int(total),
        "support_good": int(np.sum(y_true == 0)),
        "support_bad": int(np.sum(y_true == 1)),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1_positive),
        "macro_f1": macro_f1,
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def roc_metrics(y_true: np.ndarray, scores: np.ndarray, positive: int = 1) -> dict:
    """ROC-AUC and the curve, when both classes are present."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return {"auc": None, "fpr": [], "tpr": []}
    fpr, tpr, _thresholds = roc_curve(y_true, scores, pos_label=positive)
    auc = float(roc_auc_score(y_true, scores))
    return {
        "auc": auc,
        "fpr": [float(value) for value in fpr],
        "tpr": [float(value) for value in tpr],
    }


def mean_std(rows: list[dict], keys: tuple[str, ...] = ("accuracy", "sensitivity", "specificity", "f1", "macro_f1")) -> dict:
    """Mean and population standard deviation across CV folds."""
    summary = {"n_folds": len(rows)}
    for key in keys:
        values = np.array([row[key] for row in rows], dtype=np.float64)
        summary[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return summary
