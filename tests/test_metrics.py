"""The four summary metrics, checked against a hand-counted matrix."""

from __future__ import annotations

import numpy as np

from fruitcv.metrics import binary_metrics, mean_std


def test_confusion_counts_match_the_definitions():
    # Four defect images, four good images.
    # Predictions: three true defects, one missed defect, three true good, one false defect.
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    metrics = binary_metrics(y_true, y_pred, positive=1)
    assert metrics["tp"] == 3
    assert metrics["fn"] == 1
    assert metrics["tn"] == 3
    assert metrics["fp"] == 1
    assert metrics["accuracy"] == 0.75
    assert metrics["sensitivity"] == 0.75
    assert metrics["specificity"] == 0.75
    assert metrics["precision"] == 0.75
    assert metrics["f1"] == 0.75
    assert metrics["confusion_matrix"] == [[3, 1], [1, 3]]


def test_zero_positive_support_does_not_divide_by_zero():
    metrics = binary_metrics(np.array([0, 0, 0]), np.array([0, 0, 1]), positive=1)
    assert metrics["sensitivity"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["accuracy"] == 2 / 3


def test_mean_std_across_folds():
    summary = mean_std(
        [
            {"accuracy": 0.5, "sensitivity": 0.0, "specificity": 1.0, "f1": 0.0, "macro_f1": 0.4},
            {"accuracy": 1.0, "sensitivity": 1.0, "specificity": 1.0, "f1": 1.0, "macro_f1": 1.0},
        ]
    )
    assert summary["n_folds"] == 2
    assert summary["accuracy"]["mean"] == 0.75
    assert abs(summary["accuracy"]["std"] - 0.25) < 1e-9
