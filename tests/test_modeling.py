"""The five classifiers fit and score a separable toy problem."""

from __future__ import annotations

import numpy as np

from fruitcv.metrics import binary_metrics
from fruitcv.modeling import CLASSIFIER_NAMES, fit_classifier, positive_scores


def test_each_named_classifier_separates_two_blobs():
    rng = np.random.default_rng(0)
    good = rng.normal(loc=0.0, scale=0.4, size=(40, 8))
    bad = rng.normal(loc=2.0, scale=0.4, size=(40, 8))
    x = np.vstack([good, bad])
    y = np.array([0] * 40 + [1] * 40)
    for name in CLASSIFIER_NAMES:
        model = fit_classifier(name, x, y)
        predicted = model.predict(x)
        metrics = binary_metrics(y, predicted)
        assert metrics["accuracy"] >= 0.9, name
        scores = positive_scores(model, x)
        assert scores.shape == (80,)
        assert np.all(np.isfinite(scores))
