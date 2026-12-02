"""The five classifiers named in Chapter III §3.7.

No kernel, neighbour count, tree count, or hidden-layer size is stated in
the thesis, and the helper functions (``svm_classification``, ``knn_main``,
``random_forests_process``, ``DECISION_tree_main``, ``ann_process``) are not
in the appendix. The settings in ``fruitcv.config`` are the ones used here.

KNN uses Euclidean distance, which the thesis does name. SVM, random forest,
and the decision tree use balanced class weights because Good and Bad counts
in FruitNet are not equal. KNN has no class-weight argument. The MLP uses
balanced sample weights. Every model is preceded by a ``StandardScaler`` fit
on the training fold only.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from fruitcv.config import (
    CLASSIFIER_NAMES,
    KNN_K,
    MLP_HIDDEN,
    MLP_MAX_ITER,
    RF_TREES,
    SEED,
    SVM_C,
    SVM_KERNEL,
)


def make_estimator(name: str, *, probability: bool = False):
    """Return an unfitted sklearn estimator for one thesis classifier.

    ``probability`` is accepted so older call sites stay valid. scikit-learn
    1.9 deprecates ``SVC(probability=True)``. Scores for the ROC curve come
    from ``decision_function`` instead, and the demo maps that score with a
    logistic when the estimator has no ``predict_proba``.
    """
    del probability  # unused; see the docstring
    if name == "SVM":
        return SVC(
            kernel=SVM_KERNEL,
            C=SVM_C,
            gamma="scale",
            class_weight="balanced",
            random_state=SEED,
        )
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=KNN_K, metric="euclidean", weights="uniform")
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=RF_TREES,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        )
    if name == "DT":
        return DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    if name == "ANN":
        return MLPClassifier(
            hidden_layer_sizes=MLP_HIDDEN,
            activation="relu",
            solver="adam",
            max_iter=MLP_MAX_ITER,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=12,
            random_state=SEED,
        )
    raise KeyError(f"unknown classifier {name!r}")


def fit_classifier(name: str, x_train: np.ndarray, y_train: np.ndarray, *, probability: bool = False) -> Pipeline:
    """Fit scaler + classifier. Scaler statistics come from ``x_train`` only."""
    estimator = make_estimator(name, probability=probability)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )
    fit_params = {}
    if name == "ANN":
        fit_params["clf__sample_weight"] = compute_sample_weight(class_weight="balanced", y=y_train)
    pipeline.fit(x_train, y_train, **fit_params)
    return pipeline


def positive_scores(pipeline: Pipeline, x: np.ndarray) -> np.ndarray:
    """Score for the defective class, suitable for ROC-AUC.

    Uses ``predict_proba`` when the estimator has it (KNN, RF, DT, ANN, and
    an SVM fit with ``probability=True``). Otherwise uses the SVM decision
    function, oriented so that larger means more defective.
    """
    classifier = pipeline.named_steps["clf"]
    classes = list(classifier.classes_)
    if 1 not in classes:
        return np.zeros(len(x), dtype=np.float64)
    if hasattr(classifier, "predict_proba"):
        try:
            probabilities = pipeline.predict_proba(x)
            return probabilities[:, classes.index(1)].astype(np.float64)
        except Exception:
            pass
    if hasattr(classifier, "decision_function"):
        decision = np.asarray(pipeline.decision_function(x), dtype=np.float64)
        # sklearn's binary decision_function is positive for classes_[1].
        if classes[1] == 1:
            return decision
        return -decision
    return pipeline.predict(x).astype(np.float64)
