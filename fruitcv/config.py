"""Constants for the FruitNet reimplementation.

Hyperparameters that the thesis chapters leave unspecified are fixed here
and reported with every result. They are engineering choices of this
reimplementation, not values recovered from the thesis.
"""

from __future__ import annotations

SEED = 42
IMAGE_SIZE = 256
MEDIAN_KSIZE = 3
# Ch. III names a disk structuring element but does not give the radius.
DILATION_RADIUS = 5
TEST_SIZE = 0.20
CV_FOLDS = 5

FRUITS = ("apple", "guava", "lime", "orange", "pomegranate")
FRUIT_DISPLAY = {
    "apple": "Apple",
    "guava": "Guava",
    "lime": "Lime (lemon stand-in)",
    "orange": "Orange",
    "pomegranate": "Pomegranate",
}

# Defect task. Positive class is the defective / bad fruit.
CLASS_NAMES = ("good", "bad")
CLASSIFIER_NAMES = ("SVM", "KNN", "RF", "DT", "ANN")
POSITIVE_CLASS = 1
POSITIVE_NAME = "bad"

# Documented stand-ins for unspecified classifier settings.
KNN_K = 5
RF_TREES = 100
MLP_HIDDEN = (64, 32)
MLP_MAX_ITER = 400
SVM_C = 1.0
SVM_KERNEL = "rbf"
