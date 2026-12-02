"""Python reimplementation of the ANGRAU fruit-grading vision pipeline.

The original system is Dr. Y. Dileepsean's 2022 Ph.D. thesis,
"Development of Computer Vision Classification System for Fruits"
(Acharya N.G. Ranga Agricultural University). This package reimplements
the stated image-processing method and evaluates it on the public FruitNet
dataset. It does not reproduce the original MATLAB numerical results.
"""

__version__ = "1.0.0"

FEATURE_VERSION = "fruitnet-dwt-v1"
