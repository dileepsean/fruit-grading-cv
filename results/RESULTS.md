# Reimplementation on FruitNet

These figures were produced by `scripts/train_evaluate.py` on the public FruitNet dataset (Meshram & Patil, 2022, *Data in Brief* 40:107686, CC BY 4.0, DOI 10.17632/b6fftwbr2v.3).
They are **not** the accuracies reported in the ANGRAU thesis or in the CJAST 2021 paper. Those are quoted only in `docs/original_thesis_results.md`.

Positive class: **bad / defect**. Sensitivity is recall of defect. Specificity is recall of good. F1 is the defect-class F1.
Lime is the stand-in for lemon. Banana and Mixed quality were not used. Mature versus immature was not run: FruitNet has no such labels.

Split: 20% of capture bursts held out, stratified by fruit and quality, seed 42. A burst is one clock-minute of frames, or eight consecutive IMG_#### frames when the filename has no clock time. Frames from the same burst stay on one side of the split.
Train images: 13209 (617 bursts). Test images: 3043 (155 bursts).
Cross-validation: 5-fold stratified group CV on the training bursts only.

## How many images

| Fruit | Good | Bad |
|---|---:|---:|
| Apple | 1149 | 1141 |
| Guava | 1152 | 1129 |
| Lime (lemon stand-in) | 1094 | 1085 |
| Orange | 1216 | 1159 |
| Pomegranate | 5940 | 1187 |
| **Total** | **10551** | **5701** |

The class folders are not the same size. The largest cell has 5940 images and the smallest has 1085. Pooled accuracy follows that distribution. The per-fruit table, and the unweighted mean under it, give each fruit an equal vote.

## Held-out test, all five fruits pooled

| Feature set | Classifier | Accuracy | Sensitivity | Specificity | F1 | Macro-F1 | AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| appendix_scalar | SVM | 53.4% | 76.7% | 39.0% | 55.6% | 53.2% | 0.595 |
| appendix_scalar | KNN | 59.5% | 24.9% | 80.7% | 31.9% | 51.5% | 0.541 |
| appendix_scalar | RF | 54.9% | 34.2% | 67.6% | 36.6% | 50.8% | 0.531 |
| appendix_scalar | DT | 54.8% | 34.2% | 67.6% | 36.6% | 50.8% | 0.509 |
| appendix_scalar | ANN | 54.3% | 72.3% | 43.2% | 54.6% | 54.3% | 0.601 |
| db1 | SVM | 69.8% | 76.3% | 65.8% | 65.8% | 69.3% | 0.805 |
| db1 | KNN | 68.0% | 49.0% | 79.7% | 53.8% | 64.7% | 0.709 |
| db1 | RF | 70.9% | 49.1% | 84.3% | 56.3% | 67.2% | 0.761 |
| db1 | DT | 64.9% | 50.2% | 73.9% | 52.1% | 62.2% | 0.621 |
| db1 | ANN | 73.2% | 72.8% | 73.5% | 67.4% | 72.3% | 0.811 |
| sym4 | SVM | 71.9% | 77.6% | 68.4% | 67.8% | 71.4% | 0.810 |
| sym4 | KNN | 69.1% | 49.7% | 81.1% | 55.1% | 65.8% | 0.721 |
| sym4 | RF | 70.9% | 45.0% | 86.8% | 54.0% | 66.3% | 0.772 |
| sym4 | DT | 65.1% | 44.8% | 77.7% | 49.5% | 61.4% | 0.612 |
| sym4 | ANN | 72.9% | 75.2% | 71.5% | 67.9% | 72.2% | 0.805 |
| colour | SVM | 89.9% | 91.2% | 89.2% | 87.4% | 89.5% | 0.958 |
| colour | KNN | 90.0% | 85.2% | 92.9% | 86.6% | 89.3% | 0.941 |
| colour | RF | 88.3% | 77.5% | 95.0% | 83.5% | 87.2% | 0.956 |
| colour | DT | 84.0% | 72.4% | 91.2% | 77.5% | 82.6% | 0.818 |
| colour | ANN | 89.7% | 85.0% | 92.6% | 86.3% | 89.0% | 0.959 |
| combined | SVM | 90.5% | 90.0% | 90.8% | 87.8% | 90.0% | 0.955 |
| combined | KNN | 88.6% | 81.0% | 93.3% | 84.4% | 87.7% | 0.925 |
| combined | RF | 89.0% | 76.4% | 96.7% | 84.1% | 87.8% | 0.961 |
| combined | DT | 82.7% | 70.1% | 90.4% | 75.5% | 81.1% | 0.803 |
| combined | ANN | 91.1% | 87.1% | 93.5% | 88.2% | 90.5% | 0.970 |

Feature sets:

- **appendix_scalar.** One number: mean of the sym4 level-2 vertical-detail energies. This is the FG.txt / FR.txt feature the appendix SVM script stored.
- **db1.** Single-level db1 (Haar) energy and variance of A, H, V, D. Thesis prose, family taken from dwt2(...,'db1').
- **sym4.** Level-2 sym4 energy and variance of A2, H2, V2, D2, H1, V1, D1. Family and depth taken from wavedec2(...,2,'sym4').
- **colour.** Mean and standard deviation of colour on the segmented fruit. Not a feature vector in the thesis; added for this reimplementation.
- **combined.** db1 + sym4 + colour + foreground fraction. Primary feature set for the demo model.

## Cross-validation on the training split

Mean ± standard deviation across folds, combined features.

| Classifier | Accuracy | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|
| SVM | 88.7 ± 2.8 | 88.6 ± 4.7 | 88.7 ± 4.4 | 84.4 ± 3.4 |
| KNN | 86.6 ± 2.5 | 80.4 ± 5.4 | 89.8 ± 4.0 | 80.5 ± 3.3 |
| RF | 89.8 ± 2.2 | 78.6 ± 6.4 | 95.6 ± 1.9 | 84.0 ± 3.9 |
| DT | 85.1 ± 2.3 | 75.5 ± 3.4 | 90.1 ± 2.4 | 77.7 ± 3.4 |
| ANN | 90.6 ± 2.5 | 87.9 ± 4.0 | 92.0 ± 3.3 | 86.6 ± 3.3 |

## Per fruit, combined features, held-out test

Each fruit has its own model, trained only on that fruit's training images from the same global split.

| Fruit | Classifier | Accuracy | Sensitivity | Specificity | F1 | Test images |
|---|---|---:|---:|---:|---:|---:|
| Apple | SVM | 82.9% | 90.1% | 75.2% | 84.5% | 451 |
| Apple | KNN | 80.3% | 91.0% | 68.8% | 82.7% | 451 |
| Apple | RF | 84.9% | 83.3% | 86.7% | 85.1% | 451 |
| Apple | DT | 77.6% | 75.5% | 79.8% | 77.7% | 451 |
| Apple | ANN | 81.6% | 81.1% | 82.1% | 82.0% | 451 |
| Guava | SVM | 95.7% | 92.2% | 98.7% | 95.2% | 419 |
| Guava | KNN | 92.1% | 87.5% | 96.0% | 91.1% | 419 |
| Guava | RF | 96.2% | 93.8% | 98.2% | 95.7% | 419 |
| Guava | DT | 96.4% | 94.8% | 97.8% | 96.0% | 419 |
| Guava | ANN | 95.9% | 93.2% | 98.2% | 95.5% | 419 |
| Lime (lemon stand-in) | SVM | 98.3% | 97.0% | 100.0% | 98.5% | 481 |
| Lime (lemon stand-in) | KNN | 96.7% | 94.7% | 99.1% | 96.9% | 481 |
| Lime (lemon stand-in) | RF | 89.2% | 80.2% | 100.0% | 89.0% | 481 |
| Lime (lemon stand-in) | DT | 86.1% | 75.3% | 99.1% | 85.5% | 481 |
| Lime (lemon stand-in) | ANN | 94.6% | 90.1% | 100.0% | 94.8% | 481 |
| Orange | SVM | 84.1% | 76.9% | 94.4% | 85.0% | 390 |
| Orange | KNN | 85.1% | 79.0% | 93.8% | 86.2% | 390 |
| Orange | RF | 83.1% | 74.2% | 95.7% | 83.7% | 390 |
| Orange | DT | 82.8% | 79.0% | 88.2% | 84.4% | 390 |
| Orange | ANN | 83.1% | 79.9% | 87.6% | 84.7% | 390 |
| Pomegranate | SVM | 96.4% | 85.1% | 99.0% | 89.8% | 1302 |
| Pomegranate | KNN | 94.3% | 73.1% | 99.2% | 82.7% | 1302 |
| Pomegranate | RF | 93.6% | 66.9% | 99.7% | 79.6% | 1302 |
| Pomegranate | DT | 91.2% | 64.0% | 97.5% | 73.1% | 1302 |
| Pomegranate | ANN | 96.4% | 85.1% | 99.0% | 89.8% | 1302 |

Unweighted mean of those per-fruit held-out accuracies (each fruit counts once):

| Classifier | Mean accuracy |
|---|---:|
| SVM | 91.5% |
| KNN | 89.7% |
| RF | 89.4% |
| DT | 86.8% |
| ANN | 90.3% |

## Demo model

The file `models/defect_classifier.joblib` is **ANN** on the **combined** features, fit on the training split only.
Its held-out test accuracy is 91.1%, sensitivity 87.1%, specificity 93.5%, defect F1 88.2%.
That file is a FruitNet reimplementation weight, not a copy of the MATLAB model.

