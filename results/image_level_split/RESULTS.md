# Image-level split (leakage check)

This file is not the headline result. Frames were split at random, so photographs from the same burst can appear in both train and test. The numbers below are kept only to show how much that inflates accuracy. See `results/RESULTS.md` for the burst-held-out run.

These figures were produced by `scripts/train_evaluate.py` on the public FruitNet dataset (Meshram & Patil, 2022, *Data in Brief* 40:107686, CC BY 4.0, DOI 10.17632/b6fftwbr2v.3).
They are **not** the accuracies reported in the ANGRAU thesis or in the CJAST 2021 paper. Those are quoted only in `docs/original_thesis_results.md`.

Positive class: **bad / defect**. Sensitivity is recall of defect. Specificity is recall of good. F1 is the defect-class F1.
Lime is the stand-in for lemon. Banana and Mixed quality were not used. Mature versus immature was not run: FruitNet has no such labels.

Split: stratified hold-out by fruit and quality, test_size=0.2, seed=42.
Train images: 13001. Test images: 3251.
Cross-validation: 5-fold stratified CV on the training split only.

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
| appendix_scalar | SVM | 49.1% | 77.9% | 33.5% | 51.8% | 48.9% | 0.568 |
| appendix_scalar | KNN | 59.2% | 26.0% | 77.2% | 31.0% | 51.0% | 0.531 |
| appendix_scalar | RF | 54.3% | 35.0% | 64.7% | 34.9% | 49.9% | 0.515 |
| appendix_scalar | DT | 54.3% | 35.0% | 64.7% | 34.9% | 49.9% | 0.499 |
| appendix_scalar | ANN | 49.7% | 76.4% | 35.3% | 51.6% | 49.7% | 0.569 |
| db1 | SVM | 71.7% | 73.7% | 70.7% | 64.7% | 70.6% | 0.793 |
| db1 | KNN | 75.0% | 60.6% | 82.7% | 62.9% | 72.0% | 0.795 |
| db1 | RF | 77.9% | 60.0% | 87.5% | 65.6% | 74.6% | 0.841 |
| db1 | DT | 72.7% | 60.1% | 79.5% | 60.7% | 69.9% | 0.698 |
| db1 | ANN | 75.7% | 71.3% | 78.1% | 67.3% | 74.0% | 0.825 |
| sym4 | SVM | 71.5% | 77.0% | 68.6% | 65.5% | 70.6% | 0.807 |
| sym4 | KNN | 80.2% | 73.2% | 84.0% | 72.2% | 78.4% | 0.862 |
| sym4 | RF | 82.0% | 65.4% | 91.0% | 71.8% | 79.3% | 0.882 |
| sym4 | DT | 73.8% | 62.4% | 80.0% | 62.6% | 71.2% | 0.712 |
| sym4 | ANN | 74.2% | 74.8% | 73.8% | 67.0% | 72.9% | 0.822 |
| colour | SVM | 92.0% | 96.3% | 89.7% | 89.4% | 91.5% | 0.974 |
| colour | KNN | 95.3% | 95.7% | 95.0% | 93.4% | 94.9% | 0.981 |
| colour | RF | 96.2% | 94.8% | 96.9% | 94.5% | 95.8% | 0.991 |
| colour | DT | 92.9% | 89.7% | 94.6% | 89.9% | 92.2% | 0.922 |
| colour | ANN | 94.0% | 96.6% | 92.6% | 91.8% | 93.5% | 0.983 |
| combined | SVM | 92.6% | 96.2% | 90.7% | 90.1% | 92.1% | 0.976 |
| combined | KNN | 95.2% | 95.4% | 95.2% | 93.4% | 94.8% | 0.985 |
| combined | RF | 96.5% | 93.9% | 97.9% | 94.9% | 96.1% | 0.992 |
| combined | DT | 92.5% | 89.5% | 94.1% | 89.3% | 91.8% | 0.918 |
| combined | ANN | 95.9% | 96.9% | 95.4% | 94.3% | 95.6% | 0.989 |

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
| SVM | 92.1 ± 0.4 | 93.7 ± 1.1 | 91.2 ± 0.3 | 89.2 ± 0.6 |
| KNN | 93.3 ± 0.2 | 91.7 ± 1.0 | 94.1 ± 0.4 | 90.5 ± 0.3 |
| RF | 95.0 ± 0.4 | 91.1 ± 1.5 | 97.2 ± 0.4 | 92.8 ± 0.6 |
| DT | 91.5 ± 0.7 | 87.6 ± 2.3 | 93.6 ± 0.6 | 87.9 ± 1.2 |
| ANN | 94.5 ± 0.4 | 94.9 ± 0.8 | 94.4 ± 0.3 | 92.4 ± 0.6 |

## Per fruit, combined features, held-out test

Each fruit has its own model, trained only on that fruit's training images from the same global split.

| Fruit | Classifier | Accuracy | Sensitivity | Specificity | F1 | Test images |
|---|---|---:|---:|---:|---:|---:|
| Apple | SVM | 88.2% | 93.9% | 82.6% | 88.8% | 458 |
| Apple | KNN | 86.0% | 96.9% | 75.2% | 87.4% | 458 |
| Apple | RF | 91.0% | 94.7% | 87.4% | 91.3% | 458 |
| Apple | DT | 86.7% | 89.5% | 83.9% | 87.0% | 458 |
| Apple | ANN | 87.8% | 94.7% | 80.9% | 88.5% | 458 |
| Guava | SVM | 95.2% | 92.5% | 97.8% | 95.0% | 456 |
| Guava | KNN | 96.5% | 96.9% | 96.1% | 96.5% | 456 |
| Guava | RF | 96.7% | 94.7% | 98.7% | 96.6% | 456 |
| Guava | DT | 95.4% | 96.5% | 94.3% | 95.4% | 456 |
| Guava | ANN | 96.9% | 95.6% | 98.3% | 96.9% | 456 |
| Lime (lemon stand-in) | SVM | 99.1% | 99.5% | 98.6% | 99.1% | 436 |
| Lime (lemon stand-in) | KNN | 98.9% | 98.6% | 99.1% | 98.8% | 436 |
| Lime (lemon stand-in) | RF | 100.0% | 100.0% | 100.0% | 100.0% | 436 |
| Lime (lemon stand-in) | DT | 98.2% | 98.2% | 98.2% | 98.2% | 436 |
| Lime (lemon stand-in) | ANN | 99.1% | 99.5% | 98.6% | 99.1% | 436 |
| Orange | SVM | 95.2% | 93.5% | 96.7% | 95.0% | 475 |
| Orange | KNN | 94.9% | 94.0% | 95.9% | 94.8% | 475 |
| Orange | RF | 95.8% | 94.8% | 96.7% | 95.7% | 475 |
| Orange | DT | 93.9% | 93.5% | 94.2% | 93.7% | 475 |
| Orange | ANN | 93.3% | 93.5% | 93.0% | 93.1% | 475 |
| Pomegranate | SVM | 98.1% | 97.9% | 98.1% | 94.5% | 1426 |
| Pomegranate | KNN | 98.5% | 94.1% | 99.3% | 95.3% | 1426 |
| Pomegranate | RF | 98.3% | 90.3% | 99.9% | 94.7% | 1426 |
| Pomegranate | DT | 98.1% | 92.4% | 99.2% | 94.2% | 1426 |
| Pomegranate | ANN | 97.3% | 96.2% | 97.6% | 92.3% | 1426 |

Unweighted mean of those per-fruit held-out accuracies (each fruit counts once):

| Classifier | Mean accuracy |
|---|---:|
| SVM | 95.1% |
| KNN | 95.0% |
| RF | 96.4% |
| DT | 94.4% |
| ANN | 94.9% |

## Demo model

The file `models/defect_classifier.joblib` is **RF** on the **combined** features, fit on the training split only.
Its held-out test accuracy is 96.5%, sensitivity 93.9%, specificity 97.9%, defect F1 94.9%.
That file is a FruitNet reimplementation weight, not a copy of the MATLAB model.

