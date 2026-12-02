# Fruit grading by computer vision

A Python reimplementation of the grader in Dr. Y. Dileepsean's Ph.D. thesis, *Development of Computer Vision Classification System for Fruits* (Acharya N.G. Ranga Agricultural University, 2022). The original program ran in MATLAB, took ten views of a fruit on a rotating slab, and sent the decision to an Arduino Uno and a PIC16F877A that drove a short conveyor.

The photographs from that study are not available as a training set. This repository trains the same family of features and classifiers on the public **FruitNet** dataset and reports only the numbers that run produced. The thesis tables are copied, with their citations, in a separate section.

![Preprocessing, Otsu mask, and the four db1 sub-bands on two FruitNet apples](results/figures/pipeline_example.png)

## The problem

Fruit was graded by eye at the market into mature, immature, and defective (defective included over-mature fruit). The system then answered two yes/no questions:

- **Colour task.** Mature or immature.
- **Defect task.** Good or defective. Good includes both mature and immature fruit. Defective includes damaged and over-mature fruit.

Five fruits were in the thesis tables: guava, lemon, orange, apple, and pomegranate. The published paper also discusses tomato. Tomato is not in the thesis result tables, and it is not in this repository.

## Pipeline

```mermaid
flowchart TD
    A[RGB photograph] --> B[Resize to 256 x 256]
    B --> C[Histogram equalisation of luminance]
    C --> D[Median filter, 3 x 3, each channel]
    D --> E[Otsu threshold]
    E --> F[Interior component, fill holes, disk dilation]
    F --> G[Masked fruit]
    G --> H[db1, one level: energy and variance]
    G --> I[sym4, two levels: energy and variance]
    G --> J[Colour mean and spread on the fruit]
    H --> K[Feature vector]
    I --> K
    J --> K
    K --> L[SVM]
    K --> M[KNN, Euclidean, k = 5]
    K --> N[Random forest]
    K --> O[Decision tree]
    K --> P[MLP, layers 64 and 32]
```

Chapter III asks for histogram equalisation, a median filter, Otsu segmentation, a single-level 2-D wavelet, and the energy and variance of each sub-band. The appendix is more specific, and in one place narrower:

- `dwt2(..., 'db1')` and `wavedec2(..., 2, 'sym4')` are both in the image-processing listing. Both are extracted here.
- The SVM listing stores only the mean of the sym4 vertical-detail energies, one number per image. That baseline is the feature set `appendix_scalar`.
- Colour statistics are an addition. The thesis uses colour as the mature/immature *task*, and it does not define a colour feature vector.
- The disk radius, the classifier settings, and the burst split are choices of this reimplementation. Chapter III does not give them. They are listed in `fruitcv/config.py` and in `docs/method_mapping.md`.

Positive class for every metric below: **bad / defect**. Sensitivity is the recall of defective fruit. Specificity is the recall of good fruit. F1 is the defect-class F1. Accuracy is (Tp + Tn) / (Tp + Tn + Fp + Fn), the formula in Chapter III §3.8.

## Reimplementation on FruitNet

Measured by `scripts/train_evaluate.py` on FruitNet (Meshram and Patil, 2022, *Data in Brief* 40:107686, CC BY 4.0, [DOI 10.17632/b6fftwbr2v.3](https://doi.org/10.17632/b6fftwbr2v.3)).

| Fruit | Good | Bad |
|---|---:|---:|
| Apple | 1149 | 1141 |
| Guava | 1152 | 1129 |
| Lime, standing in for lemon | 1094 | 1085 |
| Orange | 1216 | 1159 |
| Pomegranate | 5940 | 1187 |
| **Total** | **10551** | **5701** |

Banana and the Mixed-quality folders are excluded. Pomegranate Good is several times larger than the other folders, so a pooled accuracy follows that folder. The per-fruit table gives each fruit an equal vote.

**Split.** 20% of capture bursts are held out, stratified by fruit and quality, seed 42. A burst is one clock-minute of frames, or eight consecutive `IMG_####` frames when the name has no clock time. Train: 13,209 images in 617 bursts. Test: 3,043 images in 155 bursts. Cross-validation is 5-fold on the training bursts, and a burst does not cross a fold.

### Held-out test, five fruits pooled, combined features

Combined features are db1 energy and variance, sym4 energy and variance, the colour statistics, and the foreground fraction. This is the feature set inside `models/defect_classifier.joblib`.

| Classifier | Accuracy | Sensitivity | Specificity | F1 | Macro-F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM | 90.5% | 90.0% | 90.8% | 87.8% | 90.0% | 0.955 |
| KNN | 88.6% | 81.0% | 93.3% | 84.4% | 87.7% | 0.925 |
| Random forest | 89.0% | 76.4% | 96.7% | 84.1% | 87.8% | 0.961 |
| Decision tree | 82.7% | 70.1% | 90.4% | 75.5% | 81.1% | 0.803 |
| **ANN (MLP)** | **91.1%** | **87.1%** | **93.5%** | **88.2%** | **90.5%** | **0.970** |

The saved demo weight is that ANN, fit on the training bursts only. The file is about 0.1 MB.

![Held-out confusion matrices, combined features](results/figures/confusion_combined.png)

### Same split, other feature sets

Full grid: [`results/RESULTS.md`](results/RESULTS.md). Held-out accuracy of the best classifier in each set:

| Feature set | Best classifier | Held-out accuracy | What the set is |
|---|---|---:|---|
| Appendix scalar | KNN | 59.5% | The single number the MATLAB SVM listing wrote to `FG.txt` / `FR.txt` |
| db1 energy and variance | ANN | 73.2% | One-level Haar, four sub-bands |
| sym4 energy and variance | ANN | 72.9% | Two-level Symlet-4 |
| Colour | KNN | 90.0% | Means and spreads on the segmented fruit |
| Combined | ANN | 91.1% | All of the above, plus the mask fraction |

On FruitNet, colour carries most of the defect decision. The wavelet bands still score well above the one-number appendix feature, and adding them to colour moves ANN from 89.7% to 91.1%.

![Held-out accuracy by feature set](results/figures/accuracy_by_features.png)

### Cross-validation on the training bursts, combined features

Mean ± standard deviation across five group folds.

| Classifier | Accuracy | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|
| SVM | 88.7 ± 2.8 | 88.6 ± 4.7 | 88.7 ± 4.4 | 84.4 ± 3.4 |
| KNN | 86.6 ± 2.5 | 80.4 ± 5.4 | 89.8 ± 4.0 | 80.5 ± 3.3 |
| Random forest | 89.8 ± 2.2 | 78.6 ± 6.4 | 95.6 ± 1.9 | 84.0 ± 3.9 |
| Decision tree | 85.1 ± 2.3 | 75.5 ± 3.4 | 90.1 ± 2.4 | 77.7 ± 3.4 |
| ANN | 90.6 ± 2.5 | 87.9 ± 4.0 | 92.0 ± 3.3 | 86.6 ± 3.3 |

### Per fruit, combined features, held-out bursts

Each row is a model trained only on that fruit.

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

Unweighted mean of those five accuracies: SVM 91.5%, KNN 89.7%, random forest 89.4%, decision tree 86.8%, ANN 90.3%.

A random image split, which lets frames from the same burst fall on both sides, scores higher. On that split the combined random forest reaches 96.5% held-out accuracy. Those figures are filed under [`results/image_level_split/`](results/image_level_split/RESULTS.md) as a leakage check. The tables in this section are the burst-held-out run.

## Original thesis results (as reported)

These percentages are quotations from the January 2022 thesis chapters and from the 2021 paper. This repository did not measure them. Chapter tables, Chapter V prose, and the paper do not agree with one another; each figure keeps the citation it was printed with. A longer quotation, including the Chapter V per-fruit prose, is in [`docs/original_thesis_results.md`](docs/original_thesis_results.md).

**Table 4.17**, Chapter IV §4.6, “Comparision of classifiers based on color” (mature versus immature):

| Classifiers | Accuracy (In %) |
|---|---:|
| KNN | 91 |
| Decision Tree | 93.5 |
| Random forest | 95.1 |
| ANN | 95.8 |
| SVM | 96.8 |

**Table 4.18**, printed with the same caption and placed under §4.6.2, the defect comparison. The prose in that section also calls KNN 94.0%, which is not the 93 in the table.

| Classifiers | Accuracy (In %) |
|---|---:|
| KNN | 93 |
| Decision Tree | 94.5 |
| Random forest | 95.2 |
| ANN | 96.5 |
| SVM | 97.5 |

On these two tables the leading classifier is SVM: 96.8% on colour, 97.5% on defect.

**The 2021 paper names ANN, at 95.6%.** Sean, Y. D., Smith, D. D., Bitra, V. S. P., Bera, V., and Umar, S. N., *Current Journal of Applied Science and Technology* 40(36), 1–11, DOI [10.9734/cjast/2021/v40i3631576](https://doi.org/10.9734/cjast/2021/v40i3631576). The abstract and Table 3 (page 9) report 95.6% for “Our method”. The paper does not print Tables 4.17 or 4.18, and it does not call SVM the winner. Table 2 (page 8) gives the rig 50 seconds per fruit.

![Thesis Figure 4.36, SVM defect ROC, as printed. This curve was not computed on FruitNet.](docs/figures/09_fig4-36_svm_defect_roc.png)

## Demo

`app.py` is a Gradio app. Upload one fruit. It draws the preprocessed frame, the segmentation mask, the contour, and the four single-level db1 sub-bands, and it scores Good or Defect with the saved ANN.

The ten files in `examples/` are FruitNet previews so the app can be tried without the 3.2 GB archive. Their licence is CC BY 4.0; see `examples/ATTRIBUTION.md`.

Clicking the defective-apple preview returns Defect at 94%, with the mask and the four db1 bands:

![Gradio demo: a FruitNet defective apple scored Defect](docs/figures/demo_apple_bad.png)

The good-apple preview returns Good at 70%. The mask follows the fruit and leaves out part of the shoulder, which is the sort of Otsu miss the limitations section describes:

![Gradio demo: a FruitNet good apple scored Good](docs/figures/demo_apple_good.png)

```bash
python3 app.py
```

Then open the local URL Gradio prints. Deployment on a free Hugging Face CPU Space is written out in [`docs/huggingface.md`](docs/huggingface.md). The Space needs `app.py`, `requirements.txt`, `fruitcv/`, `models/`, and `examples/`. It does not download FruitNet.

## Hardware the thesis built

The laboratory rig is described in [`hardware/README.md`](hardware/README.md), with the thesis plates and the paper figures.

A Quantum QHM495LM USB camera (the text calls it both 25 megapixels and 1200×1600) looked down on a 10 cm slab. The slab stepped 36° ten times, and MATLAB wrote ten JPEGs. After the decision the slab tilted onto a 1 m, 3-ply nylon belt. Five 12 V gear motors turned the slab, tilted it, drove the two pulleys, and opened the gate. The PC talked serial to an Arduino Uno (ATmega328), which sat in front of a PIC16F877A, an LCD, and the relays. The paper's Table 2 adds the motion to 50 seconds per fruit.

This program does not open a serial port and does not reproduce the ten-view capture.

![Thesis Plate 4.1, the conveyor on the bench](docs/figures/01_plate4-1_conveyor_setup.jpg)

The MATLAB, Arduino, and PIC listings are transcribed, unmodified, in [`original_matlab/`](original_matlab/README.md). Helper functions such as `svm_classification` were not in the appendix and are not invented here.

## Mature versus immature

That task is real in the thesis and it is **not run here**. FruitNet labels Good, Bad, and Mixed quality. It has no mature/immature labels. No pseudo-labels were created, and the demo has no maturity switch.

## How to run

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The unit tests use synthetic images. They do not download FruitNet.

To retrain:

```bash
python3 scripts/download_fruitnet.py    # about 3.2 GB, stored under data/, not committed
python3 scripts/train_evaluate.py
```

`data/` is gitignored. The download script reads the version-3 linkset for DOI 10.17632/b6fftwbr2v.3, keeps apple, guava, lime, orange, and pomegranate, Good and Bad, and drops banana and Mixed.

## Limitations

- The Vijayawada market images are not in this repository. FruitNet is a different camera, a different background, and a different label definition. Lime stands in for lemon.
- Otsu was written for one fruit in a dark chamber. On FruitNet it is applied to gray, red, saturation, and Lab *a*/*b*, and a component that runs along the frame border is rejected because that region is usually grass or a table. Green fruit on green grass, a hand around the fruit, and several fruits in one frame still produce rough masks. `results/figures/segmentation_check.png` shows a sample.
- The appendix's one-number wavelet feature is a weak defect feature on this data (held-out accuracy 53–60%). Publishing only that number would misrepresent the chapter, which asks for energy and variance of every sub-band.
- Colour features, which the chapter does not list as a vector, are the strongest single set on FruitNet.
- A burst is a minute on the clock, or eight camera frames. Two different fruits photographed in the same minute stay in the same split. That is deliberate, and it is coarser than a fruit-identity split.
- Classifier hyperparameters were not stated in the chapters. The settings in `fruitcv/config.py` are the ones behind every number above.
- The thesis and the 2021 paper disagree on which model won, and Chapter V's per-fruit prose does not match Tables 4.17 and 4.18. This README does not average them into one official score.

## Layout

| Path | Contents |
|---|---|
| `fruitcv/` | Preprocessing, segmentation, wavelet and colour features, metrics, training |
| `scripts/download_fruitnet.py` | FruitNet download and the five-fruit extract |
| `scripts/train_evaluate.py` | Feature cache, burst split, five classifiers, figures, demo weight |
| `app.py` | Gradio demo |
| `models/` | ANN pipeline and its FruitNet model card |
| `results/` | Burst-held-out metrics and figures |
| `results/image_level_split/` | The random-image split, kept as a leakage check |
| `docs/method_mapping.md` | Chapter versus appendix versus this code |
| `docs/original_thesis_results.md` | Quoted thesis and paper figures |
| `hardware/` | Conveyor description and figures |
| `original_matlab/` | Appendix transcriptions |
| `examples/` | Ten FruitNet preview images |

## Tests

```bash
pytest -q
```

The tests check the median filter, Otsu on a synthetic disk, wavelet energies summing to 100, the defect-metric definitions, the five classifiers on a separable toy set, FruitNet archive paths, burst grouping, and that the FruitNet report does not quote Tables 4.17 and 4.18.

## Citation and licence

**Author.** Dr. Y. Dileepsean. Ph.D. (Agricultural Engineering), Processing and Food Engineering, Acharya N.G. Ranga Agricultural University. Chairperson Dr. D. D. Smith. The experimental work was at Dr. NTR College of Agricultural Engineering, Bapatla. Final viva-voce 9 May 2022. Thesis title: *Development of Computer Vision Classification System for Fruits*.

**Paper.** Sean, Y. D., Smith, D. D., Bitra, V. S. P., Bera, V., & Umar, S. N. (2021). Development of Computer Vision System for Fruits. *Current Journal of Applied Science and Technology, 40*(36), 1–11. [10.9734/cjast/2021/v40i3631576](https://doi.org/10.9734/cjast/2021/v40i3631576).

**Dataset.** Meshram, V., & Patil, K. (2022). FruitNet: Indian fruits image dataset with quality for machine learning applications. *Data in Brief, 40*, 107686. [10.1016/j.dib.2021.107686](https://doi.org/10.1016/j.dib.2021.107686). Data: [10.17632/b6fftwbr2v.3](https://doi.org/10.17632/b6fftwbr2v.3). Licence CC BY 4.0. The archive itself is not committed.

The Python code is MIT. See `LICENSE`. Thesis plates, paper figures, and the appendix listings are the author's scholarly record of the 2021–2022 work; they are included so the hardware and the original program can be read, and they are not part of the MIT grant. FruitNet images, including the ten previews, remain CC BY 4.0 and must be attributed to Meshram and Patil.
