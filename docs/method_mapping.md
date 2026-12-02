# What this code follows, and what it does not

The source notes are the January 2022 thesis chapters (Chapter III methods, Chapter IV results, the appendix listings) and Sean et al., *Current Journal of Applied Science and Technology* 40(36), 2021, DOI 10.9734/cjast/2021/v40i3631576. Where the chapter and the appendix differ, both are implemented or documented. Neither is silently “fixed” into a single story.

| Piece | Thesis chapter | Appendix listing | This repository |
|---|---|---|---|
| Order of preprocessing | Histogram equalisation, then a median filter on 3×3 or 5×5 windows | `medfilt2` with `[3 3]` only. No `histeq` | Equalise luminance (Y in YCrCb), then a 3×3 median on each channel. `equalize="rgb"` and `median_ksize=5` are available |
| Segmentation | Otsu, holes filled, dilation with a disk. Radius not given | Red channel `> 100`, or in one screenshot `rgb2gray(a)<160`, then `imfill` | Otsu on gray, red, saturation, and Lab *a*/*b*, both polarities. The kept component is the one that does not touch the frame border when such a component exists, because on FruitNet the largest region is often grass or a table. Holes filled, disk radius **5** |
| Wavelet family | “Single-level 2-D DWT”. Family not named | `dwt2(...,'db1')` and `wavedec2(...,2,'sym4')` | Both. db1 is one level. sym4 is two levels |
| Wavelet features in prose | Energy and variance of each sub-band, concatenated | Energies from `wenergy2` (sym4) and `std2` of the four db1 bands, in one 8-vector | Energy as a percentage of total squared energy (the `wenergy2` definition) and population variance of each sub-band |
| What the classifier scripts actually stored | — | `FG = mean(fV)` after `wenergy2`, one scalar per image, written to `FG.txt` / `FR.txt` | Reported as the feature set `appendix_scalar` |
| Colour vector | No separate colour-histogram vector is defined. Colour is the mature/immature *task* | HOG is present only as a commented-out line | Mean and standard deviation of R, G, B, plus hue, saturation, and value on the fruit pixels. This is an addition |
| DWT input | Segmented image | The masked RGB array `d` is passed to `dwt2` / `wavedec2`, which require a 2-D matrix | Grayscale of the masked RGB image |
| Classifiers | KNN (Euclidean), SVM, random forest, decision tree, ANN (back-propagation) | Calls `knn_main`, `svm_classification`, `random_forests_process`, `DECISION_tree_main`, `ann_process`. Bodies are not in the appendix | scikit-learn KNN (k = 5, Euclidean), RBF SVM (C = 1, balanced), random forest (100 trees, balanced subsample), decision tree (balanced), MLP (hidden layers 64 and 32, ReLU, Adam, balanced sample weights) |
| Split | Not stated for the five-way comparison. Table 3.6 is a storage-study fruit count | One demo uses `splitEachLabel(imds, 0.5)` and loops a single image | 20% of capture bursts held out, stratified by fruit and quality, seed 42. A burst is one clock-minute, or eight consecutive `IMG_####` frames. 5-fold group CV on the training bursts. An image-level split is kept only as a leakage check |
| Positive class | Tp, Tn, Fp, Fn are used. Which class is positive is not stated | Labels are written as 1 and 2 | Positive class is **bad / defect**. Sensitivity is defect recall. Specificity is good recall |
| Mature vs immature | A real task, with its own images | Separate mature/immature folders | **Not run.** FruitNet has no such labels. No pseudo-labels were created |
| Camera and conveyor | USB camera, Arduino Uno, PIC16F877A, five gear motors | MATLAB webcam capture, Arduino and PIC listings | Described in `hardware/README.md`. This program does not talk to hardware |

Images are resized to 256×256 because that is the FruitNet processed resolution and because wavelet energy depends on scale. The thesis quotes both a “25 megapixel” camera and a “1200×1600” frame, and the paper alone mentions a 680×420 crop. Those sizes are not reconstructed.

The disk radius, the classifier hyperparameters, the 80/20 split, the luminance equalisation, the colour features, and the foreground-fraction feature are choices of this reimplementation. They are recorded in `fruitcv/config.py` and in `results/fruitnet_metrics.json` after a run.
