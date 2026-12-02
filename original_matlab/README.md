# MATLAB, Arduino, and PIC listings from the thesis appendix

These files are transcriptions of the appendix in the January 2022 final-submission Word chapter (`8 APPENDICIES.docx`). They are the author’s original listings, copied so a reader can see what the Python package is and is not claiming to run.

They are **not a working MATLAB project**:

- Paths point at a Windows folder (`C:\Matlab codes\Dileep\DEELIP\11`) and at class directories such as `Apple_Good_Dataset`.
- The image-processing loop is written `for ii=1:1`, so the pasted fragment visits a single image.
- `dwt2` and `wavedec2` are called on a three-channel array. Those functions expect a 2-D matrix.
- Classifier sections call `svm_classification`, `knn_main`, `random_forests_process`, `DECISION_tree_main`, and `ann_process`. The bodies of those helpers were **not** in the appendix and are not invented here.
- The camera script calls `rotate`, which is not defined in the paste, and the tenth snapshot is written from `img8` rather than `img10`.
- The Arduino sketch uses LCD pins 2 and 3 and also drives those pins as motor outputs.

Nothing in this folder was edited to make it execute. The Python reimplementation, and the places it follows the chapter instead of the appendix, is described in [`docs/method_mapping.md`](../docs/method_mapping.md).

## Files

| File | What it is |
|---|---|
| `appendix_source_from_chapter.txt` | The appendix transcription: Arduino sketch, PIC step list, webcam preview, ten-frame capture, image processing, and the KNN / SVM / forest wrappers |
| `matlab_image_processing_and_dwt.txt` | The image-processing fragment with `medfilt2`, the red-channel threshold, `dwt2(...,'db1')`, and `wavedec2(...,2,'sym4')` |
| `matlab_svm_classifier.txt` | The SVM wrapper that stores `mean` of the sym4 vertical energy into `FG.txt` / `FR.txt` and calls `svm_classification` |

The feature line in the image-processing fragment is:

```matlab
[A H V D]=dwt2(d,'db1');
[C,S] = wavedec2(d,2,'sym4');
[Ea,Eh,Ev,Ed] = wenergy2(C,S)
s1=std2(A); s2=std2(H); s3=std2(V); s4=std2(D);
feat=[Ea Eh Ev Ed s1 s2 s3 s4]
```

The SVM fragment keeps only:

```matlab
[C,S] = wavedec2(I,2,'sym4');
[Ea,Eh,fV,Ed] = wenergy2(C,S);
FG=mean(fV);
```

That one-number feature is the `appendix_scalar` column in the FruitNet comparison. The chapter prose asks for energy and variance of each sub-band. The Python package reports both, and it reports the scalar separately, so the two appendix behaviours stay visible.
