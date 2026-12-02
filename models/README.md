# Saved weights

`defect_classifier.joblib` is the ANN (MLP) pipeline from `scripts/train_evaluate.py`, combined features, fit on the FruitNet training bursts only. On the held-out bursts its accuracy is 91.1% (sensitivity 87.1%, specificity 93.5%, defect F1 88.2%, n = 3043). `model_card.json` repeats that card.

These weights are not the MATLAB model from the thesis. If this directory has no `.joblib` yet, run the training script after downloading FruitNet. The Gradio app loads the joblib at startup and does not download the dataset.
