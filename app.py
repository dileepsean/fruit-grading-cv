"""Upload a fruit photograph and see the defect decision.

The model is the FruitNet reimplementation saved by
``scripts/train_evaluate.py``. It is not the MATLAB model from the thesis,
and the number it prints is that file's held-out FruitNet score.
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

from fruitcv.config import IMAGE_SIZE
from fruitcv.pipeline import process_image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "defect_classifier.joblib"
CARD_PATH = ROOT / "models" / "model_card.json"
EXAMPLES = ROOT / "examples"


def _load():
    if not MODEL_PATH.exists():
        return None, None
    bundle = joblib.load(MODEL_PATH)
    card = {}
    if CARD_PATH.exists():
        card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    return bundle, card


BUNDLE, CARD = _load()


def _as_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.stack([image, image, image], axis=2)
    return image


def _scores(pipeline, features: np.ndarray) -> tuple[int, dict, str]:
    row = features.reshape(1, -1)
    classifier = pipeline.named_steps["clf"]
    classes = [int(value) for value in classifier.classes_]
    predicted = int(pipeline.predict(row)[0])
    probabilities = None
    how = "class probability"
    if hasattr(classifier, "predict_proba"):
        try:
            probabilities = np.asarray(pipeline.predict_proba(row)[0], dtype=np.float64)
        except Exception:
            probabilities = None
    if probabilities is None:
        decision = float(np.ravel(pipeline.decision_function(row))[0])
        if len(classes) > 1 and classes[1] != 1:
            decision = -decision
        p_bad = float(1.0 / (1.0 + np.exp(-decision)))
        probabilities = np.array([1.0 - p_bad, p_bad])
        classes = [0, 1]
        how = "logistic of the decision score, not a calibrated probability"
    named = {}
    for label, probability in zip(classes, probabilities):
        named["Good" if int(label) == 0 else "Defect"] = float(probability)
    return predicted, named, how


def _intro() -> str:
    if not CARD:
        return (
            "Train the demo model with `python scripts/train_evaluate.py` "
            "after downloading FruitNet. No weights are loaded."
        )
    test = CARD.get("test", {})
    accuracy = test.get("accuracy")
    accuracy_text = "n/a" if accuracy is None else f"{100 * accuracy:.1f}%"
    return (
        f"**{CARD.get('label', 'reimplementation on FruitNet')}.** "
        f"Demo weights: {CARD.get('classifier')} on {CARD.get('feature_set')} features, "
        f"held-out accuracy {accuracy_text} "
        f"(n test = {CARD.get('n_test', '—')}). "
        "That figure is from FruitNet, not from the 2022 thesis tables. "
        "Lime in the training set stands in for lemon. "
        "Mature versus immature is not a mode of this app."
    )


def grade(image):
    empty = (None, None, None, None, None, None, None, None, "Upload a fruit photograph.")
    if image is None:
        return empty
    if BUNDLE is None:
        return (*empty[:-1], "Model file models/defect_classifier.joblib is missing.")
    processed = process_image(image)
    vector = processed.features
    expected = BUNDLE.get("feature_names")
    if expected is not None and len(expected) != len(vector):
        return (*empty[:-1], f"Feature length {len(vector)} does not match the saved model.")
    predicted, named, how = _scores(BUNDLE["pipeline"], vector)
    decision = "Defect" if predicted == 1 else "Good"
    info = processed.segmentation
    note = (
        f"**{decision}.** Scores ({how}). "
        f"Working resolution {IMAGE_SIZE}×{IMAGE_SIZE}. "
        f"Segmentation: `{info['rule']}`, fruit covers {info['coverage']:.0%} of the frame "
        f"after a disk dilation of radius {info['dilation_radius']}. "
        "Sub-band pictures are a display stretch of the single-level db1 transform "
        "(A approximation, H horizontal, V vertical, D diagonal), not the raw coefficients."
    )
    mask = _as_rgb(processed.mask)
    return (
        named,
        processed.preprocessed,
        mask,
        processed.overlay,
        _as_rgb(processed.subbands["A"]),
        _as_rgb(processed.subbands["H"]),
        _as_rgb(processed.subbands["V"]),
        _as_rgb(processed.subbands["D"]),
        note,
    )


def build_demo() -> gr.Blocks:
    example_paths = []
    if EXAMPLES.is_dir():
        example_paths = sorted(str(path) for path in EXAMPLES.glob("*.jpg"))
    with gr.Blocks(title="Fruit grading — Good or Defect") as demo:
        gr.Markdown(
            """
# Fruit grading — Good or Defect

Computer-vision reimplementation of the pipeline in Dr. Y. Dileepsean's Ph.D. thesis
*Development of Computer Vision Classification System for Fruits* (ANGRAU, 2022):
luminance histogram equalisation, 3×3 median filter, Otsu segmentation with a disk
dilation, then 2-D wavelet energy and variance (`db1` one level and `sym4` two levels)
together with colour statistics.

Upload one fruit. The app returns Good or Defect, the segmentation mask, and the four
db1 sub-bands. It does not drive the original Arduino / PIC conveyor.
            """.strip()
        )
        gr.Markdown(_intro())
        with gr.Row():
            incoming = gr.Image(type="numpy", label="Fruit photograph", sources=["upload", "clipboard"])
            decision = gr.Label(label="Good or Defect", num_top_classes=2)
        note = gr.Markdown()
        run = gr.Button("Grade this fruit", variant="primary")
        with gr.Row():
            preprocessed = gr.Image(label="Preprocessed (equalise, then median)", interactive=False)
            mask = gr.Image(label="Segmentation mask", interactive=False)
            overlay = gr.Image(label="Fruit contour", interactive=False)
        gr.Markdown("### Single-level db1 sub-bands")
        with gr.Row():
            band_a = gr.Image(label="Approximation (A)", interactive=False)
            band_h = gr.Image(label="Horizontal (H)", interactive=False)
            band_v = gr.Image(label="Vertical (V)", interactive=False)
            band_d = gr.Image(label="Diagonal (D)", interactive=False)
        outputs = [decision, preprocessed, mask, overlay, band_a, band_h, band_v, band_d, note]
        run.click(grade, inputs=incoming, outputs=outputs)
        incoming.change(grade, inputs=incoming, outputs=outputs)
        if example_paths:
            gr.Examples(examples=example_paths, inputs=incoming, label="FruitNet examples (CC BY 4.0)")
        gr.Markdown(
            "Training data: FruitNet, Meshram & Patil 2022, CC BY 4.0, "
            "DOI [10.17632/b6fftwbr2v.3](https://doi.org/10.17632/b6fftwbr2v.3). "
            "Code licence: MIT. Thesis figures and the published paper are cited separately "
            "and are not part of the MIT grant."
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
