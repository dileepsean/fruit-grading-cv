"""End-to-end view of one fruit image: preprocess, segment, featurise, draw."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fruitcv.config import DILATION_RADIUS, IMAGE_SIZE, MEDIAN_KSIZE
from fruitcv.features import colour_features, wavelet_features
from fruitcv.preprocess import as_rgb_uint8, preprocess
from fruitcv.segment import apply_mask, overlay_mask, segment


@dataclass
class ProcessedImage:
    rgb: np.ndarray
    preprocessed: np.ndarray
    mask: np.ndarray
    masked: np.ndarray
    overlay: np.ndarray
    subbands: dict[str, np.ndarray]
    features: np.ndarray
    appendix_scalar: float
    segmentation: dict


def process_image(
    image: np.ndarray,
    *,
    size: int = IMAGE_SIZE,
    median_ksize: int = MEDIAN_KSIZE,
    dilation_radius: int = DILATION_RADIUS,
    equalize: str = "luminance",
    with_display: bool = True,
) -> ProcessedImage:
    """Run the thesis pipeline on one RGB or grayscale image.

    ``with_display=False`` skips the contour overlay and the 8-bit sub-band
    images. Training uses that path; the demo does not.
    """
    rgb = as_rgb_uint8(image)
    preprocessed = preprocess(rgb, size=size, median_ksize=median_ksize, equalize=equalize)
    mask, info = segment(preprocessed, dilation_radius=dilation_radius)
    masked = apply_mask(preprocessed, mask)
    features, appendix_scalar, subbands = _features_from_masked(
        masked, mask, make_display=with_display
    )
    overlay = overlay_mask(preprocessed, mask) if with_display else preprocessed
    return ProcessedImage(
        rgb=rgb,
        preprocessed=preprocessed,
        mask=mask,
        masked=masked,
        overlay=overlay,
        subbands=subbands,
        features=features,
        appendix_scalar=appendix_scalar,
        segmentation=info,
    )


def _features_from_masked(
    masked: np.ndarray,
    mask: np.ndarray,
    *,
    make_display: bool,
) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
    db1_vector, sym4_vector, appendix_scalar, subbands = wavelet_features(
        masked, make_display=make_display
    )
    colour = colour_features(masked, mask)
    fraction = float(np.count_nonzero(mask)) / float(mask.size)
    features = np.concatenate(
        [db1_vector, sym4_vector, colour, np.array([fraction], dtype=np.float64)]
    )
    return features.astype(np.float64), float(appendix_scalar), subbands


def featurize_path(path_str: str):
    """Worker entry point. Returns ``("ok", features, scalar)`` or ``("err", path, message)``."""
    import cv2

    try:
        bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if bgr is None:
            return ("err", path_str, "imread returned None")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed = process_image(rgb, with_display=False)
        return (
            "ok",
            processed.features.astype(np.float32),
            np.float32(processed.appendix_scalar),
        )
    except Exception as exc:  # noqa: BLE001 — reported to the parent process
        return ("err", path_str, repr(exc))
