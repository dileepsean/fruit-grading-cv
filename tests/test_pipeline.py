"""Pipeline behaviour on synthetic images, with no dataset required."""

from __future__ import annotations

import numpy as np
import cv2

from fruitcv.features import FEATURE_NAMES, SYM4_BANDS
from fruitcv.pipeline import process_image
from fruitcv.preprocess import preprocess
from fruitcv.segment import fill_holes, segment


def _disk(background: tuple[int, int, int], fruit: tuple[int, int, int], size: int = 160) -> np.ndarray:
    image = np.full((size, size, 3), background, dtype=np.uint8)
    cv2.circle(image, (size // 2, size // 2), size // 5, fruit, thickness=-1)
    return image


def test_median_removes_a_single_bright_pixel():
    image = np.full((32, 32, 3), 40, dtype=np.uint8)
    image[16, 16] = (255, 255, 255)
    filtered = preprocess(image, size=32, median_ksize=3, equalize="none")
    assert filtered[16, 16, 0] < 80


def test_luminance_equalisation_stretches_a_flat_ramp():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = 30
    image[:, :, 1] = 30
    image[:, :, 2] = 30
    image[:, :32] = 20
    image[:, 32:] = 40
    # Resize is identity at size 64. Equalisation should widen the gap.
    out = preprocess(image, size=64, median_ksize=1, equalize="luminance")
    assert int(out[:, 40, 0].mean()) - int(out[:, 10, 0].mean()) > 40


def test_otsu_finds_a_dark_fruit_on_white_and_a_light_fruit_on_black():
    dark = _disk((245, 245, 245), (30, 50, 160))
    mask, info = segment(dark, dilation_radius=0)
    assert mask[80, 80] == 255
    assert mask[2, 2] == 0
    assert 0.05 < info["coverage"] < 0.5

    light = _disk((15, 15, 15), (220, 190, 40))
    mask, info = segment(light, dilation_radius=0)
    assert mask[80, 80] == 255
    assert mask[2, 2] == 0
    assert info["rule"]


def test_fill_holes_closes_a_ring():
    mask = np.zeros((40, 40), dtype=np.uint8)
    cv2.circle(mask, (20, 20), 12, 255, thickness=3)
    filled = fill_holes(mask)
    assert filled[20, 20] == 255
    assert filled[0, 0] == 0


def test_feature_vector_layout_and_energy():
    image = _disk((240, 240, 240), (180, 40, 30))
    processed = process_image(image)
    assert processed.features.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(processed.features))
    db1_energy = processed.features[:4]
    sym4_energy = processed.features[8:15]
    assert abs(db1_energy.sum() - 100.0) < 1e-6
    assert abs(sym4_energy.sum() - 100.0) < 1e-6
    # Appendix scalar is the mean of the two vertical-detail energies (V2, V1).
    vertical = np.mean([processed.features[8 + SYM4_BANDS.index("V2")], processed.features[8 + SYM4_BANDS.index("V1")]])
    assert abs(processed.appendix_scalar - vertical) < 1e-6
    assert set(processed.subbands) == {"A", "H", "V", "D"}
    assert processed.mask.shape == processed.preprocessed.shape[:2]
