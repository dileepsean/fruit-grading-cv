"""Otsu segmentation followed by the morphological steps named in Chapter III.

Chapter III §§3.6.2.1.4 and 3.6.2.1.6: adaptive / Otsu thresholding, holes
filled, then dilation with a disk structuring element. The disk radius is
not given; ``DILATION_RADIUS`` (default 5) is this reimplementation's choice.

The appendix listing does not use Otsu. It thresholds the red channel at 100
(``a(:,:,1)>100``) or, in one embedded screenshot, ``rgb2gray(a)<160``.
Those fixed thresholds are not the default here.

FruitNet photographs have uncontrolled backgrounds, unlike the conveyor's
dark chamber. Polarity (fruit darker or lighter than the background) and the
choice between the gray image and the saturation channel are selected by a
fixed score: a single central object covering roughly 5–80% of the frame.
The threshold itself remains Otsu's.
"""

from __future__ import annotations

import cv2
import numpy as np

from fruitcv.config import DILATION_RADIUS


def _component_mask(labels: np.ndarray, index: int) -> np.ndarray:
    return np.where(labels == index, 255, 0).astype(np.uint8)


def _select_component(mask: np.ndarray) -> np.ndarray:
    """Keep one Otsu component.

    On the conveyor the fruit is the only object. FruitNet frames often put
    the fruit on grass, a hand, or a tiled floor, and the largest Otsu region
    is then the background. Background regions touch the image border, so a
    component that stays inside the frame is preferred. The threshold is
    still Otsu's; only the component choice changes.
    """
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return binary
    height, width = binary.shape
    frame = float(height * width)
    candidates = []
    for index in range(1, count):
        x, y, box_w, box_h, area = (int(value) for value in stats[index])
        if area < 0.015 * frame:
            continue
        touches = x <= 1 or y <= 1 or (x + box_w) >= width - 1 or (y + box_h) >= height - 1
        solidity = area / float(max(box_w * box_h, 1))
        center_dist = float(
            np.hypot((y + box_h / 2) / height - 0.5, (x + box_w / 2) / width - 0.5)
        )
        area_frac = area / frame
        size_pref = 1.0 - min(abs(area_frac - 0.28) / 0.28, 1.0)
        score = size_pref + 0.6 * solidity - center_dist
        if touches:
            score -= 1.5
        candidates.append((score, index))
    if not candidates:
        # Every blob was tiny. Fall back to the largest label.
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return _component_mask(labels, keep)
    _score, keep = max(candidates, key=lambda item: item[0])
    return _component_mask(labels, keep)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes that are not connected to the image border."""
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    height, width = binary.shape
    padded = np.zeros((height + 2, width + 2), np.uint8)
    padded[1:-1, 1:-1] = binary
    flood_mask = np.zeros((height + 4, width + 4), np.uint8)
    cv2.floodFill(padded, flood_mask, (0, 0), 255)
    holes = np.where(padded == 0, 255, 0).astype(np.uint8)
    return cv2.bitwise_or(binary, holes[1:-1, 1:-1])


def dilate_disk(mask: np.ndarray, radius: int = DILATION_RADIUS) -> np.ndarray:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    if radius <= 0:
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(binary, kernel)


def _border_fraction(mask: np.ndarray) -> float:
    """Share of the frame border that the mask claims. Background usually claims it."""
    height, width = mask.shape
    if height < 2 or width < 2:
        return 0.0
    top = mask[0, :]
    bottom = mask[-1, :]
    left = mask[1:-1, 0]
    right = mask[1:-1, -1]
    border = np.concatenate([top, bottom, left, right])
    return float(np.count_nonzero(border)) / float(border.size)


def _candidate_score(mask: np.ndarray) -> float:
    area = float(np.count_nonzero(mask)) / float(mask.size)
    if area < 0.03 or area > 0.85:
        coverage_term = -1.0
    else:
        coverage_term = 1.0
    if area > 0.7:
        coverage_term -= 1.0
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return -2.0
    height, width = mask.shape
    center_dist = float(np.hypot(ys.mean() / height - 0.5, xs.mean() / width - 0.5))
    size_pref = 1.0 - min(abs(area - 0.25) / 0.25, 1.0)
    # A mask that runs along the border is the table or the grass, even when
    # its centroid sits in the middle of the frame.
    return coverage_term + size_pref - center_dist - 2.5 * _border_fraction(mask)


def _otsu_pair(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _threshold, bright = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = cv2.bitwise_not(bright)
    return bright, dark


def segment(
    rgb: np.ndarray,
    *,
    dilation_radius: int = DILATION_RADIUS,
) -> tuple[np.ndarray, dict]:
    """Return a uint8 mask (255 = fruit) and a small diagnostic dict.

    ``rgb`` is the already preprocessed image. The mask is the winning Otsu
    candidate after the largest connected component, hole filling, and disk
    dilation.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("segment expects an RGB image")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    # The chapter says Otsu and does not name the channel. The appendix uses
    # the red channel. Lab a and b are extra opponent channels so a red or
    # yellow fruit can separate from green grass, which is common in FruitNet
    # and was not the conveyor's dark chamber.
    channels = {
        "gray": gray,
        "saturation": saturation,
        "red": rgb[:, :, 0],
        "lab_a": lab[:, :, 1],
        "lab_b": lab[:, :, 2],
    }
    candidates: list[tuple[str, np.ndarray]] = []
    for channel_name, channel in channels.items():
        bright, dark = _otsu_pair(channel)
        candidates.append((f"{channel_name}>otsu", bright))
        candidates.append((f"{channel_name}<otsu", dark))

    prepared: list[tuple[float, str, np.ndarray]] = []
    for name, raw in candidates:
        core = fill_holes(_select_component(raw))
        prepared.append((_candidate_score(core), name, core))
    prepared.sort(key=lambda item: item[0], reverse=True)
    score, name, core = prepared[0]
    mask = dilate_disk(core, radius=dilation_radius)
    coverage = float(np.count_nonzero(mask)) / float(mask.size)
    info = {
        "rule": name,
        "score": float(score),
        "coverage": coverage,
        "dilation_radius": int(dilation_radius),
    }
    return mask, info


def apply_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero every pixel outside the fruit, as the appendix ``immultiply`` does."""
    out = rgb.copy()
    out[mask == 0] = 0
    return out


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (40, 200, 90)) -> np.ndarray:
    """Draw the fruit contour on a copy of ``rgb``."""
    canvas = rgb.copy()
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    found = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    cv2.drawContours(canvas, contours, -1, color, 2)
    return canvas
