"""Preprocessing stated in the thesis, Chapter III §§3.6.2 and 3.6.2.1.4.

Stated order: histogram equalisation, then a median filter on 3×3 or 5×5
windows. The appendix listing applies only ``medfilt2(..., [3 3])`` and does
not call histogram equalisation. This module follows the chapter order.
The default equalisation is on the luminance channel so hue is left intact.
"""

from __future__ import annotations

import cv2
import numpy as np

from fruitcv.config import IMAGE_SIZE, MEDIAN_KSIZE


def as_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Accept gray, RGB, or RGBA arrays and return contiguous RGB uint8."""
    if image is None:
        raise ValueError("image is None")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr
    else:
        raise ValueError(f"expected a gray or RGB image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def resize_rgb(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize to the square working resolution used for FruitNet (256×256).

    FruitNet processed images are already 256×256. Uploaded photographs are
    resized so wavelet energies stay on the same scale as training. The
    thesis camera resolutions (1200×1600, and a 680×420 crop mentioned only
    in the 2021 paper) are not reproduced.
    """
    rgb = as_rgb_uint8(rgb)
    height, width = rgb.shape[:2]
    if height == size and width == size:
        return rgb
    interpolation = cv2.INTER_AREA if height > size or width > size else cv2.INTER_LINEAR
    return cv2.resize(rgb, (size, size), interpolation=interpolation)


def histogram_equalize(rgb: np.ndarray, mode: str = "luminance") -> np.ndarray:
    """Contrast stretch.

    ``luminance`` equalises the Y channel in YCrCb (default).
    ``rgb`` equalises each channel independently, which shifts hue.
    ``none`` returns a copy.
    """
    rgb = as_rgb_uint8(rgb)
    if mode == "none":
        return rgb.copy()
    if mode == "rgb":
        planes = [cv2.equalizeHist(rgb[:, :, channel]) for channel in range(3)]
        return np.stack(planes, axis=2)
    if mode != "luminance":
        raise ValueError(f"unknown equalize mode {mode!r}")
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def median_filter(rgb: np.ndarray, ksize: int = MEDIAN_KSIZE) -> np.ndarray:
    """Per-channel median filter. ``ksize`` must be an odd integer, 3 or 5."""
    rgb = as_rgb_uint8(rgb)
    if ksize <= 1:
        return rgb.copy()
    if ksize % 2 == 0 or ksize < 3:
        raise ValueError("median ksize must be an odd integer >= 3")
    return cv2.medianBlur(rgb, ksize)


def preprocess(
    rgb: np.ndarray,
    *,
    size: int = IMAGE_SIZE,
    median_ksize: int = MEDIAN_KSIZE,
    equalize: str = "luminance",
) -> np.ndarray:
    """Resize, histogram-equalise, then median-filter."""
    resized = resize_rgb(rgb, size=size)
    equalized = histogram_equalize(resized, mode=equalize)
    return median_filter(equalized, ksize=median_ksize)
