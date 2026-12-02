"""2-D discrete wavelet features, plus colour statistics.

Thesis prose (Ch. III §§3.1 and 3.6.2.1.8): one-level 2-D DWT, then energy
and variance of each of the four sub-bands, concatenated. The wavelet family
is not named in the prose.

Appendix image-processing listing, which is the runnable fragment:

    [A H V D] = dwt2(d, 'db1');
    [C, S] = wavedec2(d, 2, 'sym4');
    [Ea, Eh, Ev, Ed] = wenergy2(C, S);
    s1 = std2(A); ... 
    feat = [Ea Eh Ev Ed s1 s2 s3 s4];

The SVM / KNN / RF scripts then keep only ``mean`` of the level-2 vertical
energy vector from ``wenergy2``. That scalar is what the stored ``FG.txt`` /
``FR.txt`` files contain. It is returned here as ``appendix_scalar`` and is
not part of the main feature vector.

``dwt2`` and ``wavedec2`` require a 2-D matrix. The appendix passes the
masked RGB array ``d``, which those functions reject. This reimplementation
converts the masked fruit to grayscale before the transform and keeps colour
as its own feature group, which the thesis does not define as a vector but
which this demo is asked to include.

Energy matches ``wenergy2``: each sub-band's percentage of the total squared
energy. Variance is the population variance of the sub-band coefficients
(the prose asks for variance; the appendix stores ``std2`` of the db1 bands).
"""

from __future__ import annotations

import cv2
import numpy as np
import pywt

DB1_BANDS = ("A", "H", "V", "D")
SYM4_BANDS = ("A2", "H2", "V2", "D2", "H1", "V1", "D1")
COLOUR_NAMES = (
    "mean_R",
    "mean_G",
    "mean_B",
    "std_R",
    "std_G",
    "std_B",
    "mean_H",
    "mean_S",
    "mean_V",
    "std_V",
)

DB1_ENERGY_NAMES = tuple(f"db1_energy_{band}" for band in DB1_BANDS)
DB1_VARIANCE_NAMES = tuple(f"db1_variance_{band}" for band in DB1_BANDS)
SYM4_ENERGY_NAMES = tuple(f"sym4_energy_{band}" for band in SYM4_BANDS)
SYM4_VARIANCE_NAMES = tuple(f"sym4_variance_{band}" for band in SYM4_BANDS)

FEATURE_NAMES = (
    DB1_ENERGY_NAMES
    + DB1_VARIANCE_NAMES
    + SYM4_ENERGY_NAMES
    + SYM4_VARIANCE_NAMES
    + COLOUR_NAMES
    + ("mask_fraction",)
)

# Slices of the combined vector returned by `feature_vector`.
FEATURE_SLICES = {
    "db1": slice(0, 8),
    "sym4": slice(8, 22),
    "colour": slice(22, 32),
    "combined": slice(0, len(FEATURE_NAMES)),
}


def _gray(masked_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(masked_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)


def energy_and_variance(bands: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Percentage energy (sums to 100) and population variance of each band."""
    squares = []
    variances = []
    for band in bands:
        values = np.asarray(band, dtype=np.float64)
        squares.append(float(np.sum(values * values)))
        variances.append(float(np.var(values)))
    total = float(sum(squares))
    if total <= 0.0:
        energy = np.zeros(len(bands), dtype=np.float64)
    else:
        energy = np.array([100.0 * value / total for value in squares], dtype=np.float64)
    return energy, np.asarray(variances, dtype=np.float64)


def db1_subbands(gray: np.ndarray) -> dict[str, np.ndarray]:
    """Single-level Haar / Daubechies-1 analysis, matching ``dwt2(d,'db1')``."""
    approximation, (horizontal, vertical, diagonal) = pywt.dwt2(gray, "db1")
    return {"A": approximation, "H": horizontal, "V": vertical, "D": diagonal}


def sym4_subbands(gray: np.ndarray) -> dict[str, np.ndarray]:
    """Two-level Symlet-4 analysis, matching ``wavedec2(d,2,'sym4')``."""
    coeffs = pywt.wavedec2(gray, "sym4", level=2)
    approximation = coeffs[0]
    horizontal_2, vertical_2, diagonal_2 = coeffs[1]
    horizontal_1, vertical_1, diagonal_1 = coeffs[2]
    return {
        "A2": approximation,
        "H2": horizontal_2,
        "V2": vertical_2,
        "D2": diagonal_2,
        "H1": horizontal_1,
        "V1": vertical_1,
        "D1": diagonal_1,
    }


def colour_features(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean and spread of colour on fruit pixels.

    Channels are scaled to 0–1. Hue is the circular mean of the OpenCV hue
    (0–179 maps onto a full turn), also scaled to 0–1.
    """
    foreground = mask > 0
    if int(np.count_nonzero(foreground)) < 10:
        foreground = np.ones(mask.shape, dtype=bool)
    pixels = rgb[foreground].astype(np.float64) / 255.0
    means = pixels.mean(axis=0)
    stds = pixels.std(axis=0)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0][foreground].astype(np.float64)
    saturation = hsv[:, :, 1][foreground].astype(np.float64) / 255.0
    value = hsv[:, :, 2][foreground].astype(np.float64) / 255.0
    angle = hue * (np.pi / 90.0)  # OpenCV hue 0–179 -> radians
    hue_mean = float(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()))
    hue_unit = (hue_mean % (2.0 * np.pi)) / (2.0 * np.pi)
    return np.array(
        [
            means[0],
            means[1],
            means[2],
            stds[0],
            stds[1],
            stds[2],
            hue_unit,
            float(saturation.mean()),
            float(value.mean()),
            float(value.std()),
        ],
        dtype=np.float64,
    )


def subband_to_uint8(band: np.ndarray) -> np.ndarray:
    """Stretch a sub-band to 8-bit for display. This is not a feature."""
    values = np.asarray(band, dtype=np.float64)
    low, high = np.percentile(values, [1, 99])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.min(values)) if values.size else 0.0
        high = float(np.max(values)) if values.size else 1.0
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def wavelet_features(
    masked_rgb: np.ndarray,
    *,
    make_display: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, np.ndarray]]:
    """Return db1 features (8), sym4 features (14), the appendix scalar, and db1 images.

    db1 layout: four energies, then four variances, bands A, H, V, D.
    sym4 layout: seven energies, then seven variances, in ``SYM4_BANDS`` order.
    The appendix scalar is the mean of the two sym4 vertical-detail energies
    (levels 2 and 1), which is ``mean(Ev)`` from ``wenergy2``.
    """
    gray = _gray(masked_rgb)
    db1 = db1_subbands(gray)
    sym4 = sym4_subbands(gray)
    db1_energy, db1_variance = energy_and_variance([db1[name] for name in DB1_BANDS])
    sym4_energy, sym4_variance = energy_and_variance([sym4[name] for name in SYM4_BANDS])
    # SYM4_BANDS vertical details are V2 (index 2) and V1 (index 5).
    appendix_scalar = float(np.mean([sym4_energy[2], sym4_energy[5]]))
    db1_vector = np.concatenate([db1_energy, db1_variance])
    sym4_vector = np.concatenate([sym4_energy, sym4_variance])
    display = {name: subband_to_uint8(db1[name]) for name in DB1_BANDS} if make_display else {}
    return db1_vector, sym4_vector, appendix_scalar, display


def feature_vector(masked_rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Combined feature vector and the appendix one-dimensional baseline."""
    db1_vector, sym4_vector, appendix_scalar, _display = wavelet_features(masked_rgb)
    colour = colour_features(masked_rgb, mask)
    fraction = float(np.count_nonzero(mask)) / float(mask.size)
    combined = np.concatenate([db1_vector, sym4_vector, colour, np.array([fraction], dtype=np.float64)])
    if combined.shape != (len(FEATURE_NAMES),):
        raise RuntimeError(f"feature length {combined.shape} != {len(FEATURE_NAMES)}")
    return combined, appendix_scalar
