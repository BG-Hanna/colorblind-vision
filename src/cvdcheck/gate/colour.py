"""Colour primitives used by the gate.

If the team's score module already provides CIEDE2000 and Lab conversion, these
should be replaced by imports from it, so that there is one implementation.
"""

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab


def quantise_index(rgb: np.ndarray, bits: int) -> np.ndarray:
    """Integer histogram bin of each pixel, in [0, (2**bits)**3). Input (H, W, 3) uint8."""
    shift = 8 - bits
    levels = 1 << bits
    q = rgb.astype(np.int32) >> shift
    return (q[..., 0] * levels + q[..., 1]) * levels + q[..., 2]


def rgb_to_lab(rgb_unit: np.ndarray) -> np.ndarray:
    """(N, 3) RGB in [0, 1] -> (N, 3) CIELAB (D65)."""
    rgb_unit = np.asarray(rgb_unit, dtype=float).reshape(-1, 1, 3)
    return rgb2lab(np.clip(rgb_unit, 0.0, 1.0)).reshape(-1, 3)


def pairwise_delta_e(lab: np.ndarray) -> np.ndarray:
    """CIEDE2000 distance matrix of an (N, 3) array of Lab colours."""
    lab = np.asarray(lab, dtype=float)
    return deltaE_ciede2000(lab[:, None, :], lab[None, :, :])


def chroma(lab: np.ndarray) -> np.ndarray:
    """CIELAB chroma C* = sqrt(a^2 + b^2). Near zero for grey, black and white."""
    lab = np.asarray(lab, dtype=float)
    return np.hypot(lab[..., 1], lab[..., 2])