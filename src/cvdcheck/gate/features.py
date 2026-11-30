"""Image statistics used by the chart gate.

Core features:
  F1  Colour coverage of the top-k histogram bins.
  F2  Share of the largest histogram bin.
  F3  Share of pixels in flat 3x3 neighbourhoods.

Supporting feature:
  F4  Detection of long, dark neutral lines such as chart axes.
"""

import numpy as np
from scipy import ndimage

from .config import GateConfig


def top_k_coverage(counts: np.ndarray, k: int) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    return float(np.sort(counts)[::-1][:k].sum() / total)


def largest_bin_share(counts: np.ndarray) -> float:
    total = counts.sum()
    return float(counts.max() / total) if total else 0.0


def flat_pixel_ratio(rgb: np.ndarray, tolerance: int) -> float:
    """Calculate the share of pixels whose 3x3 neighbourhood varies by at most the tolerance per channel."""
    values = rgb.astype(np.int16)
    window = (3, 3, 1)
    spread = (
        ndimage.maximum_filter(values, size=window, mode="nearest")
        - ndimage.minimum_filter(values, size=window, mode="nearest")
    )
    return float(np.all(spread <= tolerance, axis=-1).mean())


def _neutral_dark_mask(rgb: np.ndarray, cfg: GateConfig) -> np.ndarray:
    values = rgb.astype(np.int16)
    spread = values.max(axis=-1) - values.min(axis=-1)
    gray = values.mean(axis=-1)
    return (spread <= cfg.f4_neutral_max_range) & (gray <= cfg.f4_neutral_max_gray)


def _longest_run_per_row(mask: np.ndarray) -> np.ndarray:
    """Find the longest consecutive sequence of True values in each row."""
    longest = np.zeros(mask.shape[0], dtype=int)
    for i, row in enumerate(mask):
        if row.any():
            padded = np.concatenate(([0], row.astype(np.int8), [0]))
            edges = np.flatnonzero(np.diff(padded))  # run starts, then run ends
            longest[i] = int((edges[1::2] - edges[::2]).max())
    return longest


def has_axis_lines(rgb: np.ndarray, cfg: GateConfig) -> bool:
    """True if some row or column is made of dark neutral pixels over a large fraction."""
    mask = _neutral_dark_mask(rgb, cfg)
    height, width = mask.shape
    horizontal = _longest_run_per_row(mask).max() >= cfg.f4_min_axis_fraction * width
    vertical = _longest_run_per_row(mask.T).max() >= cfg.f4_min_axis_fraction * height
    return bool(horizontal or vertical)