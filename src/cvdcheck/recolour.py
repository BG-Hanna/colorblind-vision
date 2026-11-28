"""Recolour chart categories using a colour-blind-friendly palette.

The module:
1. Selects a subset of Okabe-Ito colours.
2. Matches replacements to original categories using the Hungarian algorithm.
3. Shifts labelled pixels in CIELAB while preserving unlabelled pixels.
"""

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.color import lab2rgb

from .cvd import CVD_TYPES, as_rgb, pairwise_de, rgb_to_lab
from .palette import OKABE_ITO
from .score import score_palette


@dataclass(frozen=True)
class RecolourResult:
    rgb: np.ndarray
    palette_before: np.ndarray
    palette_after: np.ndarray
    separation_before: float
    separation_after: float
    changed_pixels: int

    def __array__(self, dtype=None, copy=None):
        """Allow NumPy to interpret the result as its recoloured image."""
        result = np.asarray(self.rgb, dtype=dtype)

        if copy is True:
            result = result.copy()

        return result


@dataclass(frozen=True)
class RecolourConfig:
    candidates: tuple = field(
        default_factory=lambda: tuple(OKABE_ITO.values())
    )
    max_categories: int = 7


def _validate_palette(palette):
    """Convert a palette to uint8 RGB and validate its dimensions."""
    result = as_rgb(palette)

    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError("Palette must have shape (n, 3).")

    if len(result) < 1:
        raise ValueError("Palette must contain at least one colour.")

    return result


def palette_separation(palette):
    """Return the worst minimum pairwise Delta E across normal and CVD views."""
    palette = _validate_palette(palette)

    if len(palette) < 2:
        return float("inf")

    off_diagonal = ~np.eye(len(palette), dtype=bool)

    # Normal vision and the three simulated CVD views.
    distances = [pairwise_de(palette)]

    distances.extend(
        pairwise_de(palette, cvd=cvd)
        for cvd in CVD_TYPES
    )

    return min(
        float(matrix[off_diagonal].min())
        for matrix in distances
    )


def choose_palette(original, cfg=RecolourConfig()):
    """Choose and match replacement colours to the original categories."""
    original = _validate_palette(original)

    if (
        not isinstance(cfg.max_categories, int)
        or isinstance(cfg.max_categories, bool)
        or cfg.max_categories < 2
    ):
        raise ValueError("max_categories must be an integer of at least 2.")

    n = len(original)

    if not 2 <= n <= cfg.max_categories:
        raise ValueError(
            f"Cannot recolour {n} categories; supported range is "
            f"2 to {cfg.max_categories}."
        )

    candidates = as_rgb(cfg.candidates)

    if candidates.ndim != 2 or candidates.shape[1] != 3:
        raise ValueError("Candidates must have shape (n, 3).")

    if len(candidates) < n:
        raise ValueError("Not enough candidate colours.")

    original_lab = rgb_to_lab(original)

    best_key = None
    best_palette = None
    best_separation = None

    for indices in combinations(range(len(candidates)), n):
        candidate = candidates[list(indices)]

        candidate_lab = rgb_to_lab(candidate)

        # Match each candidate to the closest original category.
        cost = _cross_delta_e(original_lab, candidate_lab)
        rows, cols = linear_sum_assignment(cost)

        separation = palette_separation(candidate)

        # Fairouz's score is a secondary quality criterion.
        quality = score_palette(candidate).score

        total_change = float(cost[rows, cols].sum())

        key = (
            separation,
            quality,
            -total_change,
        )

        if best_key is None or key > best_key:
            best_key = key
            best_palette = candidate[cols]
            best_separation = separation

    return best_palette, best_separation


def recolour(rgb, extraction, cfg=RecolourConfig(), alpha=None):
    """Recolour extracted categories while preserving unlabelled pixels."""
    rgb = np.asarray(rgb)

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 image with shape (H, W, 3).")

    original = _validate_palette(extraction.palette)
    labels = np.asarray(extraction.labels)

    if labels.shape != rgb.shape[:2]:
        raise ValueError("Extraction labels must match the image dimensions.")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Extraction labels must contain integer category IDs.")

    if np.any(labels < -1) or np.any(labels >= len(original)):
        raise ValueError("Extraction contains invalid category labels.")

    if alpha is not None:
        alpha = np.asarray(alpha)

        if alpha.shape != rgb.shape[:2] or alpha.dtype != np.uint8:
            raise ValueError("alpha must be a uint8 array with shape (H, W).")

    # A supplied palette must be applied exactly in category order.
    if isinstance(cfg, RecolourConfig):
        new_palette, separation_after = choose_palette(original, cfg)
    else:
        new_palette = _validate_palette(cfg)

        if len(new_palette) != len(original):
            raise ValueError(
                "The replacement palette must contain exactly "
                "one colour per original category."
            )

        separation_after = palette_separation(new_palette)

    # Calculate the CIELAB shift for each category.
    shift = rgb_to_lab(new_palette) - rgb_to_lab(original)

    mask = labels >= 0

    lab = rgb_to_lab(rgb)
    lab[mask] += shift[labels[mask]]

    out = rgb.copy()
    out[mask] = _lab_to_uint8(lab[mask])

    if alpha is not None:
        out = np.dstack((out, alpha))

    return RecolourResult(
        rgb=out,
        palette_before=original,
        palette_after=new_palette,
        separation_before=palette_separation(original),
        separation_after=separation_after,
        changed_pixels=int(mask.sum()),
    )


def _cross_delta_e(lab_a, lab_b):
    """Pairwise CIEDE2000 distances between two Lab palettes."""
    from .cvd import ciede2000

    return ciede2000(lab_a[:, None, :], lab_b[None, :, :])


def _lab_to_uint8(lab):
    """Convert CIELAB values to displayable uint8 RGB."""
    rgb = lab2rgb(lab.reshape(-1, 1, 3)).reshape(-1, 3)
    return np.round(
        np.clip(rgb, 0.0, 1.0) * 255
    ).astype(np.uint8)
