from dataclasses import dataclass

import numpy as np
from skimage.color import lab2rgb

from .cvd import CVD_TYPES, as_rgb, pairwise_de, rgb_to_lab


@dataclass(frozen=True)
class RecolourResult:
    rgb: np.ndarray  # (H, W, 3) uint8, or (H, W, 4) if an alpha channel was given
    palette_before: np.ndarray  # (N, 3) uint8, original category colours
    palette_after: np.ndarray  # (N, 3) uint8, new colours in the same order
    separation_before: float  # Minimum CIEDE2000 separation across normal and CVD views
    separation_after: float  # Minimum CIEDE2000 separation after recolouring
    changed_pixels: int  # Number of pixels assigned to a category

    def __array__(self, dtype=None, copy=None):
        """Lets np.asarray(result) give the recoloured image (the pipeline relies on this)."""
        return np.array(self.rgb, dtype=dtype, copy=True) if copy else np.asarray(self.rgb, dtype=dtype)


def palette_separation(palette) -> float:
    """
    Return the minimum pairwise CIEDE2000 separation across normal
    vision and all supported colour vision deficiency simulations.
    """
    palette = as_rgb(palette)
    if len(palette) < 2:
        return float("inf")

    off_diagonal = ~np.eye(len(palette), dtype=bool)
    tables = [pairwise_de(palette)] + [pairwise_de(palette, cvd=cvd) for cvd in CVD_TYPES]
    return min(float(table[off_diagonal].min()) for table in tables)


def recolour(rgb, extraction, new_palette, alpha=None) -> RecolourResult:
    """
    Recolour image categories using a replacement palette.

    Fully assigned pixels are recoloured in CIELAB, while anti-aliased
    edge pixels are blended with the background using their weights.

    If provided, the original alpha channel is preserved.
    """
    image = _validate_image(rgb)
    original = as_rgb(extraction.palette)
    new = as_rgb(new_palette)

    if len(new) != len(original):
        raise ValueError(
            f"The replacement palette must have one colour per category "
            f"({len(original)}), got {len(new)}."
        )

    labels = _validate_labels(extraction.labels, image.shape[:2], len(original))
    weights = _weights(extraction, labels)

    if alpha is not None:
        alpha = np.asarray(alpha)
        if alpha.shape != image.shape[:2] or alpha.dtype != np.uint8:
            raise ValueError("alpha must be a uint8 array with shape (H, W).")

    shift = rgb_to_lab(new) - rgb_to_lab(original)                   # (N, 3)
    mask = labels >= 0
    background = getattr(extraction, "background", None)

    out = image.copy()
    if background is not None:
        full = mask & (weights >= 1.0)
        edge = mask & (weights < 1.0)
        lab = rgb_to_lab(image)
        lab[full] += shift[labels[full]]
        out[full] = _lab_to_uint8(lab[full])
        t = weights[edge][:, None]
        mixed = np.asarray(background, dtype=np.float64) + t * (new[labels[edge]] - np.asarray(background))
        out[edge] = np.round(np.clip(mixed, 0, 255)).astype(np.uint8)
    else:
        # Without background information, apply a weighted CIELAB shift to all assigned pixels
        lab = rgb_to_lab(image)
        lab[mask] += weights[mask][:, None] * shift[labels[mask]]
        out[mask] = _lab_to_uint8(lab[mask])
    if alpha is not None:
        out = np.dstack((out, alpha))

    return RecolourResult(
        rgb=out,
        palette_before=original,
        palette_after=new,
        separation_before=palette_separation(original),
        separation_after=palette_separation(new),
        changed_pixels=int(mask.sum()),
    )


def _validate_image(rgb) -> np.ndarray:
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 image with shape (H, W, 3).")
    return image


def _validate_labels(labels, shape, n_categories) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.shape != shape:
        raise ValueError("Extraction labels must match the image dimensions.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Extraction labels must be integer category IDs.")
    if np.any(labels < -1) or np.any(labels >= n_categories):
        raise ValueError("Extraction contains invalid category labels.")
    return labels


def _weights(extraction, labels) -> np.ndarray:
    weights = getattr(extraction, "weights", None)
    if weights is None:
        return (labels >= 0).astype(np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != labels.shape or np.any(weights < 0) or np.any(weights > 1):
        raise ValueError("Extraction weights must have the image shape and lie in [0, 1].")
    return np.where(labels >= 0, weights, 0.0)


def _lab_to_uint8(lab: np.ndarray) -> np.ndarray:
    """(N, 3) CIELAB -> (N, 3) uint8 sRGB, clipped to the displayable range."""
    rgb = lab2rgb(lab.reshape(-1, 1, 3)).reshape(-1, 3)
    return np.round(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)