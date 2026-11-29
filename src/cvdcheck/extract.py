"""Colour extraction: find the categorical colours of a chart and assign every pixel. Owner: Hanna

Input : (H, W, 3) uint8 RGB, already validated (transparency composited on white).

Output: Extraction
    palette  (N, 3)  category colours, largest first
    shares   (N,)    fraction of the image covered by each category
    labels   (H, W)  category index of each pixel, -1 if it belongs to no category
    weights  (H, W)  how much of its category a pixel contains, from 0 to 1:
                     1 for category pixels, a fraction for anti-aliased edges that
                     mix the background with one category, 0 for everything else.

Why weights: an edge pixel is a mix of background and category. Shifting it by the
full category shift turns the background into a tinted halo; not shifting it leaves
the old colour as a ring. Shifting it by its category fraction keeps the edge smooth.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .cvd import ciede2000
from .gate.clusters import Cluster, _connected_labels, build_clusters, drop_blend_clusters
from .gate.colour import quantise_index, rgb_to_lab
from .gate.config import GateConfig


# A category lying within this distance (RGB, 0-255 units) of the straight line from the
# background to another category is a background/line mix, not a series colour.
# Measured on the ground-truth palettes: the false blend has residual 8.5, while the closest
# real colour is at 27.0. 15 sits between the two.
BLEND_LINE_TOLERANCE = 15.0


# Ghost clusters (lossless images): at high resolution the dark outline of a bar or the
# anti-aliased border between two touching categories leaves tiny clusters such as
# (0, 140, 102) = green mixed with black. A cluster is a ghost if it lies within
# GHOST_TOLERANCE (RGB units) of the segment between ANY two other clusters (grey and black
# included) and is at most GHOST_MAX_SHARE_RATIO times the size of the smaller of the two.
# Measured on the corpus: PNG charts with the right colour count 171 -> 175 of 180
# (all the dpi 200 failures), nothing else changes.
# A mix of red and black is also what a dark-red marker looks like (Oceania, 0.00048 of the
# image), and geometry cannot tell them apart. Size can: ghosts stay at the 0.0001 floor,
# so only clusters under GHOST_MAX_SHARE are tested.
GHOST_TOLERANCE = 12.0
GHOST_MAX_SHARE_RATIO = 0.1
GHOST_MAX_SHARE = 0.0003


@dataclass(frozen=True)
class ExtractConfig:
    """Configuration for categorical colour extraction."""

    min_colours: int = 2
    max_colours: int = 7

    # Smallest share of the image a category may cover, for lossless images (PNG).
    # Low enough to keep a small marker such as Oceania (0.00023 of the image).
    min_share: float = 0.0001

    # Same threshold for JPEG input. JPEG noise makes specks of 0.0001 to 0.0003 that
    # would become fake categories, so JPEG keeps the higher value.
    min_share_jpeg: float = 0.0003

    # A colour joins its nearest category (full weight) if CIE76 distance <= this.
    assign_distance: float = 8.0

    # Categories closer than this (CIEDE2000) are one colour. Absorbs JPEG noise.
    # Checked on the 6 ground-truth palettes: the closest real pair is 14.1, so 5 never merges them.
    merge_delta_e: float = 5.0

    # Edge pixels: anti-aliasing mixes sRGB values linearly, so a mix of background and a
    # category lies on a straight line in RGB. A colour within this distance (0-255 units,
    # Euclidean) of that line is a mix. 6 covers rounding and mild JPEG noise.
    blend_residual: float = 6.0

    # Edge pixels with a weight below this are treated as background (no shift).
    blend_min_weight: float = 0.05

    # Reuse the gate's clustering parameters, so the category count matches the gate's.
    gate: GateConfig = field(default_factory=GateConfig)


class ExtractionError(Exception):
    """Raised when an image cannot provide a usable categorical palette."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Extraction:
    """Extracted palette, category shares, and per-pixel labels and weights."""

    palette: np.ndarray  # (N, 3), uint8, largest category first
    shares: np.ndarray  # (N,), fraction of all image pixels
    labels: np.ndarray  # (H, W), category index or -1
    weights: Optional[np.ndarray] = None  # (H, W), float in [0, 1]; None means 1 where labelled
    background: Optional[np.ndarray] = None  # (3,), float RGB of the background (for edge pixels)

    @property
    def n(self) -> int:
        return len(self.palette)


def _validate_config(cfg: ExtractConfig) -> None:
    """Validate extraction and clustering parameters."""

    if not isinstance(cfg, ExtractConfig):
        raise TypeError("cfg must be an ExtractConfig instance.")

    if (
        isinstance(cfg.min_colours, bool)
        or not isinstance(cfg.min_colours, (int, np.integer))
        or isinstance(cfg.max_colours, bool)
        or not isinstance(cfg.max_colours, (int, np.integer))
    ):
        raise ValueError("min_colours and max_colours must be integers.")

    if cfg.min_colours < 2 or cfg.max_colours < cfg.min_colours:
        raise ValueError("Expected 2 <= min_colours <= max_colours.")

    for name in ("min_share", "min_share_jpeg"):
        value = getattr(cfg, name)
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be in the interval (0, 1].")

    for name in ("assign_distance", "merge_delta_e", "blend_residual"):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    if not np.isfinite(cfg.blend_min_weight) or not 0 <= cfg.blend_min_weight < 1:
        raise ValueError("blend_min_weight must be in the interval [0, 1).")

    gate = cfg.gate
    if not isinstance(gate, GateConfig):
        raise TypeError("cfg.gate must be a GateConfig instance.")

    if (
        isinstance(gate.quant_bits, bool)
        or not isinstance(gate.quant_bits, (int, np.integer))
        or not 1 <= gate.quant_bits <= 8
    ):
        raise ValueError("gate.quant_bits must be an integer between 1 and 8.")

    if not np.isfinite(gate.link_delta_e) or gate.link_delta_e < 0:
        raise ValueError("gate.link_delta_e must be finite and non-negative.")

    if not np.isfinite(gate.blend_tolerance_rgb) or gate.blend_tolerance_rgb < 0:
        raise ValueError("gate.blend_tolerance_rgb must be finite and non-negative.")

    if not np.isfinite(gate.blend_max_share_ratio) or not 0 < gate.blend_max_share_ratio <= 1:
        raise ValueError("gate.blend_max_share_ratio must be in the interval (0, 1].")

    if not np.isfinite(gate.chroma_min) or gate.chroma_min < 0:
        raise ValueError("gate.chroma_min must be finite and non-negative.")


def _validate_image(rgb: np.ndarray) -> np.ndarray:
    """Validate an already decoded RGB image."""

    image = np.asarray(rgb)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ExtractionError("INVALID_IMAGE", "Expected an RGB image with shape (height, width, 3).")

    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ExtractionError("INVALID_IMAGE", "The image must have non-zero height and width.")

    if image.dtype != np.uint8:
        raise ExtractionError("INVALID_IMAGE", "Expected RGB pixel values with dtype uint8.")

    return image


def extract_palette(rgb: np.ndarray, cfg: ExtractConfig = ExtractConfig(), lossy: bool = False) -> Extraction:
    """
    Extract categorical colours and assign image pixels to them.

    Raises ExtractionError if the number of categories is outside [min_colours, max_colours].

    lossy=True (JPEG input) turns off the chroma guard of the blend filter. On a lossless
    image a tiny marker lying between an axis grey and white is a real category and the
    guard keeps it (Oceania, share 0.00048). On a JPEG the same rule keeps compression
    ghosts as extra categories (rainbow pie q50: 6 colours instead of 5).
    """

    _validate_config(cfg)
    image = _validate_image(rgb)

    gate = cfg.gate
    levels = 1 << gate.quant_bits

    index = quantise_index(image, gate.quant_bits)
    counts = np.bincount(index.ravel(), minlength=levels ** 3)

    share_floor = cfg.min_share_jpeg if lossy else cfg.min_share
    clusters = build_clusters(image, index, counts, share_floor, gate.link_delta_e)
    clusters = drop_blend_clusters(
        clusters,
        gate.blend_tolerance_rgb,
        gate.blend_max_share_ratio,
        None if lossy else gate.chroma_min,
    )

    categories = [cluster for cluster in clusters if cluster.chroma >= gate.chroma_min]
    categories = _merge_close(categories, cfg.merge_delta_e)
    if not lossy:
        categories = _drop_ghost_clusters(categories, clusters, GHOST_TOLERANCE, GHOST_MAX_SHARE_RATIO,
                                          GHOST_MAX_SHARE)

    # JPEG ringing can leave a background/line mix as a category, e.g. (233, 254, 233).
    keep = _drop_background_blends([c.rgb for c in categories], _background_rgb(image))
    categories = [c for c, k in zip(categories, keep) if k]

    n_categories = len(categories)
    if not cfg.min_colours <= n_categories <= cfg.max_colours:
        raise ExtractionError(
            "CATEGORY_COUNT",
            f"Found {n_categories} categories; expected {cfg.min_colours} to {cfg.max_colours}.",
        )

    # _merge_close returns clusters sorted by descending share; the filter keeps that order.
    palette = np.clip(np.rint(np.array([c.rgb for c in categories])), 0, 255).astype(np.uint8)
    shares = np.asarray([c.share for c in categories], dtype=np.float64)

    background = _background_rgb(image)
    labels, weights = _assign_pixels(
        image,
        palette,
        cfg.assign_distance,
        background_rgb=background,
        blend_residual=cfg.blend_residual,
        blend_min_weight=cfg.blend_min_weight,
    )

    return Extraction(
        palette=palette,
        shares=shares,
        labels=labels,
        weights=weights,
        background=background,
    )


def extract_colours(rgb: np.ndarray, is_jpeg: bool = False) -> Extraction:
    """Entry point used by the pipeline: the image is already RGB; only lossy/lossless matters."""
    return extract_palette(rgb, lossy=is_jpeg)


def _merge_close(categories, max_de):
    """Merge categories whose colours are within max_de (CIEDE2000); area-weighted mean colour."""
    if len(categories) < 2:
        return categories

    lab = np.array([c.lab for c in categories])
    groups = _connected_labels(ciede2000(lab[:, None, :], lab[None, :, :]) <= max_de)

    merged = []
    for group in np.unique(groups):
        members = [c for c, g in zip(categories, groups) if g == group]
        weights = np.array([c.share for c in members])
        total = weights.sum()
        merged.append(Cluster(
            share=float(total),
            rgb=(weights[:, None] * np.array([c.rgb for c in members])).sum(axis=0) / total,
            lab=(weights[:, None] * np.array([c.lab for c in members])).sum(axis=0) / total,
        ))
    return sorted(merged, key=lambda c: c.share, reverse=True)


def _drop_ghost_clusters(categories, anchors, tolerance, max_share_ratio, max_share=1.0):
    """Remove categories that are tiny mixes of two larger clusters (see GHOST_TOLERANCE).

    Only clusters covering less than `max_share` of the image are candidates.
    """
    kept = []
    for cluster in categories:
        ghost = False
        if cluster.share >= max_share:
            kept.append(cluster)
            continue
        others = [a for a in anchors if a is not cluster]
        for i, first in enumerate(others):
            for second in others[i + 1:]:
                direction = second.rgb - first.rgb
                length_sq = float(direction @ direction)
                if length_sq < 1e-9 or cluster.share > max_share_ratio * min(first.share, second.share):
                    continue
                t = float((cluster.rgb - first.rgb) @ direction) / length_sq
                if 0.03 < t < 0.97 and np.linalg.norm(first.rgb + t * direction - cluster.rgb) <= tolerance:
                    ghost = True
                    break
            if ghost:
                break
        if not ghost:
            kept.append(cluster)
    return kept


def _background_rgb(image: np.ndarray) -> np.ndarray:
    """RGB colour of the chart background: the most frequent colour along the image border."""

    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    colours, counts = np.unique(border, axis=0, return_counts=True)
    return colours[counts.argmax()].astype(np.float64)


def _drop_background_blends(categories_rgb, background_rgb, tolerance=BLEND_LINE_TOLERANCE):
    """Return a boolean mask, one entry per category: False for each category that lies on the
    straight RGB line from the background to another category (within tolerance, strictly
    between the two ends). Such a colour is a mix of background and a line, not a series colour.

    Returns an all-True mask for zero or one category, and when the background is degenerate.
    """

    rgb = np.asarray(categories_rgb, dtype=np.float64).reshape(-1, 3)
    bg = np.asarray(background_rgb, dtype=np.float64)
    keep = np.ones(len(rgb), dtype=bool)

    for i, colour in enumerate(rgb):
        for j, other in enumerate(rgb):
            if i == j:
                continue
            direction = other - bg
            length_sq = float(direction @ direction)
            if length_sq < 1e-9:
                continue
            t = float((colour - bg) @ direction) / length_sq
            if 0.05 < t < 0.95 and np.linalg.norm(bg + t * direction - colour) <= tolerance:
                keep[i] = False
                break
    return keep


def _label_colours(colours_rgb, palette_rgb, max_distance, background_rgb, blend_residual, blend_min_weight):
    """Label and weight each distinct colour. Returns (labels, weights), one value per colour.

    Rules, in order:
      line      the colour lies on the straight line (in RGB) from the background B to one
                category centre C_k, within blend_residual: it is B + t (C_k - B). Label k,
                weight t (exactly 1 for a category colour, a fraction on an edge).
                This is the right model for anti-aliasing, so an edge is always assigned to
                the category it is made of, never to a neighbouring category.
      near      otherwise, a colour within max_distance (CIE76) of its nearest category and
                not closer to the background: label it, weight 1. This absorbs JPEG noise
                inside a bar, which lies on no exact line.
      none      otherwise: label -1, weight 0 (background, text, axes).
    """
    rows = np.arange(len(colours_rgb))
    colours_lab = rgb_to_lab(colours_rgb / 255.0)
    centres_rgb = palette_rgb.astype(np.float64)
    centres_lab = rgb_to_lab(centres_rgb / 255.0)

    distance = np.linalg.norm(colours_lab[:, None, :] - centres_lab[None, :, :], axis=2)
    nearest = distance.argmin(axis=1)
    nearest_distance = distance[rows, nearest]

    if background_rgb is None:
        inside = nearest_distance <= max_distance
        return np.where(inside, nearest, -1), inside.astype(np.float64)

    background_lab = rgb_to_lab(background_rgb[None, :] / 255.0)[0]
    background_distance = np.linalg.norm(colours_lab - background_lab, axis=1)

    direction = centres_rgb - background_rgb                          # (K, 3)
    length_sq = (direction ** 2).sum(axis=1)                          # (K,)
    usable = length_sq > 1e-9
    t = ((colours_rgb[:, None, :] - background_rgb) * direction[None]).sum(axis=2)
    t = np.clip(t / np.where(usable, length_sq, 1.0), 0.0, 1.0)       # (U, K)
    on_line_point = background_rgb + t[:, :, None] * direction[None]
    residual = np.linalg.norm(colours_rgb[:, None, :] - on_line_point, axis=2)
    residual[:, ~usable] = np.inf

    best = residual.argmin(axis=1)
    best_residual = residual[rows, best]
    best_t = t[rows, best]

    line = (best_residual <= blend_residual) & (best_t >= blend_min_weight)
    near = ~line & (nearest_distance <= max_distance) & (background_distance > nearest_distance)

    labels = np.where(line, best, np.where(near, nearest, -1))
    weights = np.where(line, best_t, np.where(near, 1.0, 0.0))
    return labels, weights


def _assign_pixels(
    rgb: np.ndarray,
    palette_rgb: np.ndarray,
    max_distance: float,
    chunk_size: int = 250_000,
    background_rgb=None,
    blend_residual: float = 6.0,
    blend_min_weight: float = 0.05,
):
    """Label and weight every pixel. Returns (labels (H, W) int32, weights (H, W) float64).

    Works on distinct colours only, so large images stay fast. Processed in chunks to
    bound memory.
    """

    image = np.asarray(rgb)
    palette = np.asarray(palette_rgb, dtype=np.float64)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("rgb must have shape (height, width, 3).")
    if image.dtype != np.uint8:
        raise ValueError("rgb must have dtype uint8.")
    if palette.ndim != 2 or palette.shape[1] != 3 or len(palette) == 0:
        raise ValueError("palette_rgb must have shape (N, 3), with N >= 1.")
    if not np.all(np.isfinite(palette)):
        raise ValueError("palette_rgb must contain only finite values.")
    if not np.isfinite(max_distance) or max_distance < 0:
        raise ValueError("max_distance must be finite and non-negative.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    if background_rgb is not None:
        background_rgb = np.asarray(background_rgb, dtype=np.float64)
        if background_rgb.shape != (3,) or not np.all(np.isfinite(background_rgb)):
            raise ValueError("background_rgb must be a finite RGB triple.")

    flat = image.reshape(-1, 3)
    labels = np.full(len(flat), -1, dtype=np.int32)
    weights = np.zeros(len(flat), dtype=np.float64)

    for start in range(0, len(flat), chunk_size):
        end = min(start + chunk_size, len(flat))
        unique_colours, inverse = np.unique(flat[start:end], axis=0, return_inverse=True)
        chunk_labels, chunk_weights = _label_colours(
            unique_colours.astype(np.float64),
            palette,
            max_distance,
            background_rgb,
            blend_residual,
            blend_min_weight,
        )
        inverse = inverse.ravel()
        labels[start:end] = chunk_labels[inverse]
        weights[start:end] = chunk_weights[inverse]

    return labels.reshape(image.shape[:2]), weights.reshape(image.shape[:2])