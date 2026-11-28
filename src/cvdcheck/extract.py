# extract.py - extract_colours(rgb, is_jpeg): palette, area fractions, per-pixel labels. Owner: Hanna

"""Extract categorical colours from a chart and assign pixels to them."""

from dataclasses import dataclass, field

import numpy as np

from .gate.colour import quantise_index, rgb_to_lab
from .cvd import ciede2000
from .gate.clusters import Cluster, _connected_labels, build_clusters, drop_blend_clusters
from .gate.config import GateConfig


@dataclass(frozen=True)
class ExtractConfig:
    """Configuration for categorical colour extraction."""

    min_colours: int = 2
    max_colours: int = 7

    # Minimum fraction of image pixels required for a category.
    # Lower than the gate threshold to retain small chart elements.
    min_share: float = 0.0003

    # Maximum CIE76 distance for assigning a pixel to a category.
    assign_distance: float = 25.0

    # Categories closer than this (CIEDE2000) count as one colour (JPEG noise).
    merge_delta_e: float = 5.0

    # Reuse the gate's clustering parameters.
    gate: GateConfig = field(default_factory=GateConfig)

class ExtractionError(Exception):
    """Raised when an image cannot provide a usable categorical palette."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Extraction:
    """Extracted palette, category shares and per-pixel category labels."""

    palette: np.ndarray  # (N, 3), uint8, largest category first
    shares: np.ndarray   # (N,), fraction of all image pixels
    labels: np.ndarray   # (H, W), category index or -1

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
        raise ValueError(
            "Expected 2 <= min_colours <= max_colours."
        )

    if not np.isfinite(cfg.min_share) or not 0 < cfg.min_share <= 1:
        raise ValueError("min_share must be in the interval (0, 1].")

    if not np.isfinite(cfg.assign_distance) or cfg.assign_distance < 0:
        raise ValueError("assign_distance must be finite and non-negative.")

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

    if (
        not np.isfinite(gate.blend_tolerance_rgb)
        or gate.blend_tolerance_rgb < 0
    ):
        raise ValueError(
            "gate.blend_tolerance_rgb must be finite and non-negative."
        )

    if (
        not np.isfinite(gate.blend_max_share_ratio)
        or not 0 < gate.blend_max_share_ratio <= 1
    ):
        raise ValueError(
            "gate.blend_max_share_ratio must be in the interval (0, 1]."
        )

    if not np.isfinite(gate.chroma_min) or gate.chroma_min < 0:
        raise ValueError("gate.chroma_min must be finite and non-negative.")


def _validate_image(rgb: np.ndarray) -> np.ndarray:
    """Validate an already decoded RGB image."""

    image = np.asarray(rgb)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ExtractionError(
            "INVALID_IMAGE",
            "Expected an RGB image with shape (height, width, 3).",
        )

    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ExtractionError(
            "INVALID_IMAGE",
            "The image must have non-zero height and width.",
        )

    if image.dtype != np.uint8:
        raise ExtractionError(
            "INVALID_IMAGE",
            "Expected RGB pixel values with dtype uint8.",
        )

    return image

def extract_palette(
    rgb: np.ndarray,
    cfg: ExtractConfig = ExtractConfig(),
    lossy: bool = False,
) -> Extraction:
    """
    Extract categorical colours and assign image pixels to them.

    Pixels farther than cfg.assign_distance from every category centre
    receive label -1, and so do pixels that are closer to the chart
    background (the dominant colour on the image border) than to any
    category, so a light category colour cannot swallow the background.
    Categories closer than cfg.merge_delta_e (CIEDE2000) are merged into one.

    lossy=True (JPEG input) turns off the chroma guard of the blend filter. On a lossless
    image a tiny marker lying between an axis grey and white is a real category and the
    guard keeps it (Oceania, share 0.00048). On a JPEG the same rule keeps compression
    ghosts as extra categories (rainbow pie q50: 6 colours instead of 5), so neutral
    clusters must stay free to absorb them.
    """

    _validate_config(cfg)
    image = _validate_image(rgb)

    gate = cfg.gate
    levels = 1 << gate.quant_bits

    index = quantise_index(image, gate.quant_bits)
    counts = np.bincount(index.ravel(), minlength=levels ** 3)

    clusters = build_clusters(
        image,
        index,
        counts,
        cfg.min_share,
        gate.link_delta_e,
    )

    clusters = drop_blend_clusters(
        clusters,
        gate.blend_tolerance_rgb,
        gate.blend_max_share_ratio,
        None if lossy else gate.chroma_min,
    )

    categories = [
        cluster for cluster in clusters
        if cluster.chroma >= gate.chroma_min
    ]

    categories = _merge_close(categories, cfg.merge_delta_e)

    n_categories = len(categories)

    if not cfg.min_colours <= n_categories <= cfg.max_colours:
        raise ExtractionError(
            "CATEGORY_COUNT",
            (
                f"Found {n_categories} categories; expected "
                f"{cfg.min_colours} to {cfg.max_colours}."
            ),
        )

    # _merge_close returns clusters sorted by descending area share.
    palette = np.clip(
        np.rint(np.array([cluster.rgb for cluster in categories])),
        0,
        255,
    ).astype(np.uint8)

    shares = np.asarray(
        [cluster.share for cluster in categories],
        dtype=np.float64,
    )

    centres_lab = rgb_to_lab(palette.astype(np.float64) / 255.0)

    labels = _assign_pixels(
        image,
        centres_lab,
        cfg.assign_distance,
        background_lab=_background_lab(image),
    )

    return Extraction(
        palette=palette,
        shares=shares,
        labels=labels,
    )


def extract_colours(
    rgb: np.ndarray,
    is_jpeg: bool = False,
) -> Extraction:
    """
    Compatibility wrapper for the integrated pipeline.

    The image is already decoded as RGB. Only the lossy/lossless distinction matters
    (see extract_palette).
    """
    return extract_palette(rgb, lossy=is_jpeg)

def _merge_close(categories, max_de):
    """Merge categories whose colours are within max_de of each other."""
    if len(categories) < 2:
        return categories
    lab = np.array([c.lab for c in categories])
    groups = _connected_labels(ciede2000(lab[:, None, :], lab[None, :, :]) <= max_de)
    merged = []
    for g in np.unique(groups):
        members = [c for c, k in zip(categories, groups) if k == g]
        w = np.array([c.share for c in members])
        total = w.sum()
        merged.append(Cluster(
            share=float(total),
            rgb=(w[:, None] * np.array([c.rgb for c in members])).sum(axis=0) / total,
            lab=(w[:, None] * np.array([c.lab for c in members])).sum(axis=0) / total,
        ))
    return sorted(merged, key=lambda c: c.share, reverse=True)

def _background_lab(image: np.ndarray) -> np.ndarray:
    """Lab colour of the chart background: the most frequent colour along the image border."""

    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    colours, counts = np.unique(border, axis=0, return_counts=True)
    background = colours[counts.argmax()].astype(np.float64) / 255.0
    return rgb_to_lab(background[None, :])[0]


def _assign_pixels(
    rgb: np.ndarray,
    centres_lab: np.ndarray,
    max_distance: float,
    chunk_size: int = 250_000,
    background_lab=None,
) -> np.ndarray:
    """
    Assign each pixel to its nearest category using CIE76 distance.

    Pixels outside max_distance receive -1.

    Processing chunks bounds temporary memory usage for large images.
    Unique colours are evaluated only once per chunk.
    """

    image = np.asarray(rgb)
    centres = np.asarray(centres_lab, dtype=np.float64)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("rgb must have shape (height, width, 3).")

    if image.dtype != np.uint8:
        raise ValueError("rgb must have dtype uint8.")

    if centres.ndim != 2 or centres.shape[1] != 3 or len(centres) == 0:
        raise ValueError("centres_lab must have shape (N, 3), with N >= 1.")

    if not np.all(np.isfinite(centres)):
        raise ValueError("centres_lab must contain only finite values.")

    if not np.isfinite(max_distance) or max_distance < 0:
        raise ValueError("max_distance must be finite and non-negative.")

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, (int, np.integer))
        or chunk_size < 1
    ):
        raise ValueError("chunk_size must be a positive integer.")

    flat = image.reshape(-1, 3)
    output = np.full(len(flat), -1, dtype=np.int32)

    for start in range(0, len(flat), chunk_size):
        end = min(start + chunk_size, len(flat))
        chunk = flat[start:end]

        unique_colours, inverse = np.unique(
            chunk,
            axis=0,
            return_inverse=True,
        )

        colours_lab = rgb_to_lab(
            unique_colours.astype(np.float64) / 255.0
        )

        distances = np.linalg.norm(
            colours_lab[:, None, :] - centres[None, :, :],
            axis=2,
        )

        nearest_distance = distances.min(axis=1)
        nearest_category = distances.argmin(axis=1)

        outside = nearest_distance > max_distance
        if background_lab is not None:
            # a pixel at least as close to the background as to any category is background
            background_distance = np.linalg.norm(colours_lab - background_lab, axis=1)
            outside |= background_distance <= nearest_distance
        nearest_category[outside] = -1

        output[start:end] = nearest_category[inverse]

    return output.reshape(image.shape[:2])