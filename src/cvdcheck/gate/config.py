"""All thresholds of the chart gate, in one place.

Every value is an initial, reasoned value. Changes must be justified by the
evaluation (evaluation/evaluate_gate.py) and recorded in docs/DESIGN_chart_gate.md.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ImageLimits:
    """Limits checked before any analysis."""

    max_file_bytes: int = 20 * 1024 * 1024
    min_side_px: int = 64  # smaller than this, no chart can be read
    max_pixels: int = 40_000_000  # guard against decompression bombs
    transparent_background: tuple = (255, 255, 255)  # alpha is composited on white


@dataclass(frozen=True)
class GateConfig:
    """Thresholds of the chart gate."""

    # Resolution. Analysed at native size up to this long side: downscaling
    # blends thin coloured lines with the background and erases their colour.
    analysis_max_side_px: int = 2000

    # Colour histogram: 4 bits per channel -> 16^3 = 4096 bins.
    quant_bits: int = 4

    # Core features (F1-F3). Each one passes or fails.
    top_k_bins: int = 32
    f1_min_coverage: float = 0.90
    f2_min_largest_share: float = 0.35
    f3_min_flat_ratio: float = 0.85
    flat_tolerance: int = 12  # max per-channel range in a 3x3 patch (0-255)

    # Supporting feature (F4): long dark neutral lines, i.e. axes. Adds points only.
    f4_min_axis_fraction: float = 0.40
    f4_neutral_max_range: int = 25
    f4_neutral_max_gray: int = 160
    f4_weight: float = 0.10

    # Chart score = passed core features / 3 + f4_weight if axes. 0.60 = at least 2 of 3.
    min_chart_score: float = 0.60

    # Colour clusters.
    cluster_floor_share: float = 0.0002  # histogram bins under 0.02 % are noise, never clustered
    link_delta_e: float = 3.0  # CIEDE2000 under which two colours are the same
    chroma_min: float = 12.0  # CIELAB chroma under which a colour is neutral

    # Which clusters are categories (see gate/clusters.py: select_categories).
    min_category_share: float = 0.0003  # absolute floor, share of the whole image
    min_category_fraction: float = 0.02  # relative floor, share of the coloured area

    merge_delta_e: float = 5.0  # CIEDE2000: clusters closer than this are one colour (as in extract.py)

    # Blend filter: anti-aliasing mixtures between two larger clusters.
    blend_tolerance_rgb: float = 12.0
    blend_max_share_ratio: float = 0.5  # used by extract.py (do not change: validated there)
    # The detector uses a looser ratio: at 0.8 a JPEG blend up to 80 % of a parent's size
    # is dropped. Measured on the corpus: 0.5 -> 398/414, 0.8 -> 401/414.
    detect_blend_max_share_ratio: float = 0.8

    # Category counting.
    min_categories: int = 2
    max_categories: int = 7
    continuous_max_clusters: int = 12
    chain_nn_delta_e: float = 10.0  # median nearest-neighbour dE below this = chain