"""Central configuration for chart detection thresholds.

Threshold changes should be supported by evaluation results
(evaluation/evaluate_gate.py) and documented in docs/DESIGN_chart_gate.md.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ImageLimits:
    """Limits checked before any analysis."""

    max_file_bytes: int = 20 * 1024 * 1024
    min_side_px: int = 64  # Minimum image dimension in pixels
    max_pixels: int = 40_000_000  # Prevent decompression bombs
    transparent_background: tuple = (255, 255, 255)  # Background used for transparency


@dataclass(frozen=True)
class GateConfig:
    """Thresholds of the chart gate."""

    # Preserve thin coloured lines by analysing at native resolution when possible.
    analysis_max_side_px: int = 2000

    # 4 bits per channel produce 16^3 = 4096 histogram bins.
    quant_bits: int = 4

    # Core features (F1-F3). Each one passes or fails.
    top_k_bins: int = 32
    f1_min_coverage: float = 0.90
    f2_min_largest_share: float = 0.35
    f3_min_flat_ratio: float = 0.85
    flat_tolerance: int = 12  # max per-channel range in a 3x3 patch (0-255)

    # Supporting feature (F4): detects long, dark neutral lines such as axes.
    # Adds a bonus to the score but does not determine acceptance on its own.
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
    min_category_share: float = 0.0003  # Minimum share of the whole image
    min_category_fraction: float = 0.02  # Minimum share of the total coloured area

    merge_delta_e: float = 5.0 # Merge clusters closer than this CIEDE2000 distance

    # Remove anti-aliased colour mixtures between two larger clusters.
    blend_tolerance_rgb: float = 12.0
    blend_max_share_ratio: float = 0.5  
    detect_blend_max_share_ratio: float = 0.8 # More permissive threshold for chart detection

    # Category counting.
    min_categories: int = 2
    max_categories: int = 7
    continuous_max_clusters: int = 12
    chain_nn_delta_e: float = 10.0  # Below this median distance, clusters may form a gradient chain