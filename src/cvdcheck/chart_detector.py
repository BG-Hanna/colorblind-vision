"""Chart detector: decides whether a figure can be recoloured, and says why not.

Public API (what the rest of the app imports):
    detect(path)          -> GateResult      validates the file, then classifies it
    detect_array(rgb)     -> GateResult      classifies an already decoded RGB array

Decision cascade (each step can stop early):

    validate file            gate/validation.py   -> InvalidImageError (raised, not a verdict)
    core features F1-F3      gate/features.py
    chart score too low      -> NON_CHART
    colour clusters          gate/clusters.py
    blend filter             gate/clusters.py
    category selection       gate/clusters.py (chroma, absolute and relative share)
    count saturated clusters = categories n
    n > 12, or n > 7 and chain-like            -> UNSUPPORTED / continuous
    n == 0 (no coloured pixel at all)          -> NON_CHART / no colour
    n < 2                                      -> UNSUPPORTED / too few colours
    n > 7                                      -> UNSUPPORTED / too many categories
    otherwise                                  -> SUPPORTED

Only SUPPORTED figures go on to scoring and recolouring.

Run from the command line:
    python -m cvdcheck.chart_detector figure.png [--json]
"""

import argparse
import json
import sys

import numpy as np
from PIL import Image

from .extract import _background_rgb, _drop_background_blends, _merge_close
from .gate import features
from .gate.clusters import (Cluster, build_clusters, drop_blend_clusters, median_nearest_delta_e,
                            select_categories)
from .gate.colour import quantise_index
from .gate.config import GateConfig, ImageLimits
from .gate.lightness import lightness_monotonicity
from .gate.types import MESSAGES, VERDICT_OF, Category, GateResult, Reason
from .gate.validation import InvalidImageError, load_image

__all__ = ["detect", "detect_array", "GateResult", "InvalidImageError"]


def detect(path, cfg: GateConfig = GateConfig(), limits: ImageLimits = ImageLimits()) -> GateResult:
    """Validate and classify an image from a path or an RGB array."""
    if isinstance(path, np.ndarray):
        return detect_array(path, cfg)

    return detect_array(load_image(path, limits).rgb, cfg)


def detect_array(rgb: np.ndarray, cfg: GateConfig = GateConfig()) -> GateResult:
    """Classify a decoded (H, W, 3) uint8 RGB image."""
    small = _limit_resolution(rgb, cfg.analysis_max_side_px)
    levels = 1 << cfg.quant_bits
    index = quantise_index(small, cfg.quant_bits)
    counts = np.bincount(index.ravel(), minlength=levels ** 3)

    measured = _core_features(small, counts, cfg)
    score = _chart_score(measured, cfg)
    if score < cfg.min_chart_score:
        return _finish(Reason.NOT_A_CHART, score, measured)

    clusters = build_clusters(small, index, counts, cfg.cluster_floor_share, cfg.link_delta_e)
    clusters = drop_blend_clusters(clusters, cfg.blend_tolerance_rgb, cfg.detect_blend_max_share_ratio)
    categories = select_categories(clusters, cfg.chroma_min, cfg.min_category_share,
                                   cfg.min_category_fraction)
    n = len(categories)
    chain_like = median_nearest_delta_e(categories) < cfg.chain_nn_delta_e

    # Too many categories that look like a chain: either a continuous colour scale, or
    # compression noise (a JPEG scatter plot whose orange markers split into three
    # near-identical oranges). Clean up like the extractor does (merge colours closer than
    # CIEDE2000 5, drop mixes of background and a category) and look again. A real colour
    # scale has steps farther apart than that: it stays above the limit and is still refused.
    if cfg.max_categories < n <= cfg.continuous_max_clusters and chain_like:
        cleaned = _merge_close(categories, cfg.merge_delta_e)
        keep = _drop_background_blends([c.rgb for c in cleaned], _background_rgb(small))
        cleaned = [c for c, k in zip(cleaned, keep) if k]
        if cfg.min_categories <= len(cleaned) <= cfg.max_categories:
            categories, n = cleaned, len(cleaned)
            chain_like = median_nearest_delta_e(categories) < cfg.chain_nn_delta_e

    if n > cfg.continuous_max_clusters or (n > cfg.max_categories and chain_like):
        lightness = lightness_monotonicity(np.array([c.lab for c in categories]))
        return _finish(Reason.CONTINUOUS, score, measured, categories, len(clusters), lightness)
    if n == 0:
        return _finish(Reason.NO_COLOUR, score, measured, categories, len(clusters))
    if n < cfg.min_categories:
        return _finish(Reason.TOO_FEW_COLOURS, score, measured, categories, len(clusters))
    if n > cfg.max_categories:
        return _finish(Reason.TOO_MANY_CATEGORIES, score, measured, categories, len(clusters))
    return _finish(Reason.OK, score, measured, categories, len(clusters))


def _core_features(small: np.ndarray, counts: np.ndarray, cfg: GateConfig) -> dict:
    return {
        "F1_top_k_coverage": round(features.top_k_coverage(counts, cfg.top_k_bins), 4),
        "F2_largest_share": round(features.largest_bin_share(counts), 4),
        "F3_flat_ratio": round(features.flat_pixel_ratio(small, cfg.flat_tolerance), 4),
        "F4_axis_lines": features.has_axis_lines(small, cfg),
    }


def _chart_score(measured: dict, cfg: GateConfig) -> float:
    """Passed core features out of 3, plus a small bonus for axis lines."""
    passed = [
        measured["F1_top_k_coverage"] >= cfg.f1_min_coverage,
        measured["F2_largest_share"] >= cfg.f2_min_largest_share,
        measured["F3_flat_ratio"] >= cfg.f3_min_flat_ratio,
    ]
    bonus = cfg.f4_weight if measured["F4_axis_lines"] else 0.0
    return round(sum(passed) / 3 + bonus, 3)


def _finish(reason: Reason, score: float, measured: dict, categories=(), n_clusters=0,
            lightness=None) -> GateResult:
    return GateResult(
        verdict=VERDICT_OF[reason],
        reason=MESSAGES[reason],
        detail=reason,
        chart_score=score,
        features=measured,
        categories=[_to_category(c) for c in categories],
        n_significant_clusters=n_clusters,
        lightness=lightness,
    )


def _to_category(cluster: Cluster) -> Category:
    return Category(
        share=round(cluster.share, 4),
        rgb=tuple(float(v) for v in cluster.rgb),
        lab=tuple(float(v) for v in cluster.lab),
    )


def _limit_resolution(rgb: np.ndarray, max_side: int) -> np.ndarray:
    """Return the image unchanged unless its longest side exceeds `max_side`."""
    height, width = rgb.shape[:2]
    if max(height, width) <= max_side:
        return rgb
    scale = max_side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)


def _as_json(result: GateResult) -> dict:
    return {
        "verdict": result.verdict.value,
        "detail": result.detail.value,
        "reason": result.reason,
        "chart_score": result.chart_score,
        "features": result.features,
        "categories": [{"hex": c.hex, "share": c.share} for c in result.categories],
        "lightness": None if result.lightness is None else {
            "spearman_rho": result.lightness.spearman_rho,
            "is_monotonic": result.lightness.is_monotonic,
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Classify a figure as chart or not.")
    parser.add_argument("path")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = detect(args.path)
    except InvalidImageError as error:
        print(f"Rejected input [{error.code}]: {error.message}", file=sys.stderr)
        return 2
    print(json.dumps(_as_json(result), indent=2) if args.json
          else f"{result.verdict.value} ({result.detail.value}): {result.reason}")
    return 0 if result.supported else 1


if __name__ == "__main__":
    sys.exit(main())