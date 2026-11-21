"""Tests for the image statistics (cvdcheck.gate.features)."""

import numpy as np

from cvdcheck.gate import features
from cvdcheck.gate.config import GateConfig
from synthetic import bar_chart, random_noise


def test_top_k_coverage():
    assert features.top_k_coverage(np.array([50, 30, 10, 5, 5]), k=2) == 0.8
    assert features.top_k_coverage(np.array([50, 30, 10, 5, 5]), k=10) == 1.0


def test_top_k_coverage_of_empty_histogram():
    assert features.top_k_coverage(np.zeros(4), k=3) == 0.0


def test_largest_bin_share():
    assert features.largest_bin_share(np.array([1, 3, 6])) == 0.6


def test_flat_ratio_uniform_is_one():
    assert features.flat_pixel_ratio(np.full((50, 50, 3), 120, np.uint8), 12) == 1.0


def test_flat_ratio_noise_is_low():
    assert features.flat_pixel_ratio(random_noise(), 12) < 0.05


def test_flat_ratio_tolerates_jpeg_jitter():
    rng = np.random.default_rng(1)
    jitter = np.full((60, 60, 3), 200, dtype=np.int16) + rng.integers(-3, 4, (60, 60, 3))
    assert features.flat_pixel_ratio(jitter.clip(0, 255).astype(np.uint8), 12) > 0.95


def test_axis_lines_present_and_absent():
    assert features.has_axis_lines(bar_chart([(0, 114, 178)], axes=True), GateConfig())
    assert not features.has_axis_lines(bar_chart([(0, 114, 178)], axes=False), GateConfig())
    assert not features.has_axis_lines(random_noise(), GateConfig())


def test_longest_run_per_row():
    mask = np.array([[1, 1, 0, 1, 1, 1, 0], [0] * 7, [1] * 7], dtype=bool)
    assert features._longest_run_per_row(mask).tolist() == [3, 0, 7]