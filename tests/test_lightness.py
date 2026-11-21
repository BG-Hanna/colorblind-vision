"""Tests for the lightness monotonicity check (cvdcheck.gate.lightness)."""

import numpy as np

from cvdcheck.gate.lightness import lightness_monotonicity


def test_monotonic_chain():
    t = np.linspace(0, 1, 12)
    report = lightness_monotonicity(np.column_stack([20 + 60 * t, 10 * t, -5 * t]))
    assert report.is_monotonic and abs(report.spearman_rho) > 0.99


def test_input_order_does_not_matter():
    t = np.linspace(0, 1, 12)
    lab = np.column_stack([20 + 60 * t, 10 * t, -5 * t])
    assert lightness_monotonicity(lab[np.random.default_rng(0).permutation(12)]).is_monotonic


def test_zigzag_lightness_is_not_monotonic():
    t = np.linspace(0, 1, 12)
    zigzag = np.where(np.arange(12) % 2 == 0, 25.0, 85.0)
    assert not lightness_monotonicity(np.column_stack([zigzag, 40 * t, 40 * t])).is_monotonic


def test_constant_lightness_is_not_monotonic():
    t = np.linspace(0, 1, 6)
    assert not lightness_monotonicity(np.column_stack([50 * np.ones(6), 30 * t, 30 * t])).is_monotonic


def test_too_few_points_reported_not_guessed():
    report = lightness_monotonicity(np.array([[50.0, 0, 0], [60.0, 0, 0]]))
    assert not report.is_monotonic and np.isnan(report.spearman_rho)