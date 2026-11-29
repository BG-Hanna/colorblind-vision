"""Tests for cvd.py (Fairouz): simulation, Lab conversion, CIEDE2000, pairwise differences."""
import numpy as np
import pytest

from cvdcheck.cvd import (CVD_TYPES, MATRICES, as_rgb, ciede2000, pairwise_de, rgb_to_lab,
                          simulate)

RED, GREEN = [214, 39, 40], [44, 160, 44]


# ---------------------------------------------------------------- simulation
@pytest.mark.parametrize("cvd", CVD_TYPES)
def test_matrix_rows_sum_to_one(cvd):
    # why white stays white: each output channel is a weighted average that sums to 1
    np.testing.assert_allclose(MATRICES[cvd].sum(axis=1), 1.0, atol=1e-3)


@pytest.mark.parametrize("cvd", CVD_TYPES)
def test_white_and_black_are_unchanged(cvd):
    out = simulate([[255, 255, 255], [0, 0, 0]], cvd)
    assert out.tolist() == [[255, 255, 255], [0, 0, 0]]


def test_pure_red_under_protan_is_the_worked_example():
    # the paper-and-pencil example: dark olive, about (109, 95, 0)
    out = simulate([[255, 0, 0]], "protan")[0]
    assert np.abs(out.astype(int) - [109, 95, 0]).max() <= 1


@pytest.mark.parametrize("cvd", CVD_TYPES)
def test_shape_and_dtype_are_preserved(cvd):
    image = np.random.default_rng(0).integers(0, 256, (12, 20, 3), dtype=np.uint8)
    out = simulate(image, cvd)
    assert out.shape == image.shape and out.dtype == np.uint8


def test_a_list_of_colours_is_accepted():
    assert simulate([[255, 0, 0], [0, 255, 0]], "deutan").shape == (2, 3)


def test_unknown_type_is_refused():
    with pytest.raises(ValueError):
        simulate([[1, 2, 3]], "deuteranopia")


def test_red_and_green_collapse_under_deutan_but_not_tritan():
    before = pairwise_de([RED, GREEN])[0, 1]
    deutan = pairwise_de([RED, GREEN], "deutan")[0, 1]
    tritan = pairwise_de([RED, GREEN], "tritan")[0, 1]
    assert deutan < before / 5
    assert tritan > 3 * deutan


# ------------------------------------------------------------------------ Lab
def test_lab_of_reference_colours():
    lab = rgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]]))
    np.testing.assert_allclose(lab[0], [100, 0, 0], atol=0.05)
    np.testing.assert_allclose(lab[1], [0, 0, 0], atol=0.05)
    np.testing.assert_allclose(lab[2], [53.24, 80.09, 67.20], atol=0.05)


# ------------------------------------------------------------------ CIEDE2000
@pytest.mark.parametrize("lab1, lab2, expected", [
    ([50, 2.6772, -79.7751], [50, 0, -82.7485], 2.0425),     # Sharma, Wu & Dalal (2005)
    ([50, 2.5, 0], [50, 0, -2.5], 4.3065),
    ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
])
def test_ciede2000_matches_published_reference_pairs(lab1, lab2, expected):
    assert float(ciede2000(lab1, lab2)) == pytest.approx(expected, abs=1e-4)


def test_ciede2000_is_symmetric_and_zero_for_identical_colours():
    a, b = [50, 20, -30], [62, -10, 15]
    assert float(ciede2000(a, b)) == pytest.approx(float(ciede2000(b, a)))
    assert float(ciede2000(a, a)) == 0.0


# --------------------------------------------------------------- pairwise_de
@pytest.mark.parametrize("cvd", [None, *CVD_TYPES])
def test_pairwise_table_is_square_symmetric_with_zero_diagonal(cvd):
    palette = [RED, GREEN, [0, 114, 178], [240, 228, 66]]
    table = pairwise_de(palette, cvd)
    assert table.shape == (4, 4)
    np.testing.assert_allclose(table, table.T, atol=1e-9)
    np.testing.assert_allclose(np.diag(table), 0, atol=1e-9)


def test_pairwise_accepts_hex_strings():
    np.testing.assert_allclose(pairwise_de(["#D62728", "#2CA02C"]), pairwise_de([[214, 39, 40], [44, 160, 44]]),
                               atol=0.5)


# --------------------------------------------------------------------- as_rgb
def test_as_rgb_reads_hex_and_clips_values():
    assert as_rgb(["#E69F00"]).tolist() == [[230, 159, 0]]
    assert as_rgb([[300, -5, 10.4]]).tolist() == [[255, 0, 10]]


def test_as_rgb_refuses_wrong_shapes():
    with pytest.raises(ValueError):
        as_rgb([[1, 2, 3, 4]])
    with pytest.raises(ValueError):
        as_rgb([])