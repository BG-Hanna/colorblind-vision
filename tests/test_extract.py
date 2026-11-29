"""Tests for colour extraction (cvdcheck.extract)."""

import numpy as np
import pytest

from cvdcheck.extract import ExtractConfig, ExtractionError, _assign_pixels, extract_palette
from synthetic import OKABE_ITO, bar_chart, hue_wheel


def _mix(colour_a, colour_b, t):
    """Colour at fraction t from a to b, mixed in sRGB: how anti-aliasing renders an edge."""
    a, b = np.asarray(colour_a, float), np.asarray(colour_b, float)
    return np.round((1 - t) * a + t * b).astype(np.uint8)


def _two_bars_with_halo(a=OKABE_ITO[4], b=OKABE_ITO[0], t=0.5):
    """White page, two bars, each with a one-pixel anti-aliased edge at fraction t of its colour."""
    rgb = np.full((300, 400, 3), 255, np.uint8)
    rgb[100:200, 100:200] = a
    rgb[100:200, 99] = _mix((255, 255, 255), a, t)
    rgb[100:200, 200] = _mix((255, 255, 255), a, t)
    rgb[100:200, 250:300] = b
    rgb[100:200, 249] = _mix((255, 255, 255), b, t)
    return rgb


def test_finds_each_drawn_colour():
    extraction = extract_palette(bar_chart(OKABE_ITO[:4]))

    assert extraction.n == 4
    for colour in OKABE_ITO[:4]:
        distances = np.linalg.norm(extraction.palette.astype(float) - colour, axis=1)
        assert distances.min() < 3


def test_labels_match_bars_and_background_is_unlabelled():
    rgb = bar_chart(OKABE_ITO[:3])
    extraction = extract_palette(rgb)

    assert extraction.labels.shape == rgb.shape[:2]
    assert extraction.labels[0, 0] == -1

    for colour in OKABE_ITO[:3]:
        rows, cols = np.nonzero(np.all(rgb == colour, axis=-1))
        labels = extraction.labels[rows, cols]
        assert (labels >= 0).all()
        nearest = np.linalg.norm(extraction.palette.astype(float) - colour, axis=1).argmin()
        assert (labels == nearest).all()


def test_axes_are_unlabelled():
    rgb = bar_chart(OKABE_ITO[:3], axes=True)
    extraction = extract_palette(rgb)

    black = np.all(rgb == 0, axis=-1)
    assert (extraction.labels[black] == -1).all()


def test_pure_category_pixels_have_full_weight_and_background_none():
    rgb = bar_chart(OKABE_ITO[:3])
    extraction = extract_palette(rgb)

    assert extraction.weights is not None
    assert extraction.weights[0, 0] == 0.0
    labelled = extraction.labels >= 0
    assert np.all(extraction.weights[labelled] == 1.0)


def test_edge_pixels_between_background_and_bar_get_fractional_weight():
    rgb = _two_bars_with_halo(t=0.5)
    extraction = extract_palette(rgb)

    assert extraction.n == 2
    for column, colour in ((99, OKABE_ITO[4]), (249, OKABE_ITO[0])):
        index = np.linalg.norm(extraction.palette.astype(float) - colour, axis=1).argmin()
        assert (extraction.labels[100:200, column] == index).all()
        assert np.all(np.abs(extraction.weights[100:200, column] - 0.5) < 0.1)


def test_too_many_categories_raises():
    with pytest.raises(ExtractionError) as error:
        extract_palette(bar_chart(hue_wheel(10)))

    assert error.value.code == "CATEGORY_COUNT"


def test_single_colour_raises():
    with pytest.raises(ExtractionError):
        extract_palette(bar_chart([(200, 30, 30)] * 3))


def test_limits_are_configurable():
    with pytest.raises(ExtractionError):
        extract_palette(bar_chart(OKABE_ITO[:4]), ExtractConfig(max_colours=3))


def test_small_slice_below_gate_threshold_is_still_extracted():
    rgb = bar_chart(OKABE_ITO[:2])
    rgb[10:23, 10:23] = (240, 228, 66)

    extraction = extract_palette(rgb)

    assert extraction.n == 3
    distances = np.linalg.norm(extraction.palette.astype(float) - (240, 228, 66), axis=1)
    assert distances.min() < 3
    assert (extraction.labels[10:23, 10:23] >= 0).all()


def test_invalid_image_shape_raises():
    with pytest.raises(ExtractionError) as error:
        extract_palette(np.zeros((100, 100), dtype=np.uint8))

    assert error.value.code == "INVALID_IMAGE"


def test_invalid_image_dtype_raises():
    with pytest.raises(ExtractionError):
        extract_palette(np.zeros((100, 100, 3), dtype=np.float32))


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        extract_palette(bar_chart(OKABE_ITO[:3]), ExtractConfig(min_colours=0))


def test_assignment_rejects_invalid_distance():
    with pytest.raises(ValueError):
        _assign_pixels(np.zeros((10, 10, 3), dtype=np.uint8), np.array([[50.0, 0.0, 0.0]]), -1)


def test_anti_aliased_edge_is_assigned_to_its_own_category_not_a_neighbour():
    # 65 % green (#2CA02C) over white is (117, 192, 117). It lies closer to a lighter
    # green centre than to its own, but it is on the white-to-green line: it must be
    # labelled with the green, with weight 0.65.
    from cvdcheck.extract import _assign_pixels

    palette = np.array([[140, 195, 75], [46, 161, 46]], dtype=np.float64)
    rgb = np.array([[[117, 192, 117]]], dtype=np.uint8)
    labels, weights = _assign_pixels(rgb, palette, 25.0, background_rgb=np.array([255.0, 255, 255]))
    assert labels[0, 0] == 1
    assert abs(weights[0, 0] - 0.65) < 0.05


def test_mostly_category_pixel_keeps_its_fraction_not_full_weight():
    # 93 % red + 7 % white: must keep weight 0.93, not be snapped to 1 (which would paint the 7 % white).
    from cvdcheck.extract import _assign_pixels

    palette = np.array([[214, 40, 41]], dtype=np.float64)
    rgb = np.array([[[217, 57, 58]]], dtype=np.uint8)
    labels, weights = _assign_pixels(rgb, palette, 25.0, background_rgb=np.array([255.0, 255, 255]))
    assert labels[0, 0] == 0
    assert abs(weights[0, 0] - 0.93) < 0.03

def test_background_blend_is_dropped_but_real_pastel_is_kept():
    from cvdcheck.extract import _drop_background_blends
    white = [255, 255, 255]
    cats = np.array([[233, 254, 233],   # JPEG ringing: white mixed with green
                     [44, 160, 44],     # real green
                     [179, 205, 227]])  # real pastel blue
    assert list(_drop_background_blends(cats, white)) == [False, True, True]