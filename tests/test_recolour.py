"""Tests for recolouring (cvdcheck.recolour). The palette is given; choosing it is palette.py's job."""

from types import SimpleNamespace

import numpy as np
import pytest
from skimage.color import rgb2lab

from cvdcheck.recolour import palette_separation, recolour


@pytest.fixture
def sample():
    """2x3 image: two categories (red, blue) on a dark-blue-grey background column."""
    rgb = np.array([[[255, 0, 0], [255, 0, 0], [12, 34, 56]],
                    [[0, 0, 255], [0, 0, 255], [12, 34, 56]]], dtype=np.uint8)
    labels = np.array([[0, 0, -1], [1, 1, -1]], dtype=np.int32)
    extraction = SimpleNamespace(palette=np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8),
                                 labels=labels)
    return rgb, extraction


def _lab(rgb):
    return rgb2lab(np.asarray(rgb, float).reshape(-1, 1, 3) / 255).reshape(-1, 3)


def test_labelled_pixels_take_the_new_palette(sample):
    rgb, extraction = sample
    new = np.array([[0, 114, 178], [230, 159, 0]], dtype=np.uint8)

    result = recolour(rgb, extraction, new)

    assert result.changed_pixels == 4
    for pixel in result.rgb[0, :2]:
        assert np.abs(pixel.astype(int) - new[0]).max() <= 2
    for pixel in result.rgb[1, :2]:
        assert np.abs(pixel.astype(int) - new[1]).max() <= 2


def test_unlabelled_pixels_are_unchanged(sample):
    rgb, extraction = sample
    result = recolour(rgb, extraction, [[0, 114, 178], [230, 159, 0]])
    background = extraction.labels == -1
    np.testing.assert_array_equal(result.rgb[background], rgb[background])


def test_partial_weight_moves_the_pixel_part_of_the_way_in_lab(sample):
    rgb, extraction = sample
    weights = np.where(extraction.labels >= 0, 1.0, 0.0)
    weights[0, 0] = 0.5                                   # an edge pixel, half category
    extraction = SimpleNamespace(palette=extraction.palette, labels=extraction.labels, weights=weights)
    new = np.array([[0, 114, 178], [230, 159, 0]], dtype=np.uint8)

    result = recolour(rgb, extraction, new)

    shift = _lab(new[0:1])[0] - _lab(extraction.palette[0:1])[0]
    expected = _lab(rgb[0, 0:1])[0] + 0.5 * shift
    assert np.abs(_lab(result.rgb[0, 0:1])[0] - expected).max() < 1.5


def test_palette_is_applied_exactly_in_category_order(sample):
    rgb, extraction = sample
    new = np.array([[0, 114, 178], [230, 159, 0]], dtype=np.uint8)
    result = recolour(rgb, extraction, new)
    np.testing.assert_array_equal(result.palette_after, new)
    np.testing.assert_array_equal(result.palette_before, extraction.palette)


def test_alpha_channel_is_kept_when_given(sample):
    rgb, extraction = sample
    alpha = np.array([[255, 255, 0], [255, 255, 0]], dtype=np.uint8)
    result = recolour(rgb, extraction, [[0, 114, 178], [230, 159, 0]], alpha=alpha)
    assert result.rgb.shape == (2, 3, 4)
    np.testing.assert_array_equal(result.rgb[:, :, 3], alpha)


def test_array_conversion_gives_the_image(sample):
    rgb, extraction = sample
    result = recolour(rgb, extraction, [[0, 114, 178], [230, 159, 0]])
    np.testing.assert_array_equal(np.asarray(result, dtype=np.uint8), result.rgb)


def test_palette_length_must_match_categories(sample):
    rgb, extraction = sample
    with pytest.raises(ValueError):
        recolour(rgb, extraction, [[0, 114, 178]])


@pytest.mark.parametrize("bad_rgb", [lambda r: r[:, :, 0], lambda r: r.astype(np.float32)])
def test_invalid_image_raises(sample, bad_rgb):
    rgb, extraction = sample
    with pytest.raises(ValueError):
        recolour(bad_rgb(rgb), extraction, [[0, 114, 178], [230, 159, 0]])


def test_invalid_labels_raise(sample):
    rgb, extraction = sample
    new = [[0, 114, 178], [230, 159, 0]]
    too_low = SimpleNamespace(palette=extraction.palette, labels=np.array([[0, 0, -2], [1, 1, -1]]))
    wrong_shape = SimpleNamespace(palette=extraction.palette, labels=np.zeros((3, 3), dtype=np.int32))
    not_integer = SimpleNamespace(palette=extraction.palette, labels=extraction.labels.astype(float))
    for bad in (too_low, wrong_shape, not_integer):
        with pytest.raises(ValueError):
            recolour(rgb, bad, new)


def test_separation_of_okabe_beats_red_green():
    red_green = np.array([[214, 39, 40], [44, 160, 44]])
    okabe = np.array([[230, 159, 0], [0, 114, 178]])
    assert palette_separation(okabe) > palette_separation(red_green)


def test_separation_of_one_colour_is_infinite():
    assert palette_separation(np.array([[255, 0, 0]])) == float("inf")


def test_edge_pixel_stays_a_mix_of_background_and_new_colour():
    # A red bar edge at 40 % red over a white background (sRGB mix, as anti-aliasing draws it).
    red, white = np.array([214, 39, 40.0]), np.array([255, 255, 255.0])
    edge = np.round(0.4 * red + 0.6 * white).astype(np.uint8)
    rgb = np.array([[[255, 255, 255], list(edge)], [list(red.astype(np.uint8)), [255, 255, 255]]], dtype=np.uint8)
    labels = np.array([[-1, 0], [0, -1]], dtype=np.int32)
    weights = np.array([[0.0, 0.4], [1.0, 0.0]])
    extraction = SimpleNamespace(palette=np.array([[214, 39, 40]], dtype=np.uint8), labels=labels,
                                 weights=weights, background=white)
    new = np.array([[0, 114, 178]], dtype=np.uint8)

    result = recolour(rgb, extraction, new)

    expected = np.round(white + 0.4 * (new[0].astype(float) - white)).astype(int)
    assert np.abs(result.rgb[0, 1].astype(int) - expected).max() <= 1