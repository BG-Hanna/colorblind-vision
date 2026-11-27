
"""Tests for chart recolouring."""

from types import SimpleNamespace

import numpy as np
import pytest

from cvdcheck.recolour import (
    choose_palette,
    palette_separation,
    recolour,
)


@pytest.fixture
def sample_image():
    """Create a small RGB image with two categories and a background."""
    rgb = np.array(
        [
            [[255, 0, 0], [255, 0, 0], [12, 34, 56]],
            [[0, 0, 255], [0, 0, 255], [12, 34, 56]],
        ],
        dtype=np.uint8,
    )

    labels = np.array(
        [
            [0, 0, -1],
            [1, 1, -1],
        ],
        dtype=np.int32,
    )

    extraction = SimpleNamespace(
        palette=np.array(
            [
                [255, 0, 0],
                [0, 0, 255],
            ],
            dtype=np.uint8,
        ),
        labels=labels,
    )

    return rgb, extraction


def test_choose_palette_returns_correct_number_of_colours(sample_image):
    rgb, extraction = sample_image

    new_palette, separation = choose_palette(extraction.palette)

    assert new_palette.shape == (2, 3)
    assert new_palette.dtype == np.uint8
    assert len(np.unique(new_palette, axis=0)) == 2
    assert separation > 0


def test_palette_separation_handles_single_colour():
    palette = np.array([[255, 0, 0]], dtype=np.uint8)

    assert palette_separation(palette) == float("inf")


def test_labelled_pixels_are_recoloured(sample_image):
    rgb, extraction = sample_image

    result = recolour(rgb, extraction)

    mask = extraction.labels >= 0

    assert result.changed_pixels == int(mask.sum())
    assert not np.array_equal(result.rgb[mask], rgb[mask])


def test_unlabelled_pixels_remain_unchanged(sample_image):
    rgb, extraction = sample_image

    result = recolour(rgb, extraction)

    background = extraction.labels == -1

    np.testing.assert_array_equal(
        result.rgb[background],
        rgb[background],
    )


def test_alpha_channel_is_preserved(sample_image):
    rgb, extraction = sample_image

    alpha = np.array(
        [
            [255, 255, 0],
            [255, 255, 0],
        ],
        dtype=np.uint8,
    )

    result = recolour(rgb, extraction, alpha=alpha)

    assert result.rgb.shape == (2, 3, 4)

    np.testing.assert_array_equal(
        result.rgb[:, :, 3],
        alpha,
    )


def test_result_contains_before_and_after_palettes(sample_image):
    rgb, extraction = sample_image

    result = recolour(rgb, extraction)

    np.testing.assert_array_equal(
        result.palette_before,
        extraction.palette,
    )

    assert result.palette_after.shape == (2, 3)
    assert result.separation_after > 0


def test_invalid_image_shape_raises(sample_image):
    rgb, extraction = sample_image

    with pytest.raises(ValueError):
        recolour(rgb[:, :, 0], extraction)


def test_invalid_image_dtype_raises(sample_image):
    rgb, extraction = sample_image

    with pytest.raises(ValueError):
        recolour(rgb.astype(np.float32), extraction)


def test_invalid_label_raises(sample_image):
    rgb, extraction = sample_image

    invalid_extraction = SimpleNamespace(
        palette=extraction.palette,
        labels=np.array(
            [
                [0, 0, -2],
                [1, 1, -1],
            ],
            dtype=np.int32,
        ),
    )

    with pytest.raises(ValueError):
        recolour(rgb, invalid_extraction)


def test_invalid_label_shape_raises(sample_image):
    rgb, extraction = sample_image

    invalid_extraction = SimpleNamespace(
        palette=extraction.palette,
        labels=np.zeros((3, 3), dtype=np.int32),
    )

    with pytest.raises(ValueError):
        recolour(rgb, invalid_extraction)


def test_non_integer_labels_raise(sample_image):
    rgb, extraction = sample_image

    invalid_extraction = SimpleNamespace(
        palette=extraction.palette,
        labels=extraction.labels.astype(float),
    )

    with pytest.raises(ValueError):
        recolour(rgb, invalid_extraction)
