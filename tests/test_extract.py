"""Tests for colour extraction."""

import numpy as np
import pytest

from cvdcheck.extract import (
    ExtractConfig,
    ExtractionError,
    extract_palette,
)
from synthetic import OKABE_ITO, bar_chart, hue_wheel


def test_finds_each_drawn_colour():
    extraction = extract_palette(bar_chart(OKABE_ITO[:4]))

    assert extraction.n == 4

    for colour in OKABE_ITO[:4]:
        distances = np.linalg.norm(
            extraction.palette.astype(float) - colour,
            axis=1,
        )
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

        nearest = np.linalg.norm(
            extraction.palette.astype(float) - colour,
            axis=1,
        ).argmin()

        assert (labels == nearest).all()


def test_axes_are_unlabelled():
    rgb = bar_chart(OKABE_ITO[:3], axes=True)
    extraction = extract_palette(rgb)

    black = np.all(rgb == 0, axis=-1)
    assert (extraction.labels[black] == -1).all()


def test_too_many_categories_raises():
    with pytest.raises(ExtractionError) as error:
        extract_palette(bar_chart(hue_wheel(10)))

    assert error.value.code == "CATEGORY_COUNT"


def test_single_colour_raises():
    with pytest.raises(ExtractionError):
        extract_palette(bar_chart([(200, 30, 30)] * 3))


def test_limits_are_configurable():
    with pytest.raises(ExtractionError):
        extract_palette(
            bar_chart(OKABE_ITO[:4]),
            ExtractConfig(max_colours=3),
        )


def test_small_slice_below_gate_threshold_is_still_extracted():
    rgb = bar_chart(OKABE_ITO[:2])
    rgb[10:23, 10:23] = (240, 228, 66)

    extraction = extract_palette(rgb)

    assert extraction.n == 3

    distances = np.linalg.norm(
        extraction.palette.astype(float) - (240, 228, 66),
        axis=1,
    )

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
        extract_palette(
            bar_chart(OKABE_ITO[:3]),
            ExtractConfig(min_colours=0),
        )


def test_assignment_rejects_invalid_distance():
    from cvdcheck.extract import _assign_pixels

    with pytest.raises(ValueError):
        _assign_pixels(
            np.zeros((10, 10, 3), dtype=np.uint8),
            np.array([[50.0, 0.0, 0.0]]),
            -1,
        )
