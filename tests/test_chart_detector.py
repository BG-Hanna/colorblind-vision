"""End-to-end tests of the chart detector: each verdict on a figure with known ground truth."""

import numpy as np
import pytest
from PIL import Image

from cvdcheck.chart_detector import detect, detect_array
from cvdcheck.gate.types import Reason, Verdict
from cvdcheck.gate.validation import InvalidImageError
from synthetic import (OKABE_ITO, bar_chart, colourbar_heatmap, hue_wheel, jpeg_roundtrip, line_chart,
                       random_noise)


def test_okabe_bars_supported_with_correct_count():
    result = detect_array(bar_chart(OKABE_ITO[:4]))
    assert result.verdict is Verdict.SUPPORTED and result.detail is Reason.OK
    assert result.supported and len(result.categories) == 4


def test_categories_recover_drawn_colours():
    result = detect_array(bar_chart(OKABE_ITO[:4]))
    found = np.array([c.rgb for c in result.categories])
    for colour in OKABE_ITO[:4]:
        assert np.linalg.norm(found - np.array(colour), axis=1).min() < 3


def test_noise_is_not_a_chart():
    result = detect_array(random_noise())
    assert result.verdict is Verdict.NON_CHART and result.detail is Reason.NOT_A_CHART
    assert result.reason == "Looks like a photo or non-chart image."


def test_colourbar_is_continuous_with_lightness_report():
    result = detect_array(colourbar_heatmap())
    assert result.verdict is Verdict.UNSUPPORTED and result.detail is Reason.CONTINUOUS
    assert result.lightness is not None and result.lightness.is_monotonic


def test_ten_categories_too_many():
    result = detect_array(bar_chart(hue_wheel(10)))
    assert result.detail is Reason.TOO_MANY_CATEGORIES and len(result.categories) == 10


def test_grey_categories_have_no_colour():
    result = detect_array(bar_chart([(90, 90, 90), (170, 170, 170), (40, 40, 40)]))
    assert result.detail is Reason.NO_COLOUR and result.verdict is Verdict.NON_CHART
    assert not result.supported


def test_single_colour_too_few():
    assert detect_array(bar_chart([(200, 30, 30)] * 3)).detail is Reason.TOO_FEW_COLOURS


def test_detect_from_file(tmp_path):
    path = tmp_path / "bars.png"
    Image.fromarray(bar_chart(OKABE_ITO[:3])).save(path)
    assert detect(path).reason == "Chart supported."


def test_detect_raises_on_invalid_input(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not an image")
    with pytest.raises(InvalidImageError):
        detect(path)


def test_verdict_stable_across_resolutions():
    small = detect_array(bar_chart(OKABE_ITO[:4], height=400, width=400))
    large = detect_array(bar_chart(OKABE_ITO[:4], height=1600, width=1600))
    assert small.verdict is large.verdict is Verdict.SUPPORTED
    assert len(small.categories) == len(large.categories) == 4


def test_verdict_compares_equal_to_app_strings():
    # app.py branches on plain strings; the str-Enum must compare equal to them.
    assert detect_array(random_noise()).verdict == "NON_CHART"
    assert detect_array(bar_chart(hue_wheel(10))).verdict == "CHART_UNSUPPORTED"
    assert detect_array(bar_chart(OKABE_ITO[:4])).verdict == "CHART_SUPPORTED"


def test_verdict_prints_as_plain_string():
    assert f"{Verdict.SUPPORTED}" == "CHART_SUPPORTED"


def test_deterministic():
    assert detect_array(bar_chart(OKABE_ITO[:4])) == detect_array(bar_chart(OKABE_ITO[:4]))


@pytest.mark.parametrize("quality", [95, 75, 50])
def test_thin_line_chart_survives_jpeg(quality):
    # Regression: 70 valid JPEG line/scatter charts were rejected as "too few colours"
    # because their lines cover far less than 0.2 % of the image.
    figure = jpeg_roundtrip(line_chart(OKABE_ITO[:5]), quality)
    result = detect_array(figure)
    assert result.supported, result.reason
    assert 4 <= len(result.categories) <= 7  # JPEG noise may add or merge one


def test_thin_lines_png_exact_count():
    result = detect_array(line_chart(OKABE_ITO[:5]))
    assert result.supported and len(result.categories) == 5


def test_single_thin_line_is_still_too_few():
    # PNG only: on a JPEG a single line can split into two fringe colours (known limit).
    result = detect_array(line_chart([OKABE_ITO[0]]))
    assert result.detail is Reason.TOO_FEW_COLOURS


def test_text_on_white_is_not_a_chart():
    # black text on white: no coloured pixel at all
    figure = bar_chart([(0, 0, 0)] * 2, axes=False)
    result = detect_array(figure)
    assert result.detail is Reason.NO_COLOUR and result.verdict is Verdict.NON_CHART
    assert "No coloured" in result.reason


def test_jpeg_noise_that_splits_one_colour_is_not_a_continuous_scale():
    # Regression: a JPEG scatter plot with 5 real colours whose orange split into three
    # near-identical oranges was refused as a "continuous colourmap" (2 corpus images).
    oranges = [(230, 159, 0), (231, 154, 2), (230, 164, 3), (229, 160, 4)]
    figure = bar_chart([*oranges, *OKABE_ITO[1:5]])
    with_merge = detect_array(figure)
    assert with_merge.supported, with_merge.reason
    assert len(with_merge.categories) <= 7


def test_real_colour_scale_is_still_refused_after_cleaning():
    assert detect_array(colourbar_heatmap()).detail is Reason.CONTINUOUS
