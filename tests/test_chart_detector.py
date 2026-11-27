"""End-to-end tests of the chart detector: each verdict on a figure with known ground truth."""

import numpy as np
import pytest
from PIL import Image

from cvdcheck.chart_detector import detect, detect_array
from cvdcheck.gate.types import Reason, Verdict
from cvdcheck.gate.validation import InvalidImageError
from synthetic import OKABE_ITO, bar_chart, colourbar_heatmap, hue_wheel, random_noise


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


def test_grey_categories_too_few():
    result = detect_array(bar_chart([(90, 90, 90), (170, 170, 170), (40, 40, 40)]))
    assert result.detail is Reason.TOO_FEW_COLOURS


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