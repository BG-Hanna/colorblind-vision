"""Regression test: a failed colour extraction must give an UNSUPPORTED report, not an exception."""
from types import SimpleNamespace

import numpy as np
from PIL import Image

from cvdcheck.extract import ExtractionError
from cvdcheck.pipeline import run


def test_extraction_error_becomes_unsupported(tmp_path):
    path = tmp_path / "chart.png"
    Image.fromarray(np.full((300, 400, 3), 255, np.uint8)).save(path)

    def detector(rgb):
        return SimpleNamespace(verdict="CHART_SUPPORTED", reason="")

    def extractor(rgb, is_jpeg):
        raise ExtractionError("too_many_categories", "Found 10 categories; expected 2 to 7.")

    report = run(path, tmp_path, detector=detector, extractor=extractor, make_panel=False)
    assert report.gate.verdict == "CHART_UNSUPPORTED"
    assert "10 categories" in report.gate.reason
    assert report.score_before is None