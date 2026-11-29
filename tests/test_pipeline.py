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


def test_recolouring_that_scores_worse_is_dropped(tmp_path):
    """Safety net: if the repainted chart scores no better than the original, keep the original."""
    from cvdcheck.extract import Extraction

    path = tmp_path / "chart.png"
    Image.fromarray(np.full((40, 40, 3), 255, np.uint8)).save(path)
    palette = np.array([[214, 40, 41], [44, 160, 44]], dtype=np.uint8)   # red / green: poor
    labels = np.full((40, 40), -1, dtype=np.int32)
    labels[:, :20], labels[:, 20:] = 0, 1
    extraction = Extraction(palette=palette, shares=np.array([.5, .5]), labels=labels)

    def detector(rgb):
        return SimpleNamespace(verdict="CHART_SUPPORTED", reason="")

    def extractor(rgb, is_jpeg):
        return extraction

    def bad_recolourer(rgb, ex, new_palette):
        out = np.full((40, 40, 3), 255, np.uint8)
        out[:, :20] = (214, 40, 41)            # categories repainted with the SAME poor pair
        out[:, 20:] = (44, 160, 44)
        return out

    report = run(path, tmp_path, detector=detector, extractor=extractor, recolourer=bad_recolourer,
                 make_panel=False)
    assert report.recoloured_path is None and report.score_after is None
    assert report.note and "dropped" in report.note
    assert not (tmp_path / "chart_recoloured.png").exists()
