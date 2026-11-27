"""Integration with the team's modules: the gate result must work with viz.make_panel and cli.print_report."""

from types import SimpleNamespace

from PIL import Image

from cvdcheck.chart_detector import detect
from cvdcheck.cli import print_report
from cvdcheck.viz import make_panel
from synthetic import OKABE_ITO, bar_chart, random_noise


def _report(path, result, panel):
    """Shape of the Report that pipeline.run() will build around our GateResult."""
    return SimpleNamespace(
        original_path=str(path), gate=result,
        extraction=SimpleNamespace(n=len(result.categories)) if result.categories else None,
        score_before=None, score_after=None, recoloured_path=None, panel_path=str(panel),
    )


def test_verdict_prints_as_plain_string(capsys, tmp_path):
    path = tmp_path / "bars.png"
    Image.fromarray(bar_chart(OKABE_ITO[:4])).save(path)
    print_report(_report(path, detect(path), tmp_path / "panel.png"))
    assert "Verdict : CHART_SUPPORTED (4 categories)" in capsys.readouterr().out


def test_panel_draws_for_supported_chart(tmp_path):
    path = tmp_path / "bars.png"
    Image.fromarray(bar_chart(OKABE_ITO[:4])).save(path)
    make_panel(_report(path, detect(path), tmp_path / "panel.png"))
    assert (tmp_path / "panel.png").exists()


def test_panel_draws_for_rejected_image(tmp_path):
    path = tmp_path / "noise.png"
    Image.fromarray(random_noise()).save(path)
    result = detect(path)
    assert result.verdict == "NON_CHART"
    make_panel(_report(path, result, tmp_path / "noise_panel.png"))
    assert (tmp_path / "noise_panel.png").exists()