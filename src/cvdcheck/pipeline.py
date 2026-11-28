"""pipeline.py: runs the whole analysis on one image.   Owner: Fairouz

Steps
    1. gate       is it a chart?                 (chart_detector, Khaoula)
    2. extract    find the category colours      (extract, Hanna)
    3. score      how readable are they?         (score, Fairouz)
    4. propose    pick safer colours             (palette, Fairouz)
    5. recolour   redraw the chart               (recolour, Hanna)
    6. panel      draw before/after picture      (viz, Sarah)

Stops early (later fields stay None) when:
    - the image is not a chart, or the chart is unsupported
    - extraction finds fewer than 2 or more than 7 colours
    - score_before >= 80: already readable, nothing to recolour

Assumed from teammates (if their real signatures differ, change only the three
_default_... adapters below):
    detect(rgb)                          -> .verdict, .reason
    extract_colours(rgb, is_jpeg)        -> .palette (Kx3)
    recolour(rgb, extraction, new_pal)   -> HxWx3 uint8 image
    rgb = full-size HxWx3 uint8 image, transparency on white.

Returns a Report: original_path, gate, extraction, score_before, proposal,
recoloured_path, score_after, panel_path.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
import numpy as np
from PIL import Image
from cvdcheck.palette import OKABE_ITO, propose_palette
from cvdcheck.score import GOOD, score_palette

MIN_CATEGORIES, MAX_CATEGORIES = 2, len(OKABE_ITO)      

@dataclass
class Report:
    original_path: str
    gate: Any = None
    extraction: Any = None
    score_before: Any = None
    score_after: Any = None
    proposal: Any = None
    recoloured_path: Optional[str] = None
    panel_path: Optional[str] = None

# adapters
def _default_detector():
    try:
        from cvdcheck.chart_detector import detect_array
    except ImportError as e:
        raise NotImplementedError(
            "chart_detector.detect_array() does not exist."
        ) from e
    return detect_array

def _default_extractor():
    try:
        from cvdcheck.extract import extract_colours
    except ImportError as e:
        raise NotImplementedError(f"extract.extract_colours() does not exist yet (Hanna's module).") from e
    return extract_colours

def _default_recolourer():
    try:
        from cvdcheck.recolour import recolour
    except ImportError as e:
        raise NotImplementedError(f"recolour.recolour() does not exist yet (Hanna's module).") from e
    return recolour

def _extraction_errors():
    """Exception type(s) raised by Hanna's extractor when it cannot find 2 to 7 colours."""
    try:
        from cvdcheck.extract import ExtractionError
        return ExtractionError
    except ImportError:
        return ()

# helpers
def _load_full_rgb(path):
    """Full-size HxWx3 uint8, transparency composited onto white."""
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return np.asarray(bg.convert("RGB"))

def _gate(verdict, reason=""):
    return SimpleNamespace(verdict=verdict, reason=reason)

# run
def run(path, out_dir, force=False, T=15.0, *, detector=None, extractor=None, recolourer=None,
        make_panel=True):
    """Run the whole analysis on one image; returns a Report.

    force=True skips the "is it a chart?" gate (cli --force).
    detector / extractor / recolourer can be injected (tests, or while a module is not ready).
    """
    path, out_dir = Path(path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    report = Report(original_path=str(path), panel_path=str(out_dir / f"{path.stem}_panel.png"))
    rgb = _load_full_rgb(path)
    is_jpeg = path.suffix.lower() in (".jpg", ".jpeg")

    def finish():
        if make_panel:
            from cvdcheck.viz import make_panel as draw
            report.panel_path = draw(report)
        return report

    # gate
    if force:
        report.gate = _gate("CHART_SUPPORTED", "chart gate skipped (--force)")
    else:
        report.gate = (detector or _default_detector())(rgb)
        if report.gate.verdict != "CHART_SUPPORTED":
            return finish()

    # colours of the categories
    try:
        ex = (extractor or _default_extractor())(rgb, is_jpeg)
    except _extraction_errors() as e:                # e.g. JPEG noise gives too many colours
        report.gate = _gate("CHART_UNSUPPORTED", f"Colour extraction failed: {e}")
        return finish()
    report.extraction = ex
    palette = np.rint(np.asarray(ex.palette, dtype=np.float64)).clip(0, 255).astype(np.uint8)
    n = len(palette)
    if getattr(ex, "n", None) is None:
        try:
            ex.n = n
        except AttributeError:
            pass
    if not MIN_CATEGORIES <= n <= MAX_CATEGORIES:
        why = "too few colours (need at least 2)" if n < MIN_CATEGORIES else \
              f"too many categories ({n}); at most {MAX_CATEGORIES} can be mapped to Okabe-Ito"
        report.gate = _gate("CHART_UNSUPPORTED", f"{n} colour categories found: {why}")
        return finish()

    # score
    report.score_before = score_palette(palette, T)
    if report.score_before.score >= GOOD:
        return finish()                

    # propose, recolour, score again
    report.proposal = propose_palette(palette, T)
    new_rgb = (recolourer or _default_recolourer())(rgb, ex, report.proposal.new_palette)
    out_img = out_dir / f"{path.stem}_recoloured.png"
    Image.fromarray(np.asarray(new_rgb, dtype=np.uint8)).save(out_img)
    report.recoloured_path = str(out_img)
    report.score_after = report.proposal.score
    return finish()