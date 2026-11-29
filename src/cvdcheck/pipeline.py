from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
import numpy as np
from PIL import Image
from cvdcheck.palette import OKABE_ITO, propose_palette
from cvdcheck.score import GOOD, MARGINAL, score_palette

MIN_CATEGORIES, MAX_CATEGORIES = 2, len(OKABE_ITO)
MIN_GAIN = 10      # recolour only if the proposal raises the average score by at least this much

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
    palette_after: Any = None      # colours found again in the recoloured image
    note: Optional[str] = None     # why a recolouring was dropped, if it was

# adapters
def _default_detector() -> Callable[..., Any]:
    try:
        from cvdcheck.chart_detector import detect_array
    except ImportError as e:
        raise NotImplementedError(
            "chart_detector.detect_array() does not exist."
        ) from e
    return detect_array

def _default_extractor() -> Callable[..., Any]:
    try:
        from cvdcheck.extract import extract_colours
    except ImportError as e:
        raise NotImplementedError(f"extract.extract_colours() does not exist yet (Hanna's module).") from e
    return extract_colours

def _default_recolourer() -> Callable[..., Any]:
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

def _score_output(new_rgb, ex, fallback, T):
    """Score what was really painted: the median colour, in the recoloured image,
    of the pixels of each category. Falls back to the proposal's score if that fails."""
    img = np.asarray(new_rgb, dtype=np.uint8)[..., :3]
    labels = np.asarray(ex.labels)
    if img.shape[:2] != labels.shape:
        return fallback, None
    pal = []
    for i in range(ex.n):
        mask = labels == i
        if not mask.any():
            return fallback, None
        pal.append(np.median(img[mask], axis=0))
    pal = np.rint(pal).clip(0, 255).astype(np.uint8)
    return score_palette(pal, T), pal

# run
def run(path, out_dir, force=False, T=15.0, *, detector=None, extractor=None, recolourer=None,
        make_panel=True):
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
    if not MIN_CATEGORIES <= n <= MAX_CATEGORIES:
        why = "too few colours (need at least 2)" if n < MIN_CATEGORIES else \
              f"too many categories ({n}); at most {MAX_CATEGORIES} can be mapped to Okabe-Ito"
        report.gate = _gate("CHART_UNSUPPORTED", f"{n} colour categories found: {why}")
        return finish()

    # score
    report.score_before = score_palette(palette, T)
    worst_type = min(d["score"] for d in report.score_before.per_cvd.values())
    if report.score_before.score >= GOOD and worst_type >= MARGINAL:
        return finish()                # readable for every type: nothing to recolour

    # propose, recolour, score again
    proposal = propose_palette(palette, T)
    if proposal.score.score < report.score_before.score + MIN_GAIN:
        return finish()                # recolouring would not clearly help: leave the chart alone
    report.proposal = proposal
    new_rgb = (recolourer or _default_recolourer())(rgb, ex, proposal.new_palette)
    out_img = out_dir / f"{path.stem}_recoloured.png"
    Image.fromarray(np.asarray(new_rgb, dtype=np.uint8)).save(out_img)
    report.recoloured_path = str(out_img)
    report.score_after, report.palette_after = _score_output(
        new_rgb, ex, fallback=proposal.score, T=T)

    if report.score_after.score <= report.score_before.score:
        report.note = (f"Recolouring dropped: the repainted chart scored "
                       f"{report.score_after.score:.0f}, not better than the original "
                       f"({report.score_before.score:.0f}).")
        report.recoloured_path = None
        report.score_after = report.palette_after = report.proposal = None
        out_img.unlink(missing_ok=True)
    return finish()