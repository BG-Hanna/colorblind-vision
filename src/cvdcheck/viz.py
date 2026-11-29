"""viz.py - make_panel(report): draws the before/after picture.   Owner: Sarah

WHAT IT IS FOR
    The pipeline produces numbers (scores, palettes). Nobody can judge a colour
    problem from numbers, so make_panel(report) turns one `Report` into ONE PNG:

        row 1  BEFORE : the original chart + what a protan / deutan / tritan
                        person sees (3 simulated views), one score under each
                        view and the average score under the original
        row 2  AFTER  : the same for the recoloured chart

    It only DRAWS. It never computes a score or a palette itself: it reads what
    the other modules already put in the report.

WHO CALLS IT, AND WHERE
    - pipeline.run()  (Fairouz): at the very end, once the report is complete:
          report.panel_path = make_panel(report)
    - cli.py          (Sarah) : prints the scores and shows where the panel was saved
    - app.py          (Sarah) : displays the panel in the Streamlit dashboard
    - evaluation/run_all.py (Sarah): one panel per corpus image
    - slides / report: the best panels are the demo figures
    Khaoula / Hanna: you do NOT need to call it. Just fill your part of the Report.

WHAT IT READS FROM THE REPORT  (plain attribute access)
    report.original_path          path of the input image     <- Fairouz: please add this field
    report.gate.verdict           "NON_CHART" | "CHART_UNSUPPORTED" | "CHART_SUPPORTED"
    report.gate.reason            str, shown when not supported
    report.extraction.n           number of categories found (optional, shown in the header)
    report.score_before           ScoreResult or None   (.score, .per_cvd{"protan"|"deutan"|"tritan": {"score": ..}})
    report.score_after            ScoreResult or None
    report.recoloured_path        path of the recoloured image or None
    report.panel_path             where to save the PNG
    Scores are expected on a 0-100 scale (per type AND average).
    Fields that do not apply (rejected / unsupported / already good) are None: that is handled.

COLOUR-BLIND SIMULATION
    Uses cvdcheck.cvd.simulate(palette_Kx3_uint8, "protan"|"deutan"|"tritan") (Fairouz) as soon as it
    exists, applied to every pixel. Until then a temporary fallback is used (Machado 2009 matrices),
    so the panel can already be tested. The fallback is removed automatically once simulate() exists.

TRY IT NOW (fake data, no other module needed)
    pip install -e .
    python -m cvdcheck.viz          -> results/demo_panels/*.png   (needs data/corpus, see evaluation/generate_corpus.py)
"""
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

try:                                   # Fairouz's real simulation, once it exists
    from cvdcheck.cvd import simulate as _official_simulate
except ImportError:
    _official_simulate = None

CVD_TYPES = ("protan", "deutan", "tritan")
CVD_TITLES = {"protan": "Protanopia (no red)", "deutan": "Deuteranopia (no green)",
              "tritan": "Tritanopia (no blue)"}
# Okabe-Ito colours (colour-blind safe: this tool must not use a red/green scale itself).
# The word (good / marginal / poor) is always printed too, so colour is never the only signal.
GOOD, MARGINAL, POOR = "#009E73", "#E69F00", "#D55E00"
MAX_WIDTH = 600                         # images are shrunk before simulation (speed)


# ------------------------------------------------------------- simulation
_MACHADO_SEV1 = {                       # Machado et al. 2009, severity 1.0, linear RGB
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}


def _fallback_simulate(flat, cvd):
    """TEMPORARY stand-in for cvdcheck.cvd.simulate (Kx3 uint8 -> Kx3 uint8)."""
    x = flat.astype(np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    out = np.clip(lin @ np.array(_MACHADO_SEV1[cvd]).T, 0.0, 1.0)
    srgb = np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)
    return (srgb * 255 + 0.5).astype(np.uint8)


def _simulate_image(rgb, cvd):
    flat = rgb.reshape(-1, 3)
    if _official_simulate is not None:
        out = _official_simulate(flat, cvd)
    else:
        out = _fallback_simulate(flat, cvd)
    return np.asarray(out, dtype=np.uint8).reshape(rgb.shape)


# ---------------------------------------------------------------- helpers
def _load_rgb(path):
    """Open an image, put transparency on white, shrink it, return HxWx3 uint8."""
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    im = bg.convert("RGB")
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.Resampling.LANCZOS)
    return np.asarray(im)


def _label(score):
    return "good" if score >= 80 else "marginal" if score >= 50 else "poor"


def _colour(score):
    return GOOD if score >= 80 else MARGINAL if score >= 50 else POOR


def _type_score(score_result, cvd):
    d = score_result.per_cvd[cvd]
    return d["score"] if isinstance(d, dict) else d.score


def _badge(ax, text, score):
    ax.text(0.5, -0.04, text, transform=ax.transAxes, ha="center", va="top", fontsize=10,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.35", fc=_colour(score), ec="none"))


# ------------------------------------------------------------- make_panel
def make_panel(report, out_path=None):
    """Draw the before/after panel for `report`, save it as PNG, return the path."""
    out_path = Path(out_path or report.panel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    verdict = report.gate.verdict if report.gate is not None else "NON_CHART"
    reason = (report.gate.reason if report.gate is not None else "") or ""
    original = _load_rgb(report.original_path)

    # which rows to draw, and an optional note
    rows = [("BEFORE (original)", original, report.score_before)]
    note = None
    if verdict == "NON_CHART":
        note = "Not a chart.\n" + reason
    elif verdict == "CHART_UNSUPPORTED":
        note = "Chart not supported for recolouring.\n" + reason
    elif report.score_after is None or report.recoloured_path is None:
        before = report.score_before
        note = ("No recolouring needed: the palette is already readable (score >= 80)."
                if before is not None and before.score >= 80 else "Not recoloured.")
    else:
        rows.append(("AFTER (recoloured)", _load_rgb(report.recoloured_path), report.score_after))

    show_sims = verdict != "NON_CHART"
    n_rows = len(rows)
    fig = Figure(figsize=(12 if show_sims else 9, 3.1 * n_rows + 1.1), facecolor="white")
    ncols = 4 if show_sims else 2
    gs = fig.add_gridspec(n_rows, ncols, left=0.03, right=0.97, top=1 - 0.9 / (3.1 * n_rows + 1.1),
                          bottom=0.08, hspace=0.3, wspace=0.08)

    for r, (title, img, score) in enumerate(rows):
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        if score is not None:
            _badge(ax, f"Average {score.score:.0f} - {_label(score.score)}", score.score)
        if not show_sims:
            axn = fig.add_subplot(gs[r, 1])         # rejected image: the message goes next to it
            axn.set_axis_off()
            axn.text(0.5, 0.5,  note or "", ha="center", va="center", fontsize=12, style="italic", wrap=True)
            continue
        for c, cvd in enumerate(CVD_TYPES, start=1):
            axs = fig.add_subplot(gs[r, c])
            axs.imshow(_simulate_image(img, cvd))
            axs.set_axis_off()
            axs.set_title(CVD_TITLES[cvd], fontsize=10, loc="left")
            if score is not None:
                s = _type_score(score, cvd)
                _badge(axs, f"{s:.0f} - {_label(s)}", s)

    # header
    n = getattr(getattr(report, "extraction", None), "n", None)
    head = f"{Path(report.original_path).name}  |  {verdict}" + (f"  |  {n} categories" if n else "")
    fig.text(0.03, 0.985, head, ha="left", va="top", fontsize=12, fontweight="bold")
    if getattr(report, "is_demo", False):
        fig.text(0.97, 0.985, "DEMO - scores are fake", ha="right", va="top", fontsize=11,
                 color=POOR, fontweight="bold")
    if _official_simulate is None:
        fig.text(0.97, 0.01, "temporary simulation (cvdcheck.cvd.simulate not available yet)",
                 ha="right", va="bottom", fontsize=7, color="#777777")
    if note and show_sims:
        fig.text(0.5, 0.03, note, ha="center", va="bottom", fontsize=11, style="italic")

    fig.savefig(out_path, dpi=110, facecolor="white")
    return str(out_path)


# ------------------------------------------------------------ demo (fake)
ROOT = Path(__file__).resolve().parents[2]
_SRC_RG = ["#D62728", "#2CA02C", "#E8743B", "#8BC34A", "#8E1B1B"]
_DST_OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2"]


def _hex(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.int16)


def _fake_score(p, d, t):
    avg = (p + d + t) / 3
    return SimpleNamespace(score=avg, label=_label(avg),
                           per_cvd={k: {"score": v} for k, v in zip(CVD_TYPES, (p, d, t))})


def _fake_recolour(src, dst):
    """Demo only: swap the red/green palette for Okabe-Ito (nearest colour, flat pixels only)."""
    arr = np.asarray(Image.open(src).convert("RGB")).astype(np.int16)
    srcs = np.stack([_hex(h) for h in _SRC_RG])
    dist = np.abs(arr[:, :, None, :] - srcs[None, None]).sum(axis=3)
    idx, near = dist.argmin(axis=2), dist.min(axis=2) < 30
    out = arr.copy()
    for i, h in enumerate(_DST_OKABE):
        out[near & (idx == i)] = _hex(h)
    Image.fromarray(out.astype(np.uint8)).save(dst)


def demo_report(kind="normal", out_dir=None):
    """A FAKE Report (made-up scores) so the panel can be tested without the other modules."""
    out_dir = Path(out_dir or ROOT / "results" / "demo_panels")
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = ROOT / "data" / "corpus" / "png"
    pick = {"normal": corpus / "mpl_line_red_green_dpi100.png",
            "good": corpus / "mpl_line_okabe_ito_dpi100.png",
            "unsupported": corpus / "mpl_heatmap_jet_dpi100.png",
            "rejected": ROOT / "data" / "non_charts" / "cat.png"}[kind]
    if not pick.exists():
        raise FileNotFoundError(f"{pick} not found. Run: python evaluation/generate_corpus.py")

    rep = SimpleNamespace(is_demo=True, original_path=str(pick), extraction=None, proposal=None,
                          gate=None, score_before=None, score_after=None, recoloured_path=None,
                          panel_path=str(out_dir / f"demo_{kind}.png"))
    if kind == "normal":
        rep.gate = SimpleNamespace(verdict="CHART_SUPPORTED", reason="")
        rep.extraction = SimpleNamespace(n=5)
        rep.score_before = _fake_score(22, 18, 71)
        rep.score_after = _fake_score(88, 90, 93)
        rep.recoloured_path = str(out_dir / "demo_normal_recoloured.png")
        _fake_recolour(pick, rep.recoloured_path)
    elif kind == "good":
        rep.gate = SimpleNamespace(verdict="CHART_SUPPORTED", reason="")
        rep.extraction = SimpleNamespace(n=5)
        rep.score_before = _fake_score(84, 82, 91)
    elif kind == "unsupported":
        rep.gate = SimpleNamespace(verdict="CHART_UNSUPPORTED", reason="Continuous colourmap detected; categorical recolouring not applicable")
    else:
        rep.gate = SimpleNamespace(verdict="NON_CHART", reason="Looks like a photo or non-chart image")
    return rep


if __name__ == "__main__":
    for k in ("normal", "good", "unsupported", "rejected"):
        print("written:", make_panel(demo_report(k)))