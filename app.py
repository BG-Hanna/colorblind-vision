"""app.py - Streamlit dashboard for the CVD checker.   Owner: Sarah

WHAT IT IS FOR
    A one-page dashboard: upload a chart, see how it looks to people with
    protanopia / deuteranopia / tritanopia, get a score for each type + the
    average, and get a recoloured version with a safer palette.

HOW TO RUN  (project root, venv activated, after `pip install -e .`)
    streamlit run app.py

TWO MODES (automatic)
    - REAL  : an image is uploaded -> calls pipeline.run(path, out_dir) and shows the real Report.
    - DEMO  : nothing uploaded yet -> shows 4 example cases with FAKE data (viz.demo_report),
              clearly labelled, so a new user can see what the app does.

WHAT IT EXPECTS FROM THE REPORT  (same contract as viz.py, see its header)
    report.original_path, report.gate.verdict / .reason, report.extraction (.n, .palette optional),
    report.score_before / report.score_after (.score + .per_cvd[type]["score"], 0-100),
    report.proposal.new_palette (optional), report.recoloured_path, report.panel_path.
    Fields that do not apply are None: rejected, unsupported or already-good images are handled.

NOTE: it reuses a few helpers from viz.py (colour simulation, labels, demo data).
"""
import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from cvdcheck.score import GOOD, MARGINAL
from cvdcheck.viz import (CVD_TYPES, _DST_OKABE, _SRC_RG, _colour, _label, _load_rgb,
                          _simulate_image, _type_score, demo_report, make_panel)

try:
    from cvdcheck.pipeline import run
except ImportError:                            # only if the package is not installed correctly
    run = None

WORK = Path(tempfile.gettempdir()) / "cvdcheck_app"
WORK.mkdir(exist_ok=True)

DEMO_CASES = {"Needs fixing": "normal", "Already readable": "good",
              "Not supported": "unsupported", "Not a chart": "rejected"}

st.set_page_config(page_title="Colour-blind checker", layout="centered")

st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {max-width: 980px; padding-top: 2.4rem; padding-bottom: 3rem;}
h1 {font-weight: 650; letter-spacing: -0.02em; margin-bottom: 0;}
.cvd-sub {opacity: .65; margin: 2px 0 1.4rem 0;}
.cvd-card {border: 1px solid rgba(128,128,128,.28); border-radius: 12px; padding: 14px 16px;}
.cvd-label {font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; opacity: .6;}
.cvd-score {font-size: 1.9rem; font-weight: 600; line-height: 1.25; white-space: nowrap;}
.cvd-arrow {opacity: .4; font-weight: 400; padding: 0 .1em;}
.cvd-badge {display: inline-block; font-size: .7rem; font-weight: 600; color: #fff;
            padding: 2px 9px; border-radius: 999px;}
.cvd-sw {display: inline-block; width: 30px; height: 30px; border-radius: 7px; margin-right: 6px;
         border: 1px solid rgba(128,128,128,.4);}
.cvd-small {font-size: .8rem; opacity: .6;}
</style>
""", unsafe_allow_html=True)

st.title("Colour-blind checker")
st.markdown('<div class="cvd-sub">See how a chart looks to people with colour vision deficiency, '
            'and get a safer palette.</div>', unsafe_allow_html=True)

uploaded = st.file_uploader("Upload a chart", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
st.caption("PNG or JPG  ·  categorical charts with 2 to 7 colours")

demo_mode = uploaded is None or run is None
demo_kind = None
if demo_mode:
    if uploaded is not None:
        st.warning("The analysis pipeline is not connected yet, so your image was not analysed. "
                   "Showing a demo with fake data instead.")
    else:
        st.info("Demo mode: the examples below use fake data. Upload a chart to analyse your own.")
    choice = st.radio("Example", list(DEMO_CASES), horizontal=True, label_visibility="collapsed")
    demo_kind = DEMO_CASES[choice]


# ------------------------------------------------------------------ analysis
def get_result():
    """Run (or fake) the analysis once per input; keep it in session_state."""
    # the content hash, not name + size: two different charts can share both
    key = ("demo", demo_kind) if demo_mode else ("real", hashlib.md5(uploaded.getvalue()).hexdigest())
    if st.session_state.get("key") != key:
        if demo_mode:
            report = demo_report(demo_kind, out_dir=WORK)
        else:
            path = WORK / Path(uploaded.name).name
            path.write_bytes(uploaded.getvalue())
            with st.spinner("Analysing..."):
                report = run(str(path), str(WORK))
            if not getattr(report, "original_path", None):
                report.original_path = str(path)
        panel = getattr(report, "panel_path", None)
        if not panel or not Path(panel).exists():
            panel = make_panel(report, out_path=WORK / f"{Path(report.original_path).stem}_panel.png")
        st.session_state.update(key=key, report=report, panel=panel)
    return st.session_state["report"], st.session_state["panel"]


try:
    report, panel = get_result()
except FileNotFoundError as e:
    st.error(f"{e}")
    st.stop()
except Exception as e:                                    # real pipeline failed
    st.error(f"The analysis failed: {e}")
    st.stop()


# ------------------------------------------------------------------ widgets
def score_card(label, before, after=None):
    def badge(v):
        return f'<span class="cvd-badge" style="background:{_colour(v)}">{_label(v)}</span>'
    if after is None:
        score, badges = f"{before:.0f}", badge(before)
    else:
        score = f'{before:.0f}<span class="cvd-arrow">→</span>{after:.0f}'
        badges = f'{badge(before)} <span class="cvd-arrow">→</span> {badge(after)}'
    return (f'<div class="cvd-card"><div class="cvd-label">{label}</div>'
            f'<div class="cvd-score">{score}</div><div>{badges}</div></div>')


def swatches(title, hexes):
    boxes = "".join(f'<span class="cvd-sw" style="background:{h}" title="{h}"></span>' for h in hexes)
    return f'<div class="cvd-small">{title}</div><div style="margin:4px 0 14px 0">{boxes}</div>'


def to_hex(palette):
    return ["#%02X%02X%02X" % tuple(int(v) for v in c) for c in palette]


def views(img, score, first_caption):
    cols = st.columns(4)
    cols[0].image(img, caption=first_caption)
    for col, cvd in zip(cols[1:], CVD_TYPES):
        caption = cvd.capitalize()
        if score is not None:
            s = _type_score(score, cvd)
            caption += f"  ·  {s:.0f}  ·  {_label(s)}"
        col.image(_simulate_image(img, cvd), caption=caption)


# ------------------------------------------------------------------ result
verdict = report.gate.verdict
before, after = report.score_before, report.score_after
original = _load_rgb(report.original_path)
n = getattr(getattr(report, "extraction", None), "n", None)

st.divider()
if verdict == "NON_CHART":
    st.subheader("This does not look like a chart")
    st.write(report.gate.reason)
    st.image(original, width=320)
    st.stop()

if verdict == "CHART_UNSUPPORTED":
    st.subheader("This chart cannot be recoloured")
    st.write(report.gate.reason)
elif after is not None:
    st.subheader("Recolouring suggested")
    st.write(f"{n} colour categories found. The current palette is hard to tell apart for some viewers."
             if n else "The current palette is hard to tell apart for some viewers.")
elif before is not None and before.score >= GOOD and \
        min(_type_score(before, cvd) for cvd in CVD_TYPES) >= MARGINAL:
    st.subheader("Already readable")
    st.write("The palette is readable for all three types. No recolouring needed.")
else:
    st.subheader("No clearly better palette")
    st.write(getattr(report, "note", None)
             or "The palette is not ideal, but the safer palette we can offer would not "
                "improve it enough to be worth changing.")

if before is not None:
    cols = st.columns(4)
    cols[0].markdown(score_card("Average", before.score, after.score if after else None), unsafe_allow_html=True)
    for col, cvd in zip(cols[1:], CVD_TYPES):
        col.markdown(score_card(cvd.capitalize(), _type_score(before, cvd),
                                _type_score(after, cvd) if after else None), unsafe_allow_html=True)
    st.write("")

if after is not None and report.recoloured_path:
    tab_before, tab_after = st.tabs(["Before", "After"])
    with tab_before:
        views(original, before, "Original")
    with tab_after:
        views(_load_rgb(report.recoloured_path), after, "Recoloured")
else:
    views(original, before, "Original")

# palettes: real ones if the pipeline provides them, the demo ones for the fake example
found = getattr(getattr(report, "extraction", None), "palette", None)
new = getattr(getattr(report, "proposal", None), "new_palette", None)
if found is not None and new is not None:
    st.markdown(swatches("Colours found", to_hex(found)) + swatches("Suggested colours", to_hex(new)),
                unsafe_allow_html=True)
elif getattr(report, "is_demo", False) and demo_kind == "normal":
    st.markdown(swatches("Colours found", _SRC_RG) + swatches("Suggested colours", _DST_OKABE),
                unsafe_allow_html=True)

st.divider()
left, right, _ = st.columns([1, 1, 2])
left.download_button("Download panel", Path(panel).read_bytes(), file_name=Path(panel).name, mime="image/png")
if after is not None and report.recoloured_path:
    right.download_button("Download recoloured", Path(report.recoloured_path).read_bytes(),
                          file_name=Path(report.recoloured_path).name, mime="image/png")
st.markdown('<div class="cvd-small">Scores go from 0 to 100: 80 and above is good, 50 to 79 is marginal, '
            'below 50 is poor. Colour vision simulation: Machado et al. (2009).</div>', unsafe_allow_html=True)