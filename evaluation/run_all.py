"""run_all.py - evaluates the whole pipeline on the corpus.   Owner: Sarah

WHAT IT DOES
    Runs pipeline.run() on every image of data/corpus/ (400) and data/non_charts/ (14),
    compares the results with data/corpus/ground_truth.json and prints the accuracy.
    These tables and figures are what the report and the slides use.

RUN (project root, venv activated, after `pip install -e .`)
    python evaluation/run_all.py            # everything (a few minutes)
    python evaluation/run_all.py --quick    # every 4th image (about a minute)
    python evaluation/run_all.py --panels   # also save a before/after panel per image
    python evaluation/run_all.py --workers 4   # use 4 processes (default: up to 4)

OUTPUT  (results/eval/)
    summary.md        headline numbers + tables, readable as is
    per_image.csv     one row per image (verdicts, scores, extraction error, ...)
    tables/*.csv      one csv per table
    figures/*.png     confusion matrix, accuracy per condition, scores before/after

WHAT IS MEASURED
    1. Gate         : is the image a chart? 3 classes (not a chart / unsupported / supported).
                      Flat non-charts (logos, text) may be called 'unsupported' instead of 'not a chart':
                      harmless, so the line that matters is 'non-charts accepted as charts'.
    2. Pipeline     : final verdict, by condition (PNG, transparent PNG, JPG quality 95/75/50)
    3. Extraction   : right number of colours? distance (CIEDE2000) to the true colours
    4. Score        : does it rank bad palettes below good ones? same score from true colours?
    5. Recolouring  : re-extract the repainted image, re-score it: is it really more readable?
    6. Threshold T  : how the score changes with T = 10, 15, 20
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from skimage.color import deltaE_ciede2000, rgb2lab

from cvdcheck.chart_detector import detect
from cvdcheck.extract import extract_colours
from cvdcheck.pipeline import _load_full_rgb, run
from cvdcheck.score import GOOD, score_palette
from cvdcheck.viz import CVD_TYPES, _type_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
T_VALUES = (10, 15, 20)
VERDICTS = ["NON_CHART", "CHART_UNSUPPORTED", "CHART_SUPPORTED"]
BLUE, ORANGE = "#0072B2", "#E69F00"            # Okabe-Ito (colour-blind safe)
KEEP = ["id", "file", "expected_verdict", "format", "transparent", "jpeg_quality", "library",
        "chart_type", "palette_name", "expected_quality", "n_categories", "dpi", "unsupported_reason"]


# ------------------------------------------------------------------ helpers
def verdict_str(v):
    return str(getattr(v, "value", v))


def hex_to_rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def true_palette(hexes):
    return np.array([hex_to_rgb(h) for h in hexes], dtype=np.uint8)


def matched_de(found, true_hex):
    """Mean CIEDE2000 between found colours and true colours (best one-to-one matching)."""
    f = rgb2lab(np.asarray(found, float).reshape(1, -1, 3) / 255)[0]
    t = rgb2lab(true_palette(true_hex).astype(float).reshape(1, -1, 3) / 255)[0]
    d = np.array([[float(deltaE_ciede2000(a, b)) for b in t] for a in f])
    r, c = linear_sum_assignment(d)
    return float(d[r, c].mean())


def load_records(quick):
    gt = json.load(open(DATA / "corpus" / "ground_truth.json", encoding="utf-8"))["images"]
    recs = [dict(r, path=DATA / r["file"]) for r in gt]
    for p in sorted((DATA / "non_charts").glob("*.png")):
        recs.append({"id": f"nonchart_{p.stem}", "file": f"non_charts/{p.name}", "path": p,
                     "expected_verdict": "NON_CHART", "format": "png", "transparent": False,
                     "palette_hex": None})
    missing = [r["file"] for r in recs if not r["path"].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} image(s) missing (e.g. {missing[0]}).\n"
                         "Run: python evaluation/generate_corpus.py  and  python evaluation/make_test_data.py")
    return recs[::4] if quick else recs


def condition(row):
    if row["expected_verdict"] == "NON_CHART":
        return "non-chart image"
    if row["format"] == "jpg":
        return f"JPG q{int(row['jpeg_quality'])}"
    return "PNG transparent" if row["transparent"] else "PNG white"


# -------------------------------------------------------------- one image
def evaluate_one(r, out_dir, panels):
    cap = {}

    def detector(rgb):
        cap["gate"] = detect(rgb)
        return cap["gate"]

    row = {k: r.get(k) for k in KEEP}
    t0 = time.time()
    try:
        rep = run(r["path"], out_dir / "images", detector=detector, make_panel=panels)
    except Exception as e:                                   # a crash is a result too
        row.update(error=repr(e)[:150], final_verdict="ERROR",
                   gate_verdict=verdict_str(cap["gate"].verdict) if "gate" in cap else "ERROR")
        return row
    row["seconds"] = time.time() - t0
    row["gate_verdict"] = verdict_str(cap["gate"].verdict)
    row["final_verdict"] = verdict_str(rep.gate.verdict)
    row["reason"] = getattr(rep.gate, "reason", "")

    if r.get("palette_hex") and r["expected_verdict"] == "CHART_SUPPORTED":
        row["score_true"] = score_palette(true_palette(r["palette_hex"]), 15).score

    ex = rep.extraction
    if ex is not None:
        pal = np.rint(np.asarray(ex.palette, float)).clip(0, 255).astype(np.uint8)
        row["n_found"] = len(pal)
        if r.get("palette_hex"):
            row["matched_de"] = matched_de(pal, r["palette_hex"])
        for T in T_VALUES:
            row[f"score_T{T}"] = score_palette(pal, T).score

    if rep.score_before is not None:
        row["score_before"] = rep.score_before.score
        for c in CVD_TYPES:
            row[f"before_{c}"] = _type_score(rep.score_before, c)
    if rep.recoloured_path and rep.score_after is not None:
        row["recoloured"] = True
        row["score_after"] = rep.score_after.score
        for c in CVD_TYPES:
            row[f"after_{c}"] = _type_score(rep.score_after, c)
        try:                                     # independent check on the repainted image
            ex2 = extract_colours(_load_full_rgb(rep.recoloured_path), False)
            pal2 = np.rint(np.asarray(ex2.palette, float)).clip(0, 255).astype(np.uint8)
            row["n_after"] = len(pal2)
            row["score_after_rescored"] = score_palette(pal2, 15).score
        except Exception:
            row["n_after"] = None
    return row


# ---------------------------------------------------------------- tables
def pct(x):
    return round(100 * float(x), 1)


def build_tables(df):
    T = {}
    df = df.copy()
    df["condition"] = df.apply(condition, axis=1)
    df["gate_ok"] = df.gate_verdict == df.expected_verdict
    df["final_ok"] = df.final_verdict == df.expected_verdict

    cm = (pd.crosstab(df.expected_verdict, df.gate_verdict)
          .reindex(index=VERDICTS, columns=VERDICTS + [c for c in df.gate_verdict.unique() if c not in VERDICTS],
                   fill_value=0))
    T["gate_confusion"] = cm.reset_index().rename(columns={"expected_verdict": "expected \\ gate says"})
    recall = pd.DataFrame({"class": VERDICTS, "n": [int(cm.loc[v].sum()) for v in VERDICTS],
                           "recall_%": [pct(cm.loc[v, v] / cm.loc[v].sum()) if cm.loc[v].sum() else np.nan
                                        for v in VERDICTS]})
    T["gate_recall"] = recall

    nonc = df[df.expected_verdict == "NON_CHART"]
    if len(nonc):                                  # what happens to images that are not charts
        T["non_chart_outcomes"] = nonc.final_verdict.value_counts().rename_axis("final verdict").reset_index(name="n")
    T["accuracy_by_condition"] = (df.groupby("condition")
                                  .agg(n=("id", "count"), gate_acc=("gate_ok", "mean"), final_acc=("final_ok", "mean"),
                                       crashes=("final_verdict", lambda s: int((s == "ERROR").sum())))
                                  .assign(gate_acc=lambda d: d.gate_acc.map(pct), final_acc=lambda d: d.final_acc.map(pct))
                                  .reset_index())
    png = df[(df.format == "png") & df.library.notna()]
    for col, name in (("chart_type", "accuracy_by_chart_type"), ("library", "accuracy_by_library")):
        T[name] = (png.groupby(col).agg(n=("id", "count"), final_acc=("final_ok", "mean"))
                   .assign(final_acc=lambda d: d.final_acc.map(pct)).reset_index())

    sup = df[(df.expected_verdict == "CHART_SUPPORTED") & df.n_found.notna()]
    sup = sup.assign(k_ok=sup.n_found == sup.n_categories)
    T["extraction"] = (sup.groupby("condition").agg(n=("id", "count"), k_correct=("k_ok", "mean"),
                                                    mean_matched_dE=("matched_de", "mean"))
                       .assign(k_correct=lambda d: d.k_correct.map(pct), mean_matched_dE=lambda d: d.mean_matched_dE.round(2))
                       .reset_index())

    white = df[(df.condition == "PNG white") & (df.expected_verdict == "CHART_SUPPORTED")]
    T["score_by_palette"] = (white.groupby(["palette_name", "expected_quality"])
                             .agg(n=("id", "count"), score_true=("score_true", "mean"), score_found=("score_before", "mean"))
                             .round(1).reset_index().sort_values("score_true"))
    pairs = []
    for _, g in white.groupby(["library", "chart_type", "dpi"]):
        bad, good = g[g.expected_quality == "bad"], g[g.expected_quality == "good"]
        for a in bad.score_before.dropna():
            for b in good.score_before.dropna():
                pairs.append(a < b)
    T["score_order"] = pd.DataFrame([{"bad_vs_good_pairs": len(pairs),
                                      "bad_below_good_%": pct(np.mean(pairs)) if pairs else np.nan,
                                      "mean_abs_diff_found_vs_true": round(float((white.score_before - white.score_true).abs().mean()), 2)}])

    rec = df[df.get("recoloured", False) == True]  # noqa: E712
    if len(rec):
        T["recolouring"] = pd.DataFrame([{
            "n_recoloured": len(rec), "mean_before": rec.score_before.mean().round(1),
            "mean_after_proposed": rec.score_after.mean().round(1),
            "mean_after_rescored": rec.score_after_rescored.mean().round(1),
            "rescored_good_%": pct((rec.score_after_rescored >= GOOD).mean()),
            "categories_preserved_%": pct((rec.n_after == rec.n_found).mean())}])
        T["recolouring_by_type"] = pd.DataFrame(
            [{"type": c, "before": rec[f"before_{c}"].mean().round(1), "after": rec[f"after_{c}"].mean().round(1)}
             for c in CVD_TYPES])
    ext = df[(df.expected_verdict == "CHART_SUPPORTED") & df.score_T15.notna()]
    T["sensitivity_T"] = pd.DataFrame([{"T": t, "mean_score": ext[f"score_T{t}"].mean().round(1),
                                        "good_%": pct((ext[f"score_T{t}"] >= GOOD).mean())} for t in T_VALUES])
    T["timing"] = df.groupby("condition").seconds.mean().round(2).rename("mean_seconds").reset_index()
    return T, df


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------- figures
def figures(T, df, fig_dir):
    cm = T["gate_confusion"].set_index(T["gate_confusion"].columns[0])[VERDICTS]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(3), [v.replace("CHART_", "").replace("_", " ").lower() for v in VERDICTS])
    ax.set_yticks(range(3), [v.replace("CHART_", "").replace("_", " ").lower() for v in VERDICTS])
    ax.set_xlabel("gate says"); ax.set_ylabel("truth"); ax.set_title("Gate: confusion matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm.values[i, j]), ha="center", va="center",
                    color="white" if cm.values[i, j] > cm.values.max() / 2 else "black", fontsize=13)
    fig.tight_layout(); fig.savefig(fig_dir / "gate_confusion.png", dpi=150); plt.close(fig)

    a = T["accuracy_by_condition"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(a))
    ax.bar(x - 0.2, a.gate_acc, 0.4, label="gate", color=BLUE)
    ax.bar(x + 0.2, a.final_acc, 0.4, label="final verdict", color=ORANGE)
    ax.set_xticks(x, a.condition, rotation=20); ax.set_ylim(0, 105); ax.set_ylabel("accuracy (%)")
    ax.set_title("Verdict accuracy by image condition"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / "accuracy_by_condition.png", dpi=150); plt.close(fig)

    w = df[(df.condition == "PNG white") & (df.expected_verdict == "CHART_SUPPORTED") & df.score_before.notna()].copy()
    w["after"] = w.score_after.fillna(w.score_before)
    g = w.groupby("palette_name").agg(before=("score_before", "mean"), after=("after", "mean")).sort_values("before")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.before, 0.4, label="before", color=BLUE)
    ax.bar(x + 0.2, g.after, 0.4, label="after recolouring", color=ORANGE)
    ax.axhline(GOOD, color="#555", lw=1, ls="--"); ax.text(len(g) - 0.5, GOOD + 1.5, "good (80)", ha="right", fontsize=9)
    ax.set_xticks(x, g.index, rotation=20); ax.set_ylim(0, 108); ax.set_ylabel("average score")
    ax.set_title("Accessibility score before / after recolouring"); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "scores_before_after.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ main
def _job(args):
    return evaluate_one(*args)


def main():
    ap = argparse.ArgumentParser(description="Evaluate the CVD checker on the corpus.")
    ap.add_argument("--quick", action="store_true", help="every 4th image only")
    ap.add_argument("--panels", action="store_true", help="also save a before/after panel per image")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="parallel processes")
    ap.add_argument("--out", default=str(ROOT / "results" / "eval"))
    args = ap.parse_args()

    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)

    recs = load_records(args.quick)
    rows, t0 = [], time.time()
    jobs = [(r, out, args.panels) for r in recs]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(_job, jobs, chunksize=4)
            for i, row in enumerate(results, 1):
                rows.append(row)
                if i % 25 == 0 or i == len(recs):
                    print(f"  {i}/{len(recs)} images  ({time.time() - t0:.0f}s)", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            rows.append(_job(job))
            if i % 25 == 0 or i == len(recs):
                print(f"  {i}/{len(recs)} images  ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    for col in ("recoloured", "n_after", "score_after", "score_after_rescored", "n_found", "score_true", "score_before"):
        if col not in df:
            df[col] = np.nan
    T, df = build_tables(df)
    df.to_csv(out / "per_image.csv", index=False)
    for name, t in T.items():
        t.to_csv(out / "tables" / f"{name}.csv", index=False)
    figures(T, df, out / "figures")

    rec, ext, so = T["gate_recall"], T["extraction"], T["score_order"].iloc[0]
    gate_acc, final_acc = pct(df.gate_ok.mean()), pct(df.final_ok.mean())
    headline = [
        f"Images evaluated            : {len(df)}  (crashes: {int((df.final_verdict == 'ERROR').sum())})",
        f"Gate accuracy (3 classes)   : {gate_acc}%",
        f"Final verdict accuracy      : {final_acc}%",
        f"Gate recall per class       : " + ", ".join(f"{c.replace('CHART_', '').lower()} {v}%" for c, v in zip(rec["class"], rec["recall_%"])),
        f"Right number of colours     : " + ", ".join(f"{r['condition']} {r['k_correct']}%" for _, r in ext.iterrows()),
        f"Score: bad palette < good   : {so['bad_below_good_%']}%  ({int(so['bad_vs_good_pairs'])} pairs)",
    ]
    nonc = df[df.expected_verdict == "NON_CHART"]
    if len(nonc):
        headline.append(f"Non-charts accepted as charts: {int((nonc.final_verdict == 'CHART_SUPPORTED').sum())} of {len(nonc)}")
    if "recolouring" in T:
        r0 = T["recolouring"].iloc[0]
        headline.append(f"Recoloured charts now good  : {r0['rescored_good_%']}%  (mean {r0['mean_before']} -> {r0['mean_after_rescored']})")
    print("\n" + "\n".join(headline))

    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write("# Evaluation summary\n\n```\n" + "\n".join(headline) + "\n```\n")
        for name, t in T.items():
            f.write(f"\n## {name}\n\n{md(t)}\n")
    print(f"\nResults written to {out}  (open summary.md)")


if __name__ == "__main__":
    main()