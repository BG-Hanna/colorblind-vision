"""cli.py - command-line tool for the CVD checker.   Owner: Sarah

WHAT IT IS FOR
    Run the whole pipeline on one image from the terminal, print the scores
    (one per colour-blindness type + the average) and save the before/after panel.
    It is a thin wrapper: all the real work is done by pipeline.run() (Fairouz)
    and viz.make_panel() (Sarah).

USAGE  (from the project root, venv activated, after `pip install -e .`)
    python -m cvdcheck.cli data/corpus/png/mpl_line_red_green_dpi100.png
    python -m cvdcheck.cli my_chart.png --out results/my_run --force
    python -m cvdcheck.cli --demo normal      # fake data, works before the pipeline exists
                                              # (normal | good | unsupported | rejected)

OPTIONS
    --out DIR     where the recoloured image and the panel are saved (default: results/cli)
    --force       skip the "is it a chart?" gate (only if pipeline.run() supports force=...)
    --demo KIND   use viz.demo_report(KIND): FAKE scores, for testing the output format
"""
import argparse
import inspect
import sys
from pathlib import Path

from cvdcheck.viz import CVD_TYPES, _label, _type_score, demo_report, make_panel


def _fmt(score_result, cvd=None):
    if score_result is None:
        return "-"
    value = score_result.score if cvd is None else _type_score(score_result, cvd)
    return f"{value:.0f}"


def print_report(report):
    gate = report.gate
    n = getattr(getattr(report, "extraction", None), "n", None)
    print(f"\nFile    : {Path(report.original_path).name}")
    print(f"Verdict : {gate.verdict}" + (f" ({n} categories)" if n else ""))
    if gate.reason:
        print(f"Reason  : {gate.reason}")

    before, after = report.score_before, report.score_after
    if before is None:
        print("\nNo score (image rejected or not supported).")
        return
    print(f"\n{'':10}{'Before':>8}{'After':>8}")
    for cvd in CVD_TYPES:
        print(f"{cvd.capitalize():10}{_fmt(before, cvd):>8}{_fmt(after, cvd):>8}")
    avg_after = f"{_fmt(after):>8}" if after is not None else f"{'-':>8}"
    print(f"{'Average':10}{_fmt(before):>8}{avg_after}")
    print(f"\nBefore: {_label(before.score)}" + (f"   After: {_label(after.score)}" if after is not None else ""))
    if after is None:
        print(getattr(report, "note", None)
              or "No recolouring was done (already readable, or no clearly better palette).")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cvdcheck", description="Check a chart for colour-blind readability.")
    ap.add_argument("image", nargs="?", help="path to a PNG/JPG chart")
    ap.add_argument("--out", default="results/cli", help="output folder (default: results/cli)")
    ap.add_argument("--force", action="store_true", help="skip the chart gate")
    ap.add_argument("--demo", choices=["normal", "good", "unsupported", "rejected"],
                    help="use FAKE demo data instead of the real pipeline")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        report = demo_report(args.demo, out_dir=out_dir)
    else:
        if not args.image:
            ap.error("give an image path, or use --demo")
        image = Path(args.image)
        if not image.exists():
            print(f"Error: {image} not found.")
            return 1
        try:
            from cvdcheck.pipeline import run
        except ImportError:
            print("pipeline.run() could not be imported: is the package installed "
                  "(pip install -e .)?\nUse --demo normal to test the output with fake data.")
            return 1
        kwargs = {"force": True} if args.force and "force" in inspect.signature(run).parameters else {}
        if args.force and not kwargs:
            print("Note: pipeline.run() has no 'force' option yet, ignoring --force.")
        report = run(str(image), str(out_dir), **kwargs)
        if not getattr(report, "original_path", None):      # until Fairouz adds the field
            report.original_path = str(image)

    # the pipeline may already have drawn the panel; otherwise draw it here
    panel = getattr(report, "panel_path", None)
    if not panel or not Path(panel).exists():
        panel = make_panel(report, out_path=out_dir / f"{Path(report.original_path).stem}_panel.png")

    print_report(report)
    print(f"\nPanel   : {panel}")
    if getattr(report, "recoloured_path", None):
        print(f"Recoloured image: {report.recoloured_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())