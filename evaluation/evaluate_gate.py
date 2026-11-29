"""Evaluate the chart detector on the labelled corpus (owner: khaoula).

Runs detect() on every image of data/corpus/ground_truth.json and on every PNG
of data/non_charts/, prints accuracy, a confusion matrix and the most frequent
errors, and writes one record per image to a JSON file.

Usage (project root, package installed or PYTHONPATH=src):
    python evaluation/evaluate_gate.py --data data --out results/gate.json
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from cvdcheck.chart_detector import detect
from cvdcheck.gate.config import GateConfig
from cvdcheck.gate.types import Reason
from cvdcheck.gate.validation import InvalidImageError

# Our reason -> the label used in ground_truth.json.
LABEL_OF = {
    Reason.OK: "CHART_SUPPORTED",
    Reason.CONTINUOUS: "CHART_UNSUPPORTED/continuous",
    Reason.TOO_MANY_CATEGORIES: "CHART_UNSUPPORTED/too_many_categories",
    Reason.TOO_FEW_COLOURS: "CHART_UNSUPPORTED/too_few_colours",
    Reason.NOT_A_CHART: "NON_CHART",
    Reason.NO_COLOUR: "NON_CHART",
}
REJECTED = "REJECTED_BY_VALIDATION"


def truth_label(record: dict) -> str:
    if record["expected_verdict"] == "CHART_SUPPORTED":
        return "CHART_SUPPORTED"
    return f"CHART_UNSUPPORTED/{record['unsupported_reason']}"


def evaluate(data_dir: Path, cfg: GateConfig) -> list:
    records = json.loads((data_dir / "corpus/ground_truth.json").read_text(encoding="utf-8"))["images"]
    rows = []
    for record in records:
        result = detect(data_dir / record["file"], cfg)
        rows.append({
            "id": record["id"], "truth": truth_label(record), "pred": LABEL_OF[result.detail],
            "chart_type": record["chart_type"], "format": record["format"],
            "jpeg_quality": record["jpeg_quality"], "library": record["library"],
            "palette": record["palette_name"] or record["colourmap"],
            "n_true": record["n_categories"], "n_pred": len(result.categories),
            "chart_score": result.chart_score,
        })
    for path in sorted((data_dir / "non_charts").glob("*.png")):
        try:
            pred = LABEL_OF[detect(path, cfg).detail]
        except InvalidImageError as error:
            pred = f"{REJECTED}:{error.code}"
        rows.append({"id": path.stem, "truth": "NON_CHART", "pred": pred, "chart_type": "non_chart",
                     "format": path.suffix.lstrip("."), "jpeg_quality": None, "library": None,
                     "palette": None, "n_true": None, "n_pred": None, "chart_score": None})
    return rows


def print_report(rows: list, seconds: float) -> None:
    correct = sum(r["truth"] == r["pred"] for r in rows)
    print(f"images: {len(rows)}   accuracy: {correct}/{len(rows)} = {correct / len(rows):.1%}   ({seconds:.0f} s)")
    columns = sorted({r["pred"] for r in rows})
    matrix = {}
    for row in rows:
        matrix.setdefault(row["truth"], Counter())[row["pred"]] += 1
    print("\nconfusion matrix (rows = truth, columns = prediction)")
    print(" " * 34 + " ".join(f"{c[-18:]:>18}" for c in columns))
    for truth, counts in matrix.items():
        print(f"{truth:<34}" + " ".join(f"{counts.get(c, 0):>18}" for c in columns))
    errors = Counter((r["truth"], r["pred"]) for r in rows if r["truth"] != r["pred"])
    print("\nmost frequent errors")
    for (truth, pred), count in errors.most_common(8):
        print(f"  {count:>4}  {truth}  ->  {pred}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/gate.json"))
    args = parser.parse_args()
    start = time.time()
    rows = evaluate(args.data, GateConfig())
    print_report(rows, time.time() - start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nper-image results written to {args.out}")


if __name__ == "__main__":
    main()