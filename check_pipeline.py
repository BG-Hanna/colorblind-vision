import sys
import tempfile
from pathlib import Path

from cvdcheck.pipeline import run

# file, expected number of categories (None = not checked), must be recoloured (None = not checked)
CASES = [
    ("data/corpus/png/mpl_scatter_red_green_dpi100.png", 5, True),     # Oceania, share 0.00048
    ("data/corpus/png/sns_scatter_red_green_dpi100_transparent.png", None, True),  # alpha on white
    ("data/corpus/png/mpl_bar_pastel_dpi100.png", 5, True),
    ("data/corpus/jpg/mpl_bar_pastel_dpi100_q75.jpg", 5, True),
    ("data/corpus/png/mpl_bar_okabe_ito_dpi100.png", 5, False),         # already good: left alone
    ("data/corpus/jpg/mpl_bar_okabe_ito_dpi100_q75.jpg", 5, False),
]

KNOWN_OPEN = ["data/corpus/jpg/sns_pie_rainbow_jet_dpi100_q50.jpg"]


def main() -> int:
    out = Path(tempfile.mkdtemp(prefix="cvd_check_"))
    failures = 0
    for name, n_expected, recolour_expected in CASES:
        report = run(name, out, make_panel=False)
        n = report.extraction.n if report.extraction is not None else None
        recoloured = report.recoloured_path is not None
        before = f"{report.score_before.score:5.1f}" if report.score_before else "  -  "
        after = f"{report.score_after.score:5.1f}" if report.score_after else "  -  "
        problems = []
        if n_expected is not None and n != n_expected:
            problems.append(f"expected {n_expected} categories")
        if recolour_expected is not None and recoloured != recolour_expected:
            problems.append(f"expected recoloured={recolour_expected}")
        failures += bool(problems)
        print(f"{'OK  ' if not problems else 'FAIL'} {Path(name).name:<48} n={n}  "
              f"before={before} after={after}  {'; '.join(problems)}")
    for name in KNOWN_OPEN:
        report = run(name, out, make_panel=False)
        n = report.extraction.n if report.extraction is not None else None
        print(f"INFO {Path(name).name:<48} n={n}  (known open problem, expected 5)")
    print("\nall good" if not failures else f"\n{failures} case(s) changed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
