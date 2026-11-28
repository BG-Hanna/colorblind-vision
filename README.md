# CVD Checker

**Data Visualization project, Theme 3:** *a reviewer says your figures are unreadable for colour-blind readers. Build a tool that checks any figure automatically, scores its accessibility, and recolours it while keeping the categories distinguishable.*

Team: Merah Khaoula, Bouhouita Guermech Hanna, Cheikh Bassa Fairouz, Djerrab Sarah.

## What it does
Give it a chart image (PNG or JPG). It:
1. checks that the image is a chart the tool can handle (categorical, 2 to 7 colours);
2. finds the category colours;
3. simulates protanopia, deuteranopia and tritanopia (Machado et al. 2009) and scores the palette from 0 to 100 for each type, plus the average;
4. if the average is below 80, picks a safer subset of the Okabe-Ito palette and repaints the chart;
5. shows a before/after panel with the three simulated views.

Score of one type = 100 x min(worst CIEDE2000 colour difference / 15, 1). 80 and above is good, 50 to 79 marginal, below 50 poor.

## Quick start
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
pip install -e .
streamlit run app.py                                 # dashboard (demo mode until you upload a chart)
python -m cvdcheck.cli path/to/chart.png             # command line
python -m pytest                                     # tests
```
To rebuild the evaluation corpus: `python evaluation/generate_corpus.py` (see `data/README.md`).

## Project layout
| Path | Content | Owner |
|---|---|---|
| `src/cvdcheck/chart_detector.py`, `gate/` | is it a chart? | Khaoula / Hanna |
| `src/cvdcheck/extract.py`, `recolour.py` | find and repaint the category colours | Hanna |
| `src/cvdcheck/cvd.py`, `score.py`, `palette.py`, `pipeline.py` | simulation, scoring, new palette, wiring | Fairouz |
| `src/cvdcheck/viz.py`, `cli.py`, `app.py` | panel, command line, dashboard | Sarah |
| `evaluation/` | corpus generator, gate evaluation, `run_all.py` | Sarah / Khaoula |
| `data/` | Gapminder, evaluation corpus (400 images + `ground_truth.json`), non-chart images | Sarah / Khaoula |
| `tests/` | pytest suite | everyone |
| `results/`, `report/`, `slides/` | outputs, report, presentation | |

## Known limits
- Only categorical charts with 2 to 7 flat colours. Heatmaps, continuous colour scales, photos and single-colour charts are reported as unsupported or not a chart.
- JPG is the weak point: on our corpus the verdict is correct for 120 of 120 PNG charts (white and transparent background) but only about half of the JPG charts, because compression blurs thin lines and small markers.
- Simulation is for full dichromacy (severity 1.0), the worst case.