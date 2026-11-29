# CVD Checker

**Data Visualization project, Theme 3:** *a reviewer says your figures are unreadable for colour-blind readers. Build a tool that checks any figure automatically, scores its accessibility, and recolours it while keeping the categories distinguishable.*

Team: Merah Khaoula, Bouhouita Guermech Hanna, Cheikh Bassa Fairouz, Djerrab Sarah.

## What it does
Give it a chart image (PNG or JPG). It:
1. checks that the image is a chart the tool can handle (categorical, 2 to 7 colours);
2. finds the category colours (near-identical colours, for example JPEG noise, are merged into one);
3. simulates protanopia, deuteranopia and tritanopia (Machado et al. 2009) and scores the palette from 0 to 100 for each type, plus the average;
4. decides whether recolouring is needed: a chart is "already readable" only if the average is 80 or more **and** no type is below 50;
5. otherwise picks a safer subset of the Okabe-Ito palette and repaints the chart, but only if the new palette raises the average by at least 10 points (`MIN_GAIN`);
6. scores the **recoloured image itself** (the median colour of each category's pixels), not just the proposed palette, and shows a before/after panel with the three simulated views.

Score of one type = 100 x min(worst CIEDE2000 colour difference / 15, 1). 80 and above is good, 50 to 79 marginal, below 50 poor.

## Quick start
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
pip install -e .
streamlit run app.py                                 # dashboard (demo mode until you upload a chart)
python -m cvdcheck.cli path/to/chart.png             # command line
python -m pytest                                     # tests (141)
python check_pipeline.py                             # end-to-end sanity check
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

## Results (corpus of 414 images, `python evaluation/run_all.py`)
| Measure | Result |
|---|---|
| Chart gate (3 classes) | 411/414 = 99.3 % (all 360 supported charts, all 40 unsupported ones) |
| Final verdict | 93.2 % overall: PNG 98.7 %, JPG 86.1 % |
| Right number of colours extracted | PNG 97.5-100 %, JPG q95 56 %, q75 46 %, q50 26 % |
| Score ranks bad palettes below good ones | 98.8 % of 80 pairs |
| Recoloured charts that become "good" (>= 80) | 54 % (mean score 41 -> 86); the safety net never lets a chart get worse |
| Examples (`check_pipeline.py`) | red/green scatter 54.5 -> 92.9 (5 categories, Oceania repainted); pastel bar 30.3 -> 93.5 (white background kept); Okabe-Ito bar 85.7, left alone |

## Known limits
- Only categorical charts with 2 to 7 flat colours. Heatmaps, continuous colour scales, photos and single-colour charts are reported as unsupported or not a chart. A greyscale figure (no coloured pixel at all) is reported as "no coloured categories".
- Gate errors left: a flat cartoon and a flat logo are accepted as charts (flat colours look like a chart to any pixel statistic) and a gradient is called "continuous" instead of "not a chart".
- JPG is the weak point of the colour *extraction*: compression blurs thin lines and small markers and adds ghost colours, so the colour count is right on only 26-56 % of JPG charts (PNG: 97-100 %). When the count is wrong the chart is refused or recoloured with an imperfect palette. Prefer PNG exports. Example still open: `sns_pie_rainbow_jet_dpi100_q50.jpg` finds 6 colours instead of 5.
- Merging near-identical colours uses `merge_delta_e = 5.0` (CIEDE2000). It was chosen from one measurement (two JPEG cyans 3.8 apart) and not tuned: two genuinely different colours closer than 5 would be merged.
- Small categories sit close to the minimum size: Oceania covers 0.048 % of the transparent scatter and the limit is `min_share = 0.03 %`. A smaller marker would still be lost.
- Halos: edge pixels that are mostly background stay unlabelled, so a thin ring of the old colour can remain around dots and pie slices. The "after" score reads only labelled pixels, so it cannot see this.
- Ceiling of the method: with 7 categories the best Okabe-Ito subset (all 7 colours) averages 77.6, so a 7-colour chart can never become "good". Best possible averages: 2-4 colours 100, 5 colours 93.5, 6 colours 87.4, 7 colours 77.6.
- Verdict rule: a chart with average >= 80 and one type between 50 and 79 (for example the rainbow pie, deutan 71) is treated as readable and left alone.
- Tritanopia: Okabe-Ito was designed for protanopia and deuteranopia. With 5 colours the best palette scores 100/100/80 (protan/deutan/tritan); we keep it because tritanopia is very rare (below 0.01 %). Choosing the palette by its worst type instead gives 82/100/93.
- `recolour.py` contains its own `choose_palette`, which the pipeline does not use (it calls `palette.propose_palette`). The two rank colours differently and could drift apart.
- Simulation is for full dichromacy (severity 1.0), the worst case.
- The thresholds were tuned on this same corpus, so the figures above are slightly optimistic for unseen charts.

## Informal check on external charts
Besides the 414-image corpus, we tried the tool by hand on charts found online
(good-quality PNG/JPG exports). They were detected correctly, and charts whose
colours stay distinguishable under all three simulations were left alone
("already readable"), as intended. The few images that fooled the gate were mostly
flat-coloured objects and gradient images, the same limit as the flat logo and the
gradient in the corpus. This check was not systematic (number of images not
counted), so it is not part of the measured results above.