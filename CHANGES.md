# Changes, 29 Nov (audit of the whole project)

Gate 98.8 % -> 99.3 %, final verdict 92.0 % -> 93.2 %, PNG colour count 94.9 % -> 97.5 %. Tests: 79 -> 85.

| File | Change |
|---|---|
| src/cvdcheck/chart_detector.py | the 2 JPG scatter charts refused as "continuous": merge near-identical colours and drop background mixes before deciding (a real colour scale is still refused) |
| src/cvdcheck/gate/config.py | `merge_delta_e` |
| src/cvdcheck/extract.py | `_drop_ghost_clusters`: removes tiny mixes of two larger colours (fixes the dpi 200 charts); keeps Oceania |
| src/cvdcheck/pipeline.py | safety net: a recolouring that scores no better than the original is dropped (`report.note`) |
| src/cvdcheck/cli.py | prints `report.note`; obsolete "stub" message fixed |
| app.py | cache key = hash of the file; correct message when no better palette exists; obsolete docstring fixed |
| tests/ | 6 new tests (ghosts, Oceania, JPEG split colour, colour scale, safety net) |
| README.md, results/ | real measured numbers, limits |

# Changes, 29 Nov (second batch: scoring and extraction fixes)

Tests: 85 -> 141 (new `test_cvd.py` 25, `test_score.py` 16, `test_palette.py` 15).

| # | Problem found | Cause | Change | File |
|---|---|---|---|---|
| 1 | White background repainted (pastel bars turned blue, rainbow pie pink) | White was within 25 of three pastel colours, so it got a category label and `recolour` shifted it | The background colour is taken from the image border; a pixel at least as close to it as to any category is left unlabelled | extract.py (`_background_lab`, `_assign_pixels`) |
| 2 | "After" score optimistic (100 shown while a category was unpainted) | `score_after` was the score of the proposed colours, not of the real image | `_score_output` scores the median colour, in the recoloured image, of each category's pixels (labels from the extraction); `report.palette_after` tells whether it was measured or estimated | pipeline.py |
| 3 | "Already readable" hid weak types (average 88, deutan 70) | The verdict used only the average | Readable only if average >= 80 and no type < 50; recolour only if the proposal gains at least `MIN_GAIN = 10` points | pipeline.py |
| 4 | Oceania (smallest category) lost in the transparent scatter | Its share, 0.00048 on the composited image, was under `min_share = 0.0005` | `min_share` = 0.0003 | extract.py (`ExtractConfig`) |
| 5 | Dark category deleted as a "blend" of black text and a colour | Black counted as a blend parent although it is not the background | `drop_blend_clusters` takes an optional `chroma_min`: a neutral cluster is a parent only if it is the largest (the background). Default `None` = old behaviour, so the gate is unchanged; only `extract.py` passes it | gate/clusters.py, extract.py |
| 6 | JPEG noise created a fake extra category (pie q50: 6 colours, score 13.5, recoloured with an invented colour) | Two pale cyans 3.79 apart; the gate links colours only under 3.0 | `_merge_close` with `merge_delta_e = 5.0`, applied before labels are built | extract.py |
| 7 | Possible crash drawing a rejected image | `note` could be `None` | `note or ""` | viz.py |
| 8 | Pylance warning on the `recolour` call | Adapter types were inferred from the default argument | Return annotation `Callable[..., Any]` on the three adapters | pipeline.py |

Checks after these changes: `pytest -q` 141 passed; `check_pipeline.py` all good (scatter 5 categories, 54.5 -> 92.9; pastel 30.3 -> 93.5; Okabe-Ito left alone).

To confirm before the pull request: rerun `python evaluation/evaluate_gate.py` and `python evaluation/run_all.py` after the `gate/clusters.py` change. The gate should not drop (an earlier test of the change on the gate itself cost one image; the final version leaves the gate on the old behaviour).

Still open (details in README "Known limits"):
- Hanna: halos around repainted dots and slices; `sns_pie_rainbow_jet_dpi100_q50.jpg` still finds 6 colours; `merge_delta_e` untuned; thin margin for small categories; `choose_palette` in `recolour.py` duplicates `propose_palette`.
- Khaoula: flat logo and cartoon accepted as charts; a gradient called "continuous". A manual test on external charts showed the same pattern: the few failures were flat coloured objects and gradient images.
- Method: 7-colour charts cannot reach "good" with Okabe-Ito (best average 77.6).
- Not code: slides/ and report/ are empty.
