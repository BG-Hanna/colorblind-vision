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

Still missing (not code): slides/ and report/ are empty.
