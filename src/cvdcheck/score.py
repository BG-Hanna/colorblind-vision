"""score.py: a 0-100 score per colour-blindness type, plus the average.   Owner: Fairouz

A palette is only as readable as its worst pair of colours. For each type:
    1. simulate the palette as that type sees it     (cvd.simulate)
    2. measure every pair with CIEDE2000             (cvd.pairwise_de)
    3. take the smallest difference, min_de          (the worst pair)
    4. score = 100 * min(min_de / T, 1)

T is the difference that counts as "clearly different" (default 15).
Bigger T = stricter = lower scores. Final score = mean of the three types.

Labels: "good" >= 80, "marginal" >= 50, else "poor".
Readable (no recolouring needed): average good AND no single type below marginal (is_readable).
These cut-offs must match _label in viz.py.

Returns ScoreResult: .score, .label, .T, and
    .per_cvd[type] = {"score", "min_de", "mean_de", "worst_pair": (i, j)}
"""
from dataclasses import dataclass, field
import numpy as np
from cvdcheck.cvd import CVD_TYPES, as_rgb, pairwise_de

GOOD, MARGINAL = 80, 50            # same cut-offs as viz._label

def is_readable(result):
    """True if a ScoreResult needs no recolouring: average at least GOOD and no type below MARGINAL.
    pipeline.py and app.py both use this, so the rule lives in one place."""
    return result.score >= GOOD and min(d["score"] for d in result.per_cvd.values()) >= MARGINAL

def label(score):
    return "good" if score >= GOOD else "marginal" if score >= MARGINAL else "poor"

@dataclass
class ScoreResult:
    score: float
    label: str
    per_cvd: dict = field(default_factory=dict)
    T: float = 15.0

def score_palette(palette, T=15.0):
    """Score a palette (Kx3 uint8 array or list of '#RRGGBB'), K >= 2."""
    if T <= 0:
        raise ValueError("T must be > 0")
    rgb = as_rgb(palette)
    k = len(rgb)
    if k < 2:
        raise ValueError("A palette needs at least 2 colours to be scored.")
    iu = np.triu_indices(k, 1)

    per_cvd = {}
    for cvd in CVD_TYPES:
        de = pairwise_de(rgb, cvd)
        pairs = de[iu]
        w = int(pairs.argmin())
        min_de = float(pairs[w])
        per_cvd[cvd] = {"score": 100.0 * min(min_de / T, 1.0),
                        "min_de": min_de,
                        "mean_de": float(pairs.mean()),
                        "worst_pair": (int(iu[0][w]), int(iu[1][w]))}
    avg = float(np.mean([d["score"] for d in per_cvd.values()]))
    return ScoreResult(score=avg, label=label(avg), per_cvd=per_cvd, T=float(T))