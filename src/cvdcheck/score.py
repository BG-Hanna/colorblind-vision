from dataclasses import dataclass, field
import numpy as np
from cvdcheck.cvd import CVD_TYPES, as_rgb, pairwise_de

GOOD, MARGINAL = 80, 50            # same cut-offs as viz._label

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
