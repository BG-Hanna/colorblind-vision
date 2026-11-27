"""palette.py  Owner: Fairouz

Given the K colours of a chart (K = 2..7), choose K safer colours from Okabe-Ito
and decide which new colour replaces which old one.

    1. Subset: try every group of K colours, keep the best score
       (ties: biggest worst-pair difference, then biggest average difference).
    2. Match: try every ordering, keep the one that changes the old colours
       least (so red stays warm, blue stays blue). This never changes the score.

Black is excluded by default, because it clashes with text and axes.

Returns Proposal: .new_palette (Kx3, new_palette[i] replaces palette[i]),
.names, .hex, .score.
"""
from dataclasses import dataclass
from itertools import combinations, permutations
import numpy as np
from cvdcheck.cvd import as_rgb, ciede2000, rgb_to_lab
from cvdcheck.score import ScoreResult, score_palette

# Okabe & Ito (2008)
OKABE_ITO = {
    "orange":          "#E69F00",
    "sky blue":        "#56B4E9",
    "bluish green":    "#009E73",
    "yellow":          "#F0E442",
    "blue":            "#0072B2",
    "vermillion":      "#D55E00",
    "reddish purple":  "#CC79A7",
}
OKABE_ITO_BLACK = {"black": "#000000"}

@dataclass
class Proposal:
    new_palette: np.ndarray
    names: list
    hex: list
    score: ScoreResult

def propose_palette(palette, T=15.0, include_black=False):
    old = as_rgb(palette)
    k = len(old)
    pool = dict(OKABE_ITO, **(OKABE_ITO_BLACK if include_black else {}))
    names = list(pool)
    cand = as_rgb(list(pool.values()))
    if not 2 <= k <= len(cand):
        raise ValueError(f"Cannot propose a palette for {k} colours: need 2 to {len(cand)}.")

    # best subset
    def key(idx):
        s = score_palette(cand[list(idx)], T)
        return (round(s.score, 6),
                min(d["min_de"] for d in s.per_cvd.values()),
                float(np.mean([d["mean_de"] for d in s.per_cvd.values()])))
    best = max(combinations(range(len(cand)), k), key=key)
    chosen = cand[list(best)]

    # best assignment: smallest total change from the old colours
    cost = ciede2000(rgb_to_lab(old)[:, None, :], rgb_to_lab(chosen)[None, :, :])  
    perms = np.array(list(permutations(range(k))))
    total = cost[np.arange(k), perms].sum(axis=1)
    order = perms[int(total.argmin())]                  

    new = chosen[order]
    return Proposal(new_palette=new,
                    names=[names[best[j]] for j in order],
                    hex=["#%02X%02X%02X" % tuple(int(v) for v in c) for c in new],
                    score=score_palette(new, T))
