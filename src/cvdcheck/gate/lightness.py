"""Lightness monotonicity along a colour chain (owner: khaoula, with Fairouz).

A sequential colourmap (viridis) gets monotonically lighter or darker. A rainbow
does not, and is a known accessibility problem.

Method: order the colours along their first principal component in CIELAB, then
take the Spearman correlation between that position and L*. |rho| >= 0.9 means
monotonic. Information only: it never changes the gate verdict.
"""

import numpy as np
from scipy import stats

from .types import LightnessReport


def lightness_monotonicity(lab_points: np.ndarray, min_abs_rho: float = 0.9) -> LightnessReport:
    lab = np.asarray(lab_points, dtype=float)
    n = len(lab)
    if n < 3:
        return LightnessReport(n_points=n, spearman_rho=float("nan"), is_monotonic=False)
    if np.ptp(lab[:, 0]) == 0:
        return LightnessReport(n_points=n, spearman_rho=0.0, is_monotonic=False)

    centred = lab - lab.mean(axis=0)
    _, _, principal_axes = np.linalg.svd(centred, full_matrices=False)
    ordered_lightness = lab[np.argsort(centred @ principal_axes[0]), 0]
    rho = float(stats.spearmanr(np.arange(n), ordered_lightness).statistic)
    return LightnessReport(n_points=n, spearman_rho=rho, is_monotonic=abs(rho) >= min_abs_rho)