"""Result types of the chart gate.

Two levels of information, on purpose:
  - `Verdict` is the coarse answer the rest of the app branches on
    (NON_CHART / CHART_UNSUPPORTED / CHART_SUPPORTED).
  - `Reason` is the precise cause, used for the message and for evaluation.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Verdict(str, Enum):
    """Coarse outcome. Compares equal to its string value, e.g. Verdict.NON_CHART == "NON_CHART"."""

    NON_CHART = "NON_CHART"
    UNSUPPORTED = "CHART_UNSUPPORTED"
    SUPPORTED = "CHART_SUPPORTED"

    def __str__(self) -> str:  # f-strings must show "CHART_SUPPORTED", not "Verdict.SUPPORTED"
        return self.value


class Reason(str, Enum):
    """Precise cause behind a verdict."""

    NOT_A_CHART = "not_a_chart"
    CONTINUOUS = "continuous"
    TOO_MANY_CATEGORIES = "too_many_categories"
    TOO_FEW_COLOURS = "too_few_colours"
    NO_COLOUR = "no_colour"
    OK = "ok"


MESSAGES = {
    Reason.NOT_A_CHART: "Looks like a photo or non-chart image.",
    Reason.CONTINUOUS: "Continuous colourmap detected; categorical recolouring not applicable.",
    Reason.TOO_MANY_CATEGORIES: "More than 7 categories.",
    Reason.TOO_FEW_COLOURS: "Only one colour found: nothing to compare.",
    Reason.NO_COLOUR: "No coloured categories found (greyscale, text or non-chart image).",
    Reason.OK: "Chart supported.",
}

VERDICT_OF = {
    Reason.NOT_A_CHART: Verdict.NON_CHART,
    Reason.CONTINUOUS: Verdict.UNSUPPORTED,
    Reason.TOO_MANY_CATEGORIES: Verdict.UNSUPPORTED,
    Reason.TOO_FEW_COLOURS: Verdict.UNSUPPORTED,
    Reason.NO_COLOUR: Verdict.NON_CHART,
    Reason.OK: Verdict.SUPPORTED,
}


@dataclass(frozen=True)
class Category:
    """A colour the gate counted as one category of the chart."""

    share: float  # fraction of analysed pixels
    rgb: tuple  # mean colour, 0-255 floats
    lab: tuple  # mean colour in CIELAB

    @property
    def hex(self) -> str:
        r, g, b = (int(round(v)) for v in self.rgb)
        return f"#{r:02x}{g:02x}{b:02x}"


@dataclass(frozen=True)
class LightnessReport:
    """Order of lightness along a continuous colourmap. Information only."""

    n_points: int
    spearman_rho: float
    is_monotonic: bool


@dataclass(frozen=True)
class GateResult:
    verdict: Verdict  # coarse, for app branching
    reason: str  # user-facing message (what app.py displays)
    detail: Reason  # precise cause
    chart_score: float
    features: dict = field(default_factory=dict)
    categories: list = field(default_factory=list)
    n_significant_clusters: int = 0
    lightness: Optional[LightnessReport] = None

    @property
    def supported(self) -> bool:
        return self.verdict is Verdict.SUPPORTED