"""Tests for score.py (Fairouz): the score must rank palettes sensibly and react to T."""
import pytest

from cvdcheck.score import GOOD, is_readable, score_palette

# the 5-colour palettes of the evaluation corpus (data/corpus/ground_truth.json)
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2"]
VIRIDIS = ["#471365", "#38598C", "#21908D", "#50C46A", "#DFE318"]
RED_GREEN = ["#D62728", "#2CA02C", "#E8743B", "#8BC34A", "#8E1B1B"]
PASTEL = ["#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6"]
GOOD_PALETTES = {"okabe_ito": OKABE_ITO, "viridis": VIRIDIS}
BAD_PALETTES = {"red_green": RED_GREEN, "pastel": PASTEL}


@pytest.mark.parametrize("palette", [OKABE_ITO, VIRIDIS, RED_GREEN, PASTEL])
def test_score_never_increases_when_t_grows(palette):
    scores = [score_palette(palette, T).score for T in (5, 10, 15, 20, 30)]
    assert all(a >= b for a, b in zip(scores, scores[1:]))


@pytest.mark.parametrize("good", GOOD_PALETTES)
@pytest.mark.parametrize("bad", BAD_PALETTES)
def test_good_palettes_beat_bad_ones(good, bad):
    assert score_palette(GOOD_PALETTES[good]).score > score_palette(BAD_PALETTES[bad]).score + 20


def test_identical_colours_score_zero():
    assert score_palette([[200, 30, 30], [200, 30, 30]]).score == 0


def test_black_and_white_score_full():
    assert score_palette([[0, 0, 0], [255, 255, 255]]).score == 100


def test_score_stays_between_0_and_100():
    for palette in (OKABE_ITO, RED_GREEN, PASTEL):
        result = score_palette(palette)
        assert 0 <= result.score <= 100
        assert all(0 <= d["score"] <= 100 for d in result.per_cvd.values())


def test_red_green_is_a_problem_for_protan_and_deutan_not_tritan():
    per = score_palette(RED_GREEN).per_cvd
    assert per["protan"]["score"] < 50 and per["deutan"]["score"] < 50
    assert per["tritan"]["score"] > per["deutan"]["score"]


def test_worst_pair_is_reported():
    result = score_palette(RED_GREEN)
    for d in result.per_cvd.values():
        i, j = d["worst_pair"]
        assert 0 <= i < j < len(RED_GREEN)


def test_invalid_input_is_refused():
    with pytest.raises(ValueError):
        score_palette(OKABE_ITO, T=0)
    with pytest.raises(ValueError):
        score_palette(OKABE_ITO, T=-5)
    with pytest.raises(ValueError):
        score_palette([[10, 20, 30]])          # one colour cannot be scored


def test_is_readable_needs_a_good_average_and_no_poor_type():
    assert is_readable(score_palette(OKABE_ITO))
    assert not is_readable(score_palette(RED_GREEN))
    assert not is_readable(score_palette(PASTEL))


def test_is_readable_catches_a_poor_type_hidden_by_the_average():
    from types import SimpleNamespace
    hidden = SimpleNamespace(score=GOOD + 2, per_cvd={"protan": {"score": 100.0},
                                                      "deutan": {"score": 100.0},
                                                      "tritan": {"score": 46.0}})
    assert hidden.score >= GOOD and not is_readable(hidden)