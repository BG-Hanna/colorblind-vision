"""Tests for palette.py (Fairouz): the proposed palette must be safe, valid and deterministic."""
import numpy as np
import pytest

from cvdcheck.palette import OKABE_ITO, propose_palette
from cvdcheck.score import score_palette

RED_GREEN = [(214, 39, 40), (44, 160, 44), (232, 116, 59), (139, 195, 74), (142, 27, 27)]
OKABE_RGB = {tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in OKABE_ITO.values()}


def test_proposal_has_one_new_colour_per_old_colour():
    proposal = propose_palette(RED_GREEN)
    assert proposal.new_palette.shape == (5, 3) and proposal.new_palette.dtype == np.uint8
    assert len(proposal.names) == len(proposal.hex) == 5


def test_new_colours_come_from_okabe_ito_without_repeats_or_black():
    proposal = propose_palette(RED_GREEN)
    colours = [tuple(int(v) for v in c) for c in proposal.new_palette]
    assert set(colours) <= OKABE_RGB and len(set(colours)) == 5
    assert (0, 0, 0) not in colours


def test_hex_codes_match_the_palette():
    proposal = propose_palette(RED_GREEN)
    assert [h.upper() for h in proposal.hex] == ["#%02X%02X%02X" % tuple(c) for c in proposal.new_palette]


def test_proposal_is_much_safer_than_red_green():
    proposal = propose_palette(RED_GREEN)
    assert proposal.score.score > score_palette(RED_GREEN).score + 30


def test_reported_score_is_the_score_of_the_new_palette():
    proposal = propose_palette(RED_GREEN)
    assert proposal.score.score == pytest.approx(score_palette(proposal.new_palette).score)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7])
def test_every_supported_size_works(k):
    palette = [(30 * i + 20, 200 - 20 * i, 40 + 25 * i) for i in range(k)]
    assert len(propose_palette(palette).new_palette) == k


def test_seven_colours_use_the_whole_palette():
    palette = [(30 * i + 20, 200 - 20 * i, 40 + 25 * i) for i in range(7)]
    assert set(propose_palette(palette).names) == set(OKABE_ITO)


def test_result_is_deterministic():
    a, b = propose_palette(RED_GREEN), propose_palette(RED_GREEN)
    np.testing.assert_array_equal(a.new_palette, b.new_palette)


def test_unsupported_sizes_are_refused():
    with pytest.raises(ValueError):
        propose_palette([(10, 20, 30)])
    with pytest.raises(ValueError):
        propose_palette([(i * 20, 10, 10) for i in range(8)])


def test_black_is_only_used_when_asked_for():
    palette = [(i * 30, 10, 200 - i * 20) for i in range(8)]
    assert (0, 0, 0) in {tuple(c) for c in propose_palette(palette, include_black=True).new_palette}