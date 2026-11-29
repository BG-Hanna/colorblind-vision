"""Tests for category selection and the blend filter (cvdcheck.gate.clusters)."""

import numpy as np

from cvdcheck.gate.clusters import Cluster, drop_blend_clusters, select_categories
from cvdcheck.gate.colour import rgb_to_lab


def make(rgb, share):
    rgb = np.array(rgb, dtype=float)
    return Cluster(share=share, rgb=rgb, lab=rgb_to_lab(rgb[None] / 255.0)[0])


WHITE = make((255, 255, 255), 0.93)
RED = make((220, 30, 30), 0.004)
BLUE = make((0, 114, 178), 0.003)
GREY = make((120, 120, 120), 0.01)


def test_neutral_clusters_are_not_categories():
    kept = select_categories([WHITE, GREY, RED, BLUE], chroma_min=12, min_share=0.0003, min_fraction=0.02)
    assert [c.share for c in kept] == [0.004, 0.003]


def test_share_is_relative_to_the_coloured_area():
    # RED and BLUE cover under 0.5 % of the image but all of the coloured area: both count.
    # With a floor of 0.2 % of the whole image they would still pass here, with 1 % they would not.
    kept = select_categories([WHITE, RED, BLUE], 12, 0.0003, 0.02)
    assert len(kept) == 2
    assert select_categories([WHITE, RED, BLUE], 12, 0.01, 0.0) == []


def test_specks_are_dropped_by_the_relative_floor():
    speck = make((0, 158, 115), 0.00005)
    big = [make((220, 30, 30), 0.05), make((0, 114, 178), 0.05)]
    kept = select_categories([WHITE, *big, speck], 12, 0.00001, 0.02)
    assert len(kept) == 2


def test_blend_between_two_larger_clusters_is_dropped():
    big_red, big_white = make((220, 30, 30), 0.05), make((255, 255, 255), 0.9)
    blend = make((237, 142, 142), 0.03)  # halfway between them
    kept = drop_blend_clusters([big_white, big_red, blend], tolerance_rgb=12, max_share_ratio=0.8)
    assert blend not in kept and big_red in kept


def test_ratio_decides_which_parents_count():
    big_red, big_white = make((220, 30, 30), 0.05), make((255, 255, 255), 0.9)
    blend = make((237, 142, 142), 0.03)  # 60 % of the red parent: dropped at ratio 0.8, kept at 0.5
    assert blend in drop_blend_clusters([big_white, big_red, blend], 12, 0.5)
    assert blend not in drop_blend_clusters([big_white, big_red, blend], 12, 0.8)


def test_chroma_min_is_optional_and_off_by_default():
    # same call without chroma_min: unchanged behaviour (the detector relies on it)
    clusters = [WHITE, GREY, RED]
    assert drop_blend_clusters(clusters, 12, 0.5) == drop_blend_clusters(clusters, 12, 0.5, None)
