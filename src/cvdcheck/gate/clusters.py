"""Colour clusters: the candidate categories of a figure.

Steps:
  1. keep histogram bins covering at least `min_share` of the pixels (a low floor; the real
     decision "is this a category?" is made later by select_categories);
  2. describe each bin by the mean colour of its pixels (not the bin centre), so
     a flat colour split over two bins gives two almost identical means;
  3. join bins whose means are within `link_delta_e` (single linkage);
  4. drop blend clusters: anti-aliasing mixtures lying between two larger clusters.

Smooth gradients are not joined in step 3 (neighbours are about 5 to 10 dE
apart), which is what lets the chart detector recognise a continuous colourmap.
"""

from dataclasses import dataclass

import numpy as np

from .colour import chroma, pairwise_delta_e, rgb_to_lab


@dataclass(frozen=True)
class Cluster:
    share: float
    rgb: np.ndarray  # area-weighted mean, 0-255 floats, shape (3,)
    lab: np.ndarray  # area-weighted mean, CIELAB, shape (3,)

    @property
    def chroma(self) -> float:
        return float(chroma(self.lab))


def build_clusters(rgb: np.ndarray, index: np.ndarray, counts: np.ndarray,
                   min_share: float, link_delta_e: float) -> list:
    """Clusters of the image, largest first."""
    shares, mean_rgb = _significant_bin_means(rgb, index, counts, min_share)
    if shares.size == 0:
        return []
    lab = rgb_to_lab(mean_rgb / 255.0)
    labels = _connected_labels(pairwise_delta_e(lab) <= link_delta_e)

    clusters = []
    for label in np.unique(labels):
        members = labels == label
        weights = shares[members]
        total = weights.sum()
        clusters.append(Cluster(
            share=float(total),
            rgb=(weights[:, None] * mean_rgb[members]).sum(axis=0) / total,
            lab=(weights[:, None] * lab[members]).sum(axis=0) / total,
        ))
    return sorted(clusters, key=lambda c: c.share, reverse=True)


def median_nearest_delta_e(clusters: list) -> float:
    """Median distance from each cluster to its nearest other cluster.

    Small: colours form a chain (gradient). Large: separated categories.
    """
    if len(clusters) < 2:
        return float("inf")
    distances = pairwise_delta_e(np.array([c.lab for c in clusters]))
    np.fill_diagonal(distances, np.inf)
    return float(np.median(distances.min(axis=1)))


def drop_blend_clusters(clusters: list, tolerance_rgb: float, max_share_ratio: float,
                        chroma_min=None) -> list:
    """Remove clusters that lie on the RGB segment between two much larger clusters.

    A cluster is a blend (anti-aliasing or JPEG mixture) if it is within `tolerance_rgb`
    of the segment joining two clusters at least 1 / max_share_ratio times larger.

    chroma_min (optional, used by extract.py only): a neutral cluster (text, axes,
    outlines) can then be a parent only if it is the largest cluster (the background).
    The chart detector does NOT pass it: it did not help the gate and cost one image
    (337 -> 336). The extractor needs it: without it a tiny marker lying on the segment
    between an axis grey and white is dropped (Oceania, share 0.00048, 5 -> 4 colours).
    """
    rgb = np.array([c.rgb for c in clusters], dtype=float)
    shares = np.array([c.share for c in clusters])
    can_parent = np.array([chroma_min is None or j == 0 or c.chroma >= chroma_min
                           for j, c in enumerate(clusters)])
    kept = []
    for i, cluster in enumerate(clusters):
        parents = np.flatnonzero(
            (np.arange(len(clusters)) != i) & (shares >= shares[i] / max_share_ratio) & can_parent
        )
        if not _near_segment_between_two(rgb[i], rgb[parents], tolerance_rgb):
            kept.append(cluster)
    return kept


def select_categories(clusters: list, chroma_min: float, min_share: float,
                      min_fraction: float) -> list:
    """Keep the coloured clusters that are real categories, largest first.

    A cluster is kept if
      - its chroma is at least `chroma_min` (grey, black and white are not categories);
      - it covers at least `min_share` of the image (absolute floor against specks);
      - it covers at least `min_fraction` of the *coloured* area (relative floor).

    The relative floor is what makes thin lines and small markers countable: on a
    JPEG line chart the lines cover under 0.5 % of the image, but each one is a large
    part of all the coloured pixels. A floor on the share of the whole image rejected
    them (70 valid JPEG line/scatter charts were wrongly called "too few colours").
    """
    coloured = [c for c in clusters if c.chroma >= chroma_min]
    total = sum(c.share for c in coloured)
    return [c for c in coloured if c.share >= min_share and c.share >= min_fraction * total]


def _significant_bin_means(rgb, index, counts, min_share):
    total = counts.sum()
    flat_index = index.ravel()
    sums = np.stack(
        [np.bincount(flat_index, weights=rgb[..., c].ravel(), minlength=counts.size)
         for c in range(3)],
        axis=-1,
    )
    keep = np.flatnonzero(counts / total >= min_share)
    return counts[keep] / total, sums[keep] / counts[keep, None]


def _connected_labels(adjacent: np.ndarray) -> np.ndarray:
    """Connected components of a boolean adjacency matrix (union-find)."""
    parent = list(range(adjacent.shape[0]))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows, cols = np.nonzero(np.triu(adjacent, k=1))
    for a, b in zip(rows.tolist(), cols.tolist()):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a
    roots = np.array([find(i) for i in range(len(parent))])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def _near_segment_between_two(point, parents, tolerance) -> bool:
    for i, a in enumerate(parents):
        for b in parents[i + 1:]:
            direction = b - a
            length_sq = float(direction @ direction)
            if length_sq == 0:
                continue
            t = np.clip((point - a) @ direction / length_sq, 0.0, 1.0)
            if np.max(np.abs(a + t * direction - point)) <= tolerance:
                return True
    return False