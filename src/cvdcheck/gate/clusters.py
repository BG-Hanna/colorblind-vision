"""Colour clusters: candidate categories extracted from an image.

Steps:
  1. Keep histogram bins with a share above `min_share`.
  2. Represent each bin by the mean colour of its pixels.
  3. Merge bins whose mean colours are within `link_delta_e`.
  4. Remove clusters that are blends between two larger clusters.

Nearby colours are grouped, while gradual colour transitions remain
separate enough to help distinguish continuous colourmaps from categories.
"""

from dataclasses import dataclass

import numpy as np

from .colour import chroma, pairwise_delta_e, rgb_to_lab


@dataclass(frozen=True)
class Cluster:
    share: float  # Fraction of image pixels represented by the cluster
    rgb: np.ndarray  # Area-weighted mean RGB colour, shape (3,)
    lab: np.ndarray  # Area-weighted mean CIELAB colour, shape (3,)

    @property
    def chroma(self) -> float:
        return float(chroma(self.lab))


def build_clusters(rgb: np.ndarray, index: np.ndarray, counts: np.ndarray,
                   min_share: float, link_delta_e: float) -> list:
    """Build colour clusters from significant histogram bins, largest first."""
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
    """Calculate the median distance to the nearest other cluster.
    Small distances suggest a gradual colour transition, while large
    distances suggest well-separated colour groups.
    """
    if len(clusters) < 2:
        return float("inf")
    distances = pairwise_delta_e(np.array([c.lab for c in clusters]))
    np.fill_diagonal(distances, np.inf)
    return float(np.median(distances.min(axis=1)))


def drop_blend_clusters(clusters: list, tolerance_rgb: float, max_share_ratio: float,
                        chroma_min=None) -> list:
    """Remove clusters that lie near the segment between two larger clusters.

    If `chroma_min` is provided, only sufficiently coloured clusters can
    act as parents, except for the largest cluster (the background).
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
    """Keep clusters that meet the category selection criteria.

    A cluster must have sufficient chroma and cover enough of both the
    whole image and the total coloured area.
    """
    coloured = [c for c in clusters if c.chroma >= chroma_min]
    total = sum(c.share for c in coloured)
    return [c for c in coloured if c.share >= min_share and c.share >= min_fraction * total]


def _significant_bin_means(rgb, index, counts, min_share):
    """Calculate the share and mean RGB colour of significant histogram bins."""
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
    """Check whether a colour lies near the segment between two parent colours."""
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