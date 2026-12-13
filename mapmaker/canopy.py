"""Canopy separation: split vegetation into trunks vs canopy so crown points can be removed.

Method: voxel-connected-component clustering on the non-ground cloud (one cluster
per tree/column), then per-cluster height histogram valley detection splits trunk
(below valley) from canopy (above valley). Falls back to a default split height
when a cluster has no clear valley.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _voxel_labels(points: np.ndarray, voxel: float) -> np.ndarray:
    """26-connected voxel component labels; each point gets its component id."""
    keys = np.floor(points / voxel).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    n = len(uniq)
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    index = {tuple(k): i for i, k in enumerate(uniq)}
    for i, k in enumerate(uniq):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    j = index.get((k[0] + dx, k[1] + dy, k[2] + dz))
                    if j is not None:
                        union(i, j)
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels[inv]


def _cluster_split(heights: np.ndarray, bin_m: float, default_split: float,
                   search_lo: float, search_hi: float) -> float:
    hi = float(np.max(heights))
    if hi <= search_lo:
        return default_split
    edges = np.arange(0.0, hi + bin_m, bin_m)
    counts, _ = np.histogram(heights, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    lo_i = np.searchsorted(centers, search_lo)
    hi_i = np.searchsorted(centers, min(search_hi, hi))
    if hi_i <= lo_i + 1:
        return min(default_split, hi)
    window = counts[lo_i:hi_i]
    j = int(np.argmin(window)) + lo_i
    # require the valley to be clearly thinner than both sides, else default
    left = counts[max(j - 2, 0): j].max(initial=0)
    right = counts[j + 1: min(j + 3, len(counts))].max(initial=0)
    valley = counts[j]
    if valley <= max(1, int(0.5 * min(left, right) if min(left, right) > 0 else 1)):
        return float(centers[j])
    return min(default_split, hi)


def _cluster_width_split(
    xy: np.ndarray,
    heights: np.ndarray,
    bin_m: float = 0.5,
    min_radius: float = 0.8,
    growth: float = 2.5,
    search_lo: float = 0.8,
    search_hi: float = 6.0,
    default_split: float = 2.5,
) -> float | None:
    """Detect trunk->canopy transition from crown-width growth.

    Trunk slices are narrow (radius ~ trunk thickness); where the 95th-percentile
    radial extent jumps to >= max(min_radius, growth * trunk_radius) the canopy
    starts. Returns the band bottom, or None when no clear growth is found.
    """
    hi = float(np.max(heights)) if len(heights) else 0.0
    if hi <= search_lo + bin_m:
        return None
    center = np.median(xy, axis=0)
    r = np.hypot(xy[:, 0] - center[0], xy[:, 1] - center[1])
    edges = np.arange(0.0, hi + bin_m, bin_m)
    band = np.clip(((heights) / bin_m).astype(np.int64), 0, len(edges) - 2)
    radii = np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        sel = band == b
        if sel.sum() >= 5:
            radii[b] = np.percentile(r[sel], 95)
    trunk_bands = [
        radii[b] for b in range(len(radii)) if radii[b] == radii[b] and edges[b] < min(search_lo, 2.0)
    ]
    trunk_r = float(np.median(trunk_bands)) if trunk_bands else 0.3
    threshold = max(min_radius, growth * trunk_r)
    for b in range(len(radii)):
        bottom = edges[b]
        if bottom < search_lo or bottom > min(search_hi, hi):
            continue
        if radii[b] == radii[b] and radii[b] >= threshold:
            return float(bottom)
    return None


def separate_canopy(
    points: np.ndarray,
    ground_mask: np.ndarray,
    cluster_voxel: float = 0.35,
    min_cluster_points: int = 30,
    bin_m: float = 0.25,
    default_split: float = 2.5,
    search_lo: float = 0.8,
    search_hi: float = 3.5,
    method: str = "combined",
    min_radius: float = 0.8,
    growth: float = 2.5,
) -> dict:
    """Return canopy/trunk masks over the full cloud plus per-cluster statistics.

    Parameters:
      cluster_voxel: voxel connectivity for single-tree clustering
      min_cluster_points: ignore tiny clusters (noise)
      bin_m: height histogram bin
      default_split: trunk/canopy height when no clear split is found
      search_lo/hi: split search range above terrain (m)
      method: 'valley' | 'width' | 'combined'
      min_radius: crown-width jump threshold floor (m)
      growth: crown radius must exceed this factor of the trunk radius
    """
    from .ground import relative_heights

    if method not in ("valley", "width", "combined"):
        raise ValueError(f"unknown canopy method: {method}")
    n = len(points)
    canopy = np.zeros(n, dtype=bool)
    trunk = np.zeros(n, dtype=bool)
    ng_idx = np.flatnonzero(~ground_mask)
    stats = {"clusters": 0, "canopy_points": 0, "trunk_points": 0, "splits": [], "method": method}
    if len(ng_idx) == 0:
        return {"canopy_mask": canopy, "trunk_mask": trunk, "stats": stats}

    heights_all = relative_heights(points, cell=2.0)
    labels = _voxel_labels(points[ng_idx], cluster_voxel)
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    boundaries = np.flatnonzero(np.diff(sorted_labels)) + 1
    for group in np.split(order, boundaries):
        if len(group) < min_cluster_points:
            continue
        pts_full = ng_idx[group]
        h = heights_all[pts_full]
        split = _cluster_split(h, bin_m, default_split, search_lo, min(search_hi, max(search_hi, float(h.max()))))
        if method in ("width", "combined"):
            wsplit = _cluster_width_split(
                points[pts_full, :2], h, bin_m=max(bin_m, 0.5), default_split=default_split,
                min_radius=min_radius, growth=growth,
                search_lo=search_lo, search_hi=max(search_hi, 6.0),
            )
            if wsplit is not None:
                split = min(split, wsplit) if method == "combined" else wsplit
        above = h > split
        canopy[pts_full[above]] = True
        trunk[pts_full[~above]] = True
        stats["clusters"] += 1
        stats["splits"].append(round(float(split), 2))
    stats["canopy_points"] = int(canopy.sum())
    stats["trunk_points"] = int(trunk.sum())
    return {"canopy_mask": canopy, "trunk_mask": trunk, "stats": stats}
