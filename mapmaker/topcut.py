"""Top-occluder removal algorithms.

Two methods, both exposed through session/CLI/UI:

- height:  delete points whose height above local terrain exceeds a threshold
           (simple, fast, cuts tall trunks' tops too).
- suspend: geometric support analysis. A candidate high point is KEPT when the
           vertical column below it is well populated (trunks/pillars are
           supported), and REMOVED when it hangs in the air (tree crowns,
           eaves, suspended clutter) — this preserves tall columns while
           deleting canopy/overhangs, regardless of absolute height.
"""

from __future__ import annotations

import numpy as np


def suspended_mask(
    points: np.ndarray,
    ground_mask: np.ndarray,
    min_height: float = 1.5,
    support_radius: float = 0.6,
    support_depth: float = 2.0,
    min_support: int = 30,
    voxel: float = 0.5,
    layer_min: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (keep_mask, candidate_mask).

    A candidate high point is supported only when EVERY 0.5 m voxel layer below
    it (down to support_depth) contains points — i.e. a continuous column down
    to lower structures. This prevents floating blobs from "self-supporting":
    a hanging crown has no points in its deepest support layer.

    Parameters:
      min_height    only points higher than this above terrain are candidates
      support_radius XY radius of the support column
      support_depth how deep below the point to look for support
      min_support   minimum total points in the column
      layer_min     minimum points in every single layer to call it continuous
    """
    from .ground import relative_heights

    n = len(points)
    rel = relative_heights(points, cell=2.0)
    cand = (~ground_mask) & (rel > min_height)
    keep = np.ones(n, dtype=bool)
    if not cand.any():
        return keep, cand

    keys = np.floor(points / voxel).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inv).astype(np.int64)
    su = np.ascontiguousarray(uniq).view([("x", "i8"), ("y", "i8"), ("z", "i8")]).ravel()

    layers = max(1, int(round(support_depth / voxel)))
    offsets = []
    for dz in range(-layers, 0):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                offsets.append((dx, dy, dz))
    offsets = np.asarray(offsets, dtype=np.int64)

    cand_keys = keys[cand]
    sub = cand_keys[:, None, :] + offsets[None, :, :]  # (m, K, 3)
    sub_flat = np.ascontiguousarray(sub.reshape(-1, 3))
    sub_view = sub_flat.view([("x", "i8"), ("y", "i8"), ("z", "i8")]).ravel()
    pos = np.searchsorted(su, sub_view)
    pos_clip = np.clip(pos, 0, len(su) - 1)
    match = su[pos_clip] == sub_view
    found = np.where(match, counts[pos_clip], 0).reshape(len(cand_keys), len(offsets))

    per_layer = found.reshape(len(cand_keys), layers, 9).sum(axis=2)  # (m, layers)
    total = per_layer.sum(axis=1)
    continuous = (per_layer >= layer_min).all(axis=1) & (total >= min_support)

    idx = np.flatnonzero(cand)
    keep[idx[~continuous]] = False
    return keep, cand


def top_cut(
    points: np.ndarray,
    ground_mask: np.ndarray,
    method: str = "height",
    max_rel_z: float | None = None,
    terrain_cell: float = 2.0,
    min_height: float = 1.5,
    support_radius: float = 0.6,
    support_depth: float = 2.0,
    min_support: int = 30,
) -> tuple[np.ndarray, dict]:
    """Unified top-occluder cut. Returns (keep_mask, stats)."""
    n = len(points)
    if method == "suspend":
        keep, cand = suspended_mask(
            points,
            ground_mask,
            min_height=min_height,
            support_radius=support_radius,
            support_depth=support_depth,
            min_support=min_support,
        )
        removed = int((~keep).sum() & int(cand.sum()))
        stats = {
            "method": "suspend",
            "candidates": int(cand.sum()),
            "removed": int(np.count_nonzero(cand & ~keep)),
            "kept_supported": int(np.count_nonzero(cand & keep)),
            "min_height": float(min_height),
            "support_radius": float(support_radius),
            "support_depth": float(support_depth),
            "min_support": int(min_support),
        }
        return keep, stats
    if max_rel_z is None:
        raise ValueError("method='height' 需要 max_rel_z")
    from .ground import relative_heights

    heights = relative_heights(points, cell=terrain_cell)
    keep = heights <= float(max_rel_z)
    stats = {
        "method": "height",
        "removed": int(n - keep.sum()),
        "max_rel_z": float(max_rel_z),
    }
    return keep, stats
