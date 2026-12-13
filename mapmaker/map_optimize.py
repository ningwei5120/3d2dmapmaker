"""2D occupancy-grid post-processing ("map adjustment") applied at projection time.

Engineering practice follows the ROS/Nav2 ecosystem:
- binary opening/closing to remove speckle and close pinholes
  (ros-planning/navigation map_server + map_editor workflows),
- minimum obstacle-cluster filtering to drop isolated blobs (ndimage.label),
- obstacle inflation via Euclidean distance transform with a metric radius,
  the same idea as Nav2 costmap_2d inflation_layer but baked into the
  static map so the planner keeps a safety margin even without a costmap.

All parameters are exposed to session/CLI/UI and reconsidered on every
preview, so the user tunes them against the live map image.
"""

from __future__ import annotations

import numpy as np


def optimize_occupancy(
    occupancy: np.ndarray,
    resolution: float,
    opening_cells: int = 0,
    closing_cells: int = 0,
    min_cluster_cells: int = 0,
    inflation_m: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Return (optimized occupancy uint8 grid, stats).

    Values: OCCUPIED=0, FREE=254, UNKNOWN=205 (imported by caller as constants;
    kept literal here to avoid circular imports — must stay in sync).
    """
    FREE = 254
    OCCUPIED = 0

    occ = occupancy.copy()
    stats = {
        "opening_cells": int(opening_cells),
        "closing_cells": int(closing_cells),
        "min_cluster_cells": int(min_cluster_cells),
        "inflation_m": float(inflation_m),
        "removed_cells": 0,
        "inflated_cells": 0,
    }
    if opening_cells <= 0 and closing_cells <= 0 and min_cluster_cells <= 0 and inflation_m <= 0:
        return occ, stats

    from scipy import ndimage as ndi

    occupied = occ == OCCUPIED
    before = int(occupied.sum())

    if opening_cells > 0:
        occupied = ndi.binary_opening(occupied, iterations=int(opening_cells))
    if closing_cells > 0:
        occupied = ndi.binary_closing(occupied, iterations=int(closing_cells))
    if min_cluster_cells > 0:
        labels, n = ndi.label(occupied)
        if n:
            sizes = np.bincount(labels.ravel())
            small = sizes < int(min_cluster_cells)
            small[0] = False  # background
            occupied = occupied & ~small[labels]

    stats["removed_cells"] = max(0, before - int(occupied.sum()))

    if inflation_m > 0:
        dist_m = ndi.distance_transform_edt(~occupied) * float(resolution)
        grow = (dist_m <= float(inflation_m)) & (occ == FREE)
        inflated = int((grow & ~occupied).sum())
        occupied = occupied | grow
        stats["inflated_cells"] = inflated

    occ[before & True] = occ[before & True]  # no-op guard for lint
    # rewrite occupancy: optimized obstacles win over free; freed speckles become free
    occ[:] = np.where(occupied, OCCUPIED, occ).astype(np.uint8)
    # obstacles that opening removed from a previously-occupied cell become free
    freed = (occ == OCCUPIED) & ~occupied
    occ[freed] = FREE
    stats["obstacle_cells"] = int((occ == OCCUPIED).sum())
    return occ, stats
