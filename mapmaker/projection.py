"""2D projection: occupancy / elevation / slope / obstacle layers on a common grid."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from . import visibility

FREE = 254
OCCUPIED = 0
UNKNOWN = 205


def build_layers(
    points: np.ndarray,
    ground_mask: np.ndarray,
    resolution: float = 0.1,
    margin: float = 2.0,
    obstacle_min_height: float = 0.15,
    vision_fill: str = "interior",
    trajectory: Optional[Iterable] = None,
    map_opts: Optional[dict] = None,
) -> dict:
    """Project the cloud onto a Nav2-style occupancy grid plus terrain layers.

    All outputs share one grid: `origin` is the world position of cell (0,0)
    which is the lower-left corner of the map image.

    map_opts (optional): occupancy-grid post-processing —
      {opening_cells, closing_cells, min_cluster_cells, inflation_m}
      applied after vision fill (see map_optimize.optimize_occupancy).
    """
    xy = points[:, :2]
    mins = xy.min(axis=0) - margin
    maxs = xy.max(axis=0) + margin
    w = max(1, int(np.ceil((maxs[0] - mins[0]) / resolution)))
    h = max(1, int(np.ceil((maxs[1] - mins[1]) / resolution)))
    n = w * h

    ix = np.clip(((points[:, 0] - mins[0]) / resolution).astype(np.int64), 0, w - 1)
    iy = np.clip(((points[:, 1] - mins[1]) / resolution).astype(np.int64), 0, h - 1)
    idx = iy * w + ix

    occupancy = np.full(n, UNKNOWN, np.uint8)

    gidx = idx[ground_mask]
    occupancy[gidx] = FREE

    elevation = np.full(n, np.inf, np.float32)
    np.minimum.at(elevation, gidx, points[ground_mask, 2].astype(np.float32))
    elevation[elevation == np.inf] = np.nan

    non_ground = ~ground_mask
    obstacle_height = np.zeros(n, np.float32)
    if non_ground.any():
        ng_idx = idx[non_ground]
        ref = elevation[ng_idx]
        fallback = np.nanmedian(elevation) if np.isfinite(elevation).any() else 0.0
        ref = np.where(np.isfinite(ref), ref, fallback)
        heights = (points[non_ground, 2] - ref).astype(np.float32)
        above = heights > obstacle_min_height
        np.maximum.at(obstacle_height, ng_idx[above], heights[above])
        occupancy[ng_idx[above]] = OCCUPIED

    occ_grid = occupancy.reshape(h, w)
    elev_grid = elevation.reshape(h, w)
    height_grid = obstacle_height.reshape(h, w)

    vision = {"mode": vision_fill, "filled_cells": 0}
    if vision_fill not in ("none", "interior", "rays"):
        raise ValueError(f"unknown vision_fill mode: {vision_fill}")
    if vision_fill == "interior":
        occ_grid, filled = visibility.interior_fill(occ_grid)
        vision["filled_cells"] = filled
    elif vision_fill == "rays":
        if trajectory is None:
            raise ValueError("vision_fill='rays' requires a trajectory")
        occ_grid, filled = visibility.ray_fill(
            occ_grid, trajectory, resolution, (float(mins[0]), float(mins[1]))
        )
        vision["filled_cells"] = filled

    slope_grid = _slope_deg(elev_grid, resolution)
    ground_ratio = float(np.count_nonzero(ground_mask)) / max(1, len(points))

    map_stats = None
    if map_opts:
        from .map_optimize import optimize_occupancy

        occ_grid, map_stats = optimize_occupancy(
            occ_grid,
            float(resolution),
            opening_cells=int(map_opts.get("opening_cells", 0) or 0),
            closing_cells=int(map_opts.get("closing_cells", 0) or 0),
            min_cluster_cells=int(map_opts.get("min_cluster_cells", 0) or 0),
            inflation_m=float(map_opts.get("inflation_m", 0.0) or 0.0),
        )

    return {
        "width": w,
        "height": h,
        "resolution": float(resolution),
        "origin": (float(mins[0]), float(mins[1])),
        "occupancy": occ_grid,
        "elevation": elev_grid,
        "slope_deg": slope_grid,
        "obstacle_height": height_grid,
        "ground_ratio": ground_ratio,
        "vision_fill": vision,
        "map_optimize": map_stats,
    }


def _slope_deg(elevation: np.ndarray, resolution: float) -> np.ndarray:
    known = np.isfinite(elevation)
    if not known.any():
        return zeros_long(elevation.shape)
    fill = np.where(known, elevation, np.nanmedian(elevation))
    dzdy, dzdx = np.gradient(fill, resolution)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    slope[~known] = 0.0
    return slope.astype(np.float32)


def zeros_long(shape) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


def occupancy_to_pgm(occupancy: np.ndarray) -> np.ndarray:
    """PGM rows are top-down; grid row 0 is the map's bottom edge."""
    return np.flipud(occupancy)


def normalize_to_uint8(values: np.ndarray, vmin: float, vmax: float, unknown_value: int = 0) -> np.ndarray:
    out = np.full(values.shape, unknown_value, np.uint8)
    known = np.isfinite(values)
    if known.any() and vmax > vmin:
        scaled = (values[known] - vmin) / (vmax - vmin)
        out[known] = np.clip(np.round(scaled * 253.0) + 1.0, 1, 254).astype(np.uint8)
    return out
