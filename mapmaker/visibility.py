"""Unknown-space completion ("fan/visibility fill").

Two modes, matching what the user asked for:

- interior: no trajectory needed. Unknown connected components that do NOT
  touch the map border and that border free space are filled as free.
- rays:        trajectory-based ray casting. From each pose, rays are stepped
  outward; every unknown cell along a ray up to the first obstacle or map
  border becomes free. This is the actual "sensor fan" model.

Cell values mirror projection.py (FREE/UNKNOWN/OCCUPIED); kept local to avoid
an import cycle.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

FREE = 254
OCCUPIED = 0
UNKNOWN = 205


def _dilate(mask: np.ndarray) -> np.ndarray:
    """8-neighborhood dilation without wrap-around."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.zeros_like(mask)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out


def _touch_border(mask: np.ndarray) -> bool:
    return bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    )


def interior_fill(occupancy: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill enclosed unknown holes that ring free space. Returns (grid, filled)."""
    occ = occupancy.copy()
    unknown = occ == UNKNOWN
    if not unknown.any():
        return occ, 0
    free = occ == FREE
    free_neighborhood = _dilate(free)
    holes = unknown & free_neighborhood & ~_outer_unknown(unknown)
    filled = int(np.count_nonzero(holes))
    occ[holes] = FREE
    return occ, filled


def _outer_unknown(unknown: np.ndarray) -> np.ndarray:
    """Unknown cells connected (8-conn) to the map border."""
    try:
        from scipy import ndimage  # type: ignore

        lab, num = ndimage.label(unknown, structure=np.ones((3, 3)))
        if num == 0:
            return np.zeros_like(unknown)
        border_labels = set()
        for edge in (lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]):
            border_labels.update(int(v) for v in np.unique(edge) if v != 0)
        if not border_labels:
            return np.zeros_like(unknown)
        return np.isin(lab, list(border_labels))
    except ImportError:
        outer = np.zeros_like(unknown)
        outer[0, :] = unknown[0, :]
        outer[-1, :] = unknown[-1, :]
        outer[:, 0] |= unknown[:, 0]
        outer[:, -1] |= unknown[:, -1]
        for _ in range(100_000):
            grown = _dilate(outer) & unknown
            if np.array_equal(grown, outer):
                break
            outer = grown
        return outer


def ray_fill(
    occupancy: np.ndarray,
    poses: Iterable,
    resolution: float,
    origin: tuple[float, float],
    max_range: float = 25.0,
    angle_step_deg: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Trajectory fan fill. `poses` are (x, y[, yaw]); yaw biases the sweep.

    Rays stop at occupied cells or the map border; cells behind obstacles stay
    unknown, which is exactly the sensor visibility behaviour we want.
    """
    occ = occupancy.copy()
    h, w = occ.shape
    ox, oy = float(origin[0]), float(origin[1])
    sample = resolution * 0.5
    filled = 0
    for pose in poses:
        px, py = float(pose[0]), float(pose[1])
        yaw_bias = float(pose[2]) if len(pose) > 2 else 0.0
        angles = np.deg2rad(np.arange(0.0, 360.0, angle_step_deg)) + yaw_bias
        rs = np.arange(sample, max_range, sample)
        pxs = px + np.cos(angles)[:, None] * rs[None, :]
        pys = py + np.sin(angles)[:, None] * rs[None, :]
        cxs = ((pxs - ox) / resolution).astype(np.int64)
        cys = ((pys - oy) / resolution).astype(np.int64)
        inb = (cxs >= 0) & (cxs < w) & (cys >= 0) & (cys < h)
        # find first sample that is out of bounds or hits an obstacle per ray
        stop = ~inb
        stop |= (np.where(inb, occ[np.clip(cys, 0, h - 1), np.clip(cxs, 0, w - 1)], UNKNOWN) == OCCUPIED)
        first_stop = np.argmax(stop, axis=1)
        any_stop = stop.any(axis=1)
        for i in np.flatnonzero(any_stop):
            k = int(first_stop[i])
            seg = slice(0, k)
            gx, gy = cxs[i, seg], cys[i, seg]
            ok = inb[i, seg]
            gx, gy = gx[ok], gy[ok]
            unk = occ[gy, gx] == UNKNOWN
            if unk.any():
                filled += int(np.count_nonzero(unk))
                occ[gy[unk], gx[unk]] = FREE
    return occ, filled


def load_trajectory(path) -> np.ndarray:
    """Read `x y [yaw]` per line (spaces or commas). Blank/#-lines are skipped. Returns Nx3."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            vals = [float(v) for v in parts[:3]]
            if len(vals) == 2:
                vals.append(0.0)
            rows.append(vals)
    if not rows:
        raise ValueError(f"empty trajectory file: {path}")
    return np.asarray(rows, dtype=np.float64)
