"""Point cloud preparation: downsampling, denoising, transforms, manual deletion masks."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np


def voxel_downsample(points: np.ndarray, voxel: float, extra: Dict[str, np.ndarray] | None = None):
    """Centroid downsample. Returns (points, extras) aggregated by mean."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    out = np.zeros((len(counts), 3))
    for i in range(3):
        out[:, i] = np.bincount(inv, weights=points[:, i]) / counts
    new_extra = {}
    if extra:
        for name, values in extra.items():
            vals = np.asarray(values, dtype=np.float64)
            if vals.shape == (len(points),):
                new_extra[name] = np.bincount(inv, weights=vals) / counts
    return out, new_extra


def _sparse_voxel_mask(points: np.ndarray, voxel: float, min_neighbors: int) -> np.ndarray:
    keys = np.floor(points / voxel).astype(np.int64)
    _, inv, counts_per_key = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return counts_per_key[inv] >= min_neighbors


def statistical_outlier_mask(
    points: np.ndarray,
    k: int = 16,
    std_ratio: float = 1.0,
    fallback_voxel: float = 0.5,
    min_neighbors: int = 3,
) -> np.ndarray:
    """SOR via scipy KDTree when available, else sparse-voxel occupancy filter."""
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except ImportError:
        return _sparse_voxel_mask(points, fallback_voxel, min_neighbors)
    k_eff = min(k + 1, len(points))
    if k_eff < 3:
        return np.ones(len(points), dtype=bool)
    dists, _ = cKDTree(points).query(points, k=k_eff, workers=-1)
    mean_d = dists[:, 1:].mean(axis=1)
    threshold = mean_d.mean() + std_ratio * mean_d.std()
    return mean_d <= threshold


def yaw_rotation(yaw_deg: float) -> np.ndarray:
    t = np.deg2rad(yaw_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """R = Rz(-yaw) @ Rx(roll) @ Ry(pitch) — Z-up world.

    roll/pitch come from PCA plane fitting (levels the ground normal to +Z),
    yaw aligns the dominant ground direction with +X.
    """
    r = np.radians(roll_deg)
    p = np.radians(pitch_deg)
    y = np.radians(-yaw_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def correction_transform(
    origin_xy=(0.0, 0.0),
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    origin_z: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (R, t) that sends the marked origin (including Z) to (0,0,0) and levels/aligns the frame."""
    R = rotation_matrix(roll_deg, pitch_deg, yaw_deg)
    x0, y0 = float(origin_xy[0]), float(origin_xy[1])
    t = -(R @ np.array([x0, y0, float(origin_z)]))
    return R, t


def correction_matrix_column_major(
    origin_xy=(0.0, 0.0),
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    origin_z: float = 0.0,
) -> list:
    """4x4 homogeneous transform (p' = M p) as a THREE.js column-major array.

    This is the single source of truth for the origin-correction preview:
    the UI fetches this matrix and previews with exactly the transform that
    session.origin() will apply, so preview and commit can never diverge.
    """
    R, t = correction_transform(origin_xy, yaw_deg, roll_deg, pitch_deg, origin_z=origin_z)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return [float(v) for v in M.T.ravel()]


def apply_transform(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return points @ R.T + t


def _frustum_planes(corners: np.ndarray) -> np.ndarray:
    """6 inward-oriented planes (n, d) of a near/far corner frustum (8x3)."""
    order = [(0, 1, 2), (4, 5, 6), (0, 1, 5), (3, 2, 6), (0, 3, 7), (1, 2, 6)]
    centroid = corners.mean(axis=0)
    planes = []
    for a, b, c in order:
        n = np.cross(corners[b] - corners[a], corners[c] - corners[a])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        d = -float(n @ corners[a])
        if n @ centroid + d > 0:
            n, d = -n, -d
        planes.append(np.append(n, d))
    return np.asarray(planes)


def points_in_frustum(points: np.ndarray, corners) -> np.ndarray:
    """Select points inside a convex frustum given as 8 corners (near BL,BR,TR,TL, far ...)."""
    planes = _frustum_planes(np.asarray(corners, dtype=np.float64))
    inside = np.ones(len(points), dtype=bool)
    for plane in planes:
        inside &= points @ plane[:3] + plane[3] <= 1e-6
    return inside


def points_in_polygon(points: np.ndarray, polygon_xy, zmin: float = -np.inf, zmax: float = np.inf) -> np.ndarray:
    """Vectorized point-in-polygon (ray casting) on XY, restricted to a Z band."""
    poly = np.asarray(polygon_xy, dtype=np.float64)
    if len(poly) < 3:
        return np.zeros(len(points), dtype=bool)
    x = points[:, 0][:, None]
    y = points[:, 1][:, None]
    x1 = poly[:, 0][None, :]
    y1 = poly[:, 1][None, :]
    x2 = np.roll(poly[:, 0], -1)[None, :]
    y2 = np.roll(poly[:, 1], -1)[None, :]
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    crossings = cond & (x < x_cross)
    inside_xy = (np.count_nonzero(crossings, axis=1) % 2) == 1
    inside_z = (points[:, 2] >= zmin) & (points[:, 2] <= zmax)
    return inside_xy & inside_z


def mask_inside(points: np.ndarray, mask: dict) -> np.ndarray:
    """Boolean 'inside' test for one mask geometry, independent of its mode."""
    mtype = mask.get("type")
    if mtype == "box":
        lo = np.asarray(mask["min"], dtype=np.float64)
        hi = np.asarray(mask["max"], dtype=np.float64)
        return np.all((points >= lo) & (points <= hi), axis=1)
    if mtype == "frustum":
        return points_in_frustum(points, mask["corners"])
    if mtype in ("polygon", "lasso"):
        return points_in_polygon(
            points,
            mask["points"],
            float(mask.get("zmin", -np.inf)),
            float(mask.get("zmax", np.inf)),
        )
    if mtype in ("cylinder", "circle"):
        cx, cy = mask["center"]
        r = float(mask["radius"])
        zmin = float(mask.get("zmin", -np.inf))
        zmax = float(mask.get("zmax", np.inf))
        return (
            ((points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2 <= r * r)
            & (points[:, 2] >= zmin)
            & (points[:, 2] <= zmax)
        )
    raise ValueError(f"unknown mask type: {mtype}")


def apply_delete_masks(points: np.ndarray, masks: Iterable[dict]) -> np.ndarray:
    """Manual edit masks -> boolean keep-mask.

    Mask dicts:
      {"type": "box",      "min": [...], "max": [...],  "mode": "delete"}
      {"type": "cylinder", "center": [x,y], "radius": r, "zmin": z, "zmax": z}
      {"type": "frustum",  "corners": [[x,y,z] x 8]}
      {"type": "polygon",  "points": [[x,y], ...], "zmin": z, "zmax": z}

    Modes:
      delete (default) - remove points inside the mask.
      keep             - keep ONLY points inside the mask (delete everything else;
                         multiple keep masks are unioned). This is the "人工选择
                         保留部分" escape hatch to prevent accidental mass deletion.
      protect          - never delete points inside this mask, whatever other
                         delete masks say.
    """
    delete_set = np.zeros(len(points), dtype=bool)
    protect_set = np.zeros(len(points), dtype=bool)
    keep_domain = None
    for mask in masks:
        mode = mask.get("mode", "delete")
        inside = mask_inside(points, mask)
        if mode == "keep":
            keep_domain = inside if keep_domain is None else (keep_domain | inside)
        elif mode == "protect":
            protect_set |= inside
        else:
            delete_set |= inside
    if keep_domain is not None:
        delete_set |= ~keep_domain
    delete_set &= ~protect_set
    return ~delete_set
