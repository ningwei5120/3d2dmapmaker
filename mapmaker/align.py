"""PCA-assisted alignment suggestions for origin/orientation correction."""

from __future__ import annotations

import numpy as np

from .ground import relative_heights


def pca_suggest(points: np.ndarray, ground_mask: np.ndarray | None = None) -> dict:
    """Suggest yaw / roll / pitch / origin from the ground plane via PCA.

    - yaw: dominant horizontal direction of the ground points (rotates it to +X)
    - roll/pitch: tilt of the fitted ground plane normal (levels it to +Z)
    - origin: centroid of the ground points (a sensible world origin)
    """
    if len(points) < 16:
        raise ValueError("点云点数不足，无法做 PCA 分析")
    if ground_mask is not None and np.count_nonzero(ground_mask) >= 16:
        ground = points[ground_mask]
    else:
        h = relative_heights(points, cell=2.0)
        ground = points[h < np.percentile(h, 20)]

    xy = ground[:, :2]
    centroid = xy.mean(axis=0)
    centered = xy - centroid
    cov = centered.T @ centered / max(1, len(centered) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    yaw_deg = float(np.degrees(np.arctan2(major[1], major[0])))

    c3 = ground - ground.mean(axis=0)
    _, _, vh = np.linalg.svd(c3, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    nx, ny, nz = (float(v) for v in normal)
    h_xz = float(np.hypot(nx, nz)) or 1e-12
    pitch_deg = float(np.degrees(np.arctan2(-nx, nz)))
    roll_deg = float(np.degrees(np.arctan2(ny, h_xz)))

    return {
        "yaw_deg": round(yaw_deg, 2),
        "roll_deg": round(roll_deg, 2),
        "pitch_deg": round(pitch_deg, 2),
        "origin": [round(float(centroid[0]), 3), round(float(centroid[1]), 3),
                   round(float(np.median(ground[:, 2])), 3)],
        "ground_points_used": int(len(ground)),
        "planarity": round(float(eigvals[0] / max(eigvals[1], 1e-12)), 4),
    }
