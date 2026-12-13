"""Ground segmentation: grid minimum-Z + RANSAC plane + least-squares refinement."""

from __future__ import annotations

import numpy as np


def segment_ground(
    points: np.ndarray,
    cell: float = 1.0,
    thickness: float = 0.2,
    max_iter: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """Return boolean ground mask.

    Method: per-cell minimum Z becomes a robust ground surface; a RANSAC plane
    is fitted on the cell minima and refined with least squares. Points within
    `thickness` of the plane are ground. Works well on flat / gently sloped
    terrain; steep multi-plane scenes should use CSF/patchwork++ upstream.
    """
    if len(points) < 3:
        return np.ones(len(points), dtype=bool)

    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    min_z = np.full(len(uniq), np.inf)
    np.minimum.at(min_z, inv, points[:, 2])
    centers = (uniq + 0.5) * cell
    sample = np.column_stack([centers[:, 0], centers[:, 1], min_z])
    n = len(sample)

    if n < 8:
        z0 = float(np.percentile(points[:, 2], 2))
        return np.abs(points[:, 2] - z0) < thickness

    rng = np.random.default_rng(seed)
    best_inliers = 0
    best = None
    for _ in range(max_iter):
        p1, p2, p3 = sample[rng.choice(n, 3, replace=False)]
        normal = np.cross(p2 - p1, p3 - p1)
        if abs(normal[2]) < 1e-6:
            continue
        a = -normal[0] / normal[2]
        b = -normal[1] / normal[2]
        c = normal @ p1 / normal[2]
        resid = np.abs(sample[:, 2] - (a * sample[:, 0] + b * sample[:, 1] + c))
        count = int(np.count_nonzero(resid < thickness))
        if count > best_inliers:
            best_inliers = count
            best = resid < thickness

    if best is None:
        z0 = float(np.percentile(points[:, 2], 2))
        return np.abs(points[:, 2] - z0) < thickness

    # least-squares refinement on inlier cell minima
    sel = sample[best]
    A = np.column_stack([sel[:, 0], sel[:, 1], np.ones(len(sel))])
    (a, b, c), *_ = np.linalg.lstsq(A, sel[:, 2], rcond=None)
    plane_z = a * points[:, 0] + b * points[:, 1] + c
    return np.abs(points[:, 2] - plane_z) < thickness


def estimate_terrain(points: np.ndarray, cell: float = 2.0) -> np.ndarray:
    """Per-point terrain height from per-cell min-Z smoothed by 3x3 median.

    Handles sloped terrain (groves, hills) where a single RANSAC plane fails.
    Returns the terrain z reference for every point.
    """
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    nx = uniq[:, 0] - uniq[:, 0].min()
    ny = uniq[:, 1] - uniq[:, 1].min()
    h, w = int(ny.max()) + 1, int(nx.max()) + 1
    grid = np.full((h, w), np.nan)
    min_z = np.full(len(uniq), np.inf)
    np.minimum.at(min_z, inv, points[:, 2])
    grid[ny, nx] = min_z

    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(np.pad(grid, 1, mode="edge"), (3, 3))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        smooth = np.nanmedian(win, axis=(-1, -2))
    terrain = smooth[ny, nx]
    terrain = np.where(np.isfinite(terrain), terrain, np.nanmedian(grid))
    return terrain[inv]


def relative_heights(points: np.ndarray, cell: float = 2.0) -> np.ndarray:
    """Point height above the local terrain surface (meters, can be negative)."""
    return points[:, 2] - estimate_terrain(points, cell=cell)


def segment_ground_terrain(points: np.ndarray, cell: float = 2.0, thickness: float = 0.3) -> np.ndarray:
    """Ground mask on sloped terrain: points within `thickness` of local terrain."""
    if len(points) < 3:
        return np.ones(len(points), dtype=bool)
    return np.abs(relative_heights(points, cell=cell)) < thickness


def segment_ground_csf(
    points: np.ndarray,
    cloth_resolution: float = 0.5,
    rigidness: int = 2,
    threshold: float = 0.5,
    iterations: int = 500,
    slope_smooth: bool = True,
) -> np.ndarray:
    """CSF cloth-simulation ground filtering (Zhang et al. 2016, github.com/jianboqi/CSF).

    The cloth drapes over inverted terrain and adapts to slopes, ridges and
    undulating ground — the standard choice for non-flat scenes. Parameters:
      cloth_resolution: grid size of the simulated cloth (m); smaller = finer, slower
      rigidness: 1 (flexible, steep terrain) / 2 (default) / 3 (flat ground)
      threshold: max distance point-to-cloth to be classified as ground (m)
      iterations: simulation steps
    Requires: pip install cloth-simulation-filter
    """
    try:
        import CSF  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "CSF 未安装：请执行 pip install cloth-simulation-filter "
            "（或换用 ground_mode=terrain）"
        ) from exc

    cs = CSF.CSF()
    cs.params.bSloopSmooth = slope_smooth
    cs.params.cloth_resolution = cloth_resolution
    cs.params.rigidness = rigidness
    cs.params.class_threshold = threshold
    cs.params.interations = iterations
    cs.setPointCloud(np.ascontiguousarray(points, dtype=np.float64))
    ground_ids = CSF.VecInt()
    off_ids = CSF.VecInt()
    with _silenced_stdout():
        cs.do_filtering(ground_ids, off_ids)
    mask = np.zeros(len(points), dtype=bool)
    ids = np.asarray(list(ground_ids), dtype=np.int64)
    ids = ids[ids >= 0]
    mask[ids] = True
    return mask


from contextlib import contextmanager


@contextmanager
def _silenced_stdout():
    """Mute the C++-level prints from CSF during filtering."""
    import os
    import sys

    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(1)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)
