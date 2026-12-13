"""Post-BBS quality evaluation for relocalization assets.

Metrics (all offline, computed from the generated assets):
  coverage        fraction of downsampled map points inside a voxel block bbox
  keyframe_coverage  nearest-keyframe distance stats + fraction inside descriptor radius
  distinctiveness 1 - mean best-match ring-key similarity (higher = less ambiguous)
  score           0.40*coverage + 0.30*keyframe_fraction + 0.30*distinctiveness (0-100)

Writes <package>/bbs_quality_report.yaml and returns the metrics dict.
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import yaml

_BLOCK_RE = re.compile(r"v_([+-]?\d+)_([+-]?\d+)\.pcd$")


def _read_voxel_params(vox_dir: Path) -> dict:
    params = {"block_size": 40.0, "block_margin": 4.0}
    f = vox_dir / "voxel_params.txt"
    if f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2:
                try:
                    params[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return params


def _ring_keys(db: Path) -> np.ndarray:
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        rows = conn.execute("SELECT ring_key FROM keyframes").fetchall()
    keys = [np.frombuffer(r[0], dtype=np.float32) for r in rows if r[0]]
    if not keys:
        return np.zeros((0, 0), np.float32)
    return np.vstack(keys)


def _keyframe_centers(db: Path) -> np.ndarray:
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        rows = conn.execute("SELECT x, y, z FROM keyframes").fetchall()
    return np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 3))


def evaluate_bbs_quality(package_dir, write_report: bool = True) -> dict:
    from .pcd_io import read_pcd

    pkg = Path(package_dir)
    assets = pkg / "relocalization_assets"
    down_path = assets / "global_map_downsampled.pcd"
    db_path = assets / "polar_context.db"
    vox_dir = assets / "voxelmaps_coords"
    if not down_path.is_file() or not db_path.is_file():
        raise FileNotFoundError("relocalization_assets 不完整（缺降采样图或描述子库）")

    down, _ = read_pcd(down_path)
    params = _read_voxel_params(vox_dir)
    half = params["block_size"] / 2.0 + params["block_margin"]

    centers = []
    for f in vox_dir.glob("*.pcd"):
        m = _BLOCK_RE.search(f.name)
        if m:
            centers.append((float(m.group(1)), float(m.group(2))))
    blocks = np.asarray(centers) if centers else np.zeros((0, 2))

    # coverage: every downsampled point should fall inside some block bbox
    if len(blocks) and len(down):
        inside = (
            (np.abs(down[:, None, 0] - blocks[None, :, 0]) <= half)
            & (np.abs(down[:, None, 1] - blocks[None, :, 1]) <= half)
        ).any(axis=1)
        coverage = float(inside.mean())
    else:
        coverage = 0.0

    # keyframe spatial coverage
    kf = _keyframe_centers(db_path)
    radius = 20.0
    yml = assets / "polar_context.yaml"
    if yml.is_file():
        meta = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        radius = float(meta.get("max_radius", radius))
    if len(kf) and len(down):
        from scipy.spatial import cKDTree  # type: ignore

        dists, _ = cKDTree(kf).query(down, k=1)
        kf_stats = {
            "p50_m": round(float(np.percentile(dists, 50)), 2),
            "p90_m": round(float(np.percentile(dists, 90)), 2),
            "max_m": round(float(dists.max()), 2),
            "fraction_within_radius": round(float((dists <= radius).mean()), 4),
        }
    else:
        kf_stats = {"p50_m": None, "p90_m": None, "max_m": None, "fraction_within_radius": 0.0}

    # descriptor distinctiveness from ring keys
    ring = _ring_keys(db_path)
    if len(ring) > 1:
        norm = ring / np.maximum(np.linalg.norm(ring, axis=1, keepdims=True), 1e-9)
        sim = norm @ norm.T
        np.fill_diagonal(sim, -1.0)
        best = sim.max(axis=1)
        distinctiveness = float(1.0 - np.clip(best, 0.0, 1.0).mean())
    else:
        distinctiveness = 0.0

    score = 100.0 * (
        0.40 * coverage
        + 0.30 * kf_stats["fraction_within_radius"]
        + 0.30 * distinctiveness
    )
    grade = "A" if score >= 85 else "B" if score >= 70 else "C" if score >= 55 else "D"

    report = {
        "schema_version": 1,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "package_dir": str(pkg),
        "score": round(score, 1),
        "grade": grade,
        "metrics": {
            "downsampled_points": int(len(down)),
            "blocks": int(len(blocks)),
            "block_half_extent_m": round(half, 2),
            "coverage": round(coverage, 4),
            "keyframes": int(len(kf)),
            "keyframe_distance": kf_stats,
            "descriptor_distinctiveness": round(distinctiveness, 4),
        },
        "weights": {"coverage": 0.40, "keyframe_fraction": 0.30, "distinctiveness": 0.30},
    }
    if write_report:
        (pkg / "bbs_quality_report.yaml").write_text(
            yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    return report
