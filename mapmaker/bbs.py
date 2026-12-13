"""BBS relocalization asset pipeline (integrated, post map-processing stage).

Generates, inside <package>/relocalization_assets/:
  global_map_downsampled.pcd   0.5 m voxel downsampled map (BBS level-0)
  voxelmaps_coords/*.pcd       candidate-local blocks (40 m tiles + margin)
  voxel_params.txt             block / voxel parameters
  polar_context.db             keyframe descriptor database (sqlite)
  polar_context.yaml           descriptor parameters
  keyframes/tile_*.pcd         polar-context patch sources
  relocalization_assets.yaml   asset manifest + frame notes

Then rewrites metadata.yaml to register `assets.relocalization_assets`.
Deviations from the agt mapping pipeline (keyframes) are documented inline:
this tool derives overlapping map tiles as surrogate keyframes.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np
import yaml

from .cloud import voxel_downsample
from .pcd_io import read_pcd, write_pcd
from .package import load_metadata, register_relocalization_assets, _write_manifest

BBS_MIN_LEVEL = 0.5
BBS_LEVELS = 5

BLOCK_SIZE = 40.0
BLOCK_MARGIN = 4.0
MIN_BLOCK_POINTS = 30

TILE_SIZE = 20.0
TILE_STRIDE = 10.0
MIN_TILE_POINTS = 200
MAX_TILES = 4000

RINGS = 20
SECTORS = 60
MAX_RADIUS = 20.0


def add_relocalization_assets(
    package_dir,
    tile_size: float = TILE_SIZE,
    tile_stride: float = TILE_STRIDE,
    block_size: float = BLOCK_SIZE,
    rings: int = RINGS,
    sectors: int = SECTORS,
    max_radius: float = MAX_RADIUS,
) -> dict:
    pkg = Path(package_dir)
    metadata = load_metadata(pkg)
    loc_rel = metadata["assets"]["localization_map"]
    loc_path = pkg / loc_rel
    if not loc_path.is_file():
        raise FileNotFoundError(f"localization_map missing: {loc_path}")

    assets_dir = pkg / "relocalization_assets"
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True)
    (assets_dir / "keyframes").mkdir()
    voxels_dir = assets_dir / "voxelmaps_coords"
    voxels_dir.mkdir()

    points, _ = read_pcd(loc_path)
    down, _ = voxel_downsample(points, BBS_MIN_LEVEL)
    write_pcd(assets_dir / "global_map_downsampled.pcd", down)

    blocks = _write_blocks(down, voxels_dir, block_size, BLOCK_MARGIN)
    keyframes = _write_keyframes(down, assets_dir, tile_size, tile_stride, rings, sectors, max_radius)
    _write_polar_db(assets_dir / "polar_context.db", keyframes)

    voxel_params = {
        "frame": "map",
        "bbs_min_level": BBS_MIN_LEVEL,
        "bbs_levels": BBS_LEVELS,
        "block_size": block_size,
        "block_margin": BLOCK_MARGIN,
        "candidate_xy_radius": 4.0,
        "candidate_z_radius": 2.0,
    }
    # agt 契约要求放在 voxelmaps_coords/ 内（ros2 校验器会检查这一点）
    (voxels_dir / "voxel_params.txt").write_text(
        "\n".join(f"{k} {v}" for k, v in voxel_params.items()) + "\n", encoding="utf-8"
    )
    (assets_dir / "voxel_params.txt").write_text(
        "\n".join(f"{k} {v}" for k, v in voxel_params.items()) + "\n", encoding="utf-8"
    )

    source_sha = _sha256(loc_path)
    polar_yaml = {
        "schema_version": 1,
        "frame_id": "map",
        "db": "polar_context.db",
        "rings": rings,
        "sectors": sectors,
        "max_radius": float(max_radius),
        "ring_key_index": "max_z_per_ring",
        "sector_key_index": "max_z_per_sector",
        "tile_size": float(tile_size),
        "tile_stride": float(tile_stride),
        "keyframe_count": len(keyframes),
        "source_pcd_sha256": source_sha,
        "query_frame_mode": "mapping_body",
        "note": (
            "keyframe patches are overlapping map tiles (surrogate keyframes); "
            "poses are tile centres in the map frame with identity orientation. "
            "The runtime wrapper composes T_map_body and performs descriptor-yaw "
            "seeded, candidate-local 3D-BBS + small_gicp refinement."
        ),
    }
    (assets_dir / "polar_context.yaml").write_text(
        yaml.safe_dump(polar_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    manifest = {
        "schema_version": 1,
        "map_id": metadata["map_id"],
        "map_version": metadata["map_version"],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator": "3d2dmapmaker bbs-pipeline",
        "source": {
            "pcd": str(loc_rel),
            "sha256": source_sha,
            "points": int(len(points)),
            "downsampled_points": int(len(down)),
        },
        "bbs": {
            "min_level": BBS_MIN_LEVEL,
            "levels": BBS_LEVELS,
            "block_size": block_size,
            "block_margin": BLOCK_MARGIN,
            "blocks": len(blocks),
        },
        "polar_context": {
            "db": "polar_context.db",
            "rings": rings,
            "sectors": sectors,
            "max_radius": float(max_radius),
            "tile_size": float(tile_size),
            "tile_stride": float(tile_stride),
            "keyframes": len(keyframes),
        },
        "frames": {
            "map_frame": "map",
            "query_frame_mode": "mapping_body",
        },
    }
    (assets_dir / "relocalization_assets.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    metadata = register_relocalization_assets(pkg, "3d2dmapmaker bbs-pipeline")
    _write_manifest(pkg, metadata, stage="finalized")

    return {
        "assets_dir": str(assets_dir),
        "downsampled_points": int(len(down)),
        "blocks": len(blocks),
        "keyframes": len(keyframes),
        "polar_db": str(assets_dir / "polar_context.db"),
    }


def _write_blocks(points: np.ndarray, out_dir: Path, block_size: float, margin: float) -> list:
    lo = points[:, :2].min(axis=0) - margin
    hi = points[:, :2].max(axis=0) + margin
    nx = max(1, int(np.ceil((hi[0] - lo[0]) / block_size)))
    ny = max(1, int(np.ceil((hi[1] - lo[1]) / block_size)))
    ix = np.clip(((points[:, 0] - lo[0]) / block_size).astype(np.int64), 0, nx - 1)
    iy = np.clip(((points[:, 1] - lo[1]) / block_size).astype(np.int64), 0, ny - 1)
    keys = iy * nx + ix
    written = []
    for key in np.unique(keys):
        sel = points[keys == key]
        if len(sel) < MIN_BLOCK_POINTS:
            continue
        bx, by = int(key % nx), int(key // nx)
        cx = lo[0] + (bx + 0.5) * block_size
        cy = lo[1] + (by + 0.5) * block_size
        name = f"v_{int(round(cx)):+05d}_{int(round(cy)):+05d}.pcd"
        write_pcd(out_dir / name, sel)
        written.append(name)
    return written


def _write_keyframes(points, assets_dir: Path, tile_size: float, stride: float, rings: int, sectors: int, max_radius: float) -> list:
    lo = points[:, :2].min(axis=0)
    hi = points[:, :2].max(axis=0)
    xs = np.arange(lo[0] + tile_size / 2.0, hi[0] + 1e-6, stride)
    ys = np.arange(lo[1] + tile_size / 2.0, hi[1] + 1e-6, stride)
    half = tile_size / 2.0
    keyframes = []
    for cy in ys:
        for cx in xs:
            if len(keyframes) >= MAX_TILES:
                return keyframes
            sel = (
                (np.abs(points[:, 0] - cx) <= half)
                & (np.abs(points[:, 1] - cy) <= half)
            )
            tile = points[sel]
            if len(tile) < MIN_TILE_POINTS:
                continue
            ring_key, sector_key = _polar_keys(tile, (cx, cy), rings, sectors, max_radius)
            name = f"keyframes/tile_{len(keyframes):04d}.pcd"
            write_pcd(assets_dir / name, tile)
            keyframes.append(
                {
                    "patch": name,
                    "x": float(cx),
                    "y": float(cy),
                    "z": float(np.median(tile[:, 2])),
                    "num_points": int(len(tile)),
                    "ring_key": ring_key,
                    "sector_key": sector_key,
                }
            )
    return keyframes


def _polar_keys(tile: np.ndarray, center_xy, rings: int, sectors: int, max_radius: float):
    rel = tile - np.array([center_xy[0], center_xy[1], 0.0])
    r = np.hypot(rel[:, 0], rel[:, 1])
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    ring = np.clip((r / max_radius * rings).astype(np.int64), 0, rings - 1)
    sector = np.clip(((ang + np.pi) / (2 * np.pi) * sectors).astype(np.int64), 0, sectors - 1)
    z = rel[:, 2] - float(np.min(rel[:, 2]))
    desc = np.zeros((rings, sectors), np.float32)
    np.maximum.at(desc.ravel(), ring * sectors + sector, z.astype(np.float32))
    ring_key = desc.max(axis=1).astype("<f4")
    sector_key = desc.max(axis=0).astype("<f4")
    return ring_key, sector_key


def _write_polar_db(db_path: Path, keyframes: list) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA journal_mode=DELETE")
        con.execute(
            "CREATE TABLE keyframes ("
            "id INTEGER PRIMARY KEY, patch TEXT NOT NULL, "
            "x REAL, y REAL, z REAL, qx REAL, qy REAL, qz REAL, qw REAL, "
            "num_points INTEGER, ring_key BLOB, sector_key BLOB)"
        )
        con.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        con.executemany(
            "INSERT INTO keyframes (patch, x, y, z, qx, qy, qz, qw, num_points, ring_key, sector_key) "
            "VALUES (?,?,?,?,0,0,0,1,?,?,?)",
            [
                (
                    k["patch"], k["x"], k["y"], k["z"], k["num_points"],
                    k["ring_key"].tobytes(), k["sector_key"].tobytes(),
                )
                for k in keyframes
            ],
        )
        con.execute("INSERT INTO metadata VALUES ('descriptor', 'agt-polar-context/ring-sector/max-z')")
        con.commit()
    finally:
        con.close()


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
