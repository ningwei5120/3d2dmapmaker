"""Draft map package export, matching the agt map package contract in ~/ros2_ws."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import yaml

from .navmap import write_nav_map
from .pcd_io import write_pcd
from .projection import build_layers

SCHEMA_VERSION = 1


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_draft_package(
    package_dir,
    points: np.ndarray,
    ground_mask: np.ndarray,
    map_id: str,
    map_version: str,
    resolution: float = 0.10,
    margin: float = 2.0,
    obstacle_min_height: float = 0.15,
    vision_fill: str = "interior",
    trajectory=None,
    map_opts=None,
    map_edits=None,
) -> dict:
    """Write nav layers + localization PCD + metadata.yaml (draft stage).

    The draft package intentionally does NOT register relocalization assets;
    the BBS stage attaches them afterwards and rewrites metadata.yaml.
    map_opts: occupancy post-processing (opening/closing/min-cluster/inflation).
    map_edits: manual brush edits (free/occ cell sets) applied on a matching grid.
    """
    pkg = Path(package_dir)
    nav = pkg / "nav"
    loc = pkg / "localization"
    loc.mkdir(parents=True, exist_ok=True)

    layers = build_layers(
        points,
        ground_mask,
        resolution=resolution,
        margin=margin,
        obstacle_min_height=obstacle_min_height,
        vision_fill=vision_fill,
        trajectory=trajectory,
        map_opts=map_opts,
    )

    if map_edits is not None:
        same_grid = (
            map_edits["w"] == layers["width"]
            and map_edits["h"] == layers["height"]
            and abs(map_edits["res"] - layers["resolution"]) < 1e-9
            and abs(map_edits["ox"] - layers["origin"][0]) < 1e-6
            and abs(map_edits["oy"] - layers["origin"][1]) < 1e-6
        )
        if same_grid:
            occ = layers["occupancy"].copy()
            flat = occ.reshape(-1)
            flat[map_edits["free"]] = 254
            flat[map_edits["occ"]] = 0
            layers["occupancy"] = occ
            layers["map_edits_applied"] = int(map_edits["free"].sum() + map_edits["occ"].sum())
    nav_info = write_nav_map(nav, layers)

    # localization map keeps full cleaned geometry (ground included: needed by BBS/GICP)
    write_pcd(loc / "map.pcd", points)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "map_id": map_id,
        "map_version": map_version,
        "frame_id": "map",
        "assets": {
            "navigation_map": "nav/map.yaml",
            "localization_map": "localization/map.pcd",
            "elevation": "nav/elevation.pgm",
            "slope": "nav/slope.pgm",
            "obstacle": "nav/obstacle.pgm",
            "preview": "nav/preview.png",
        },
    }
    _dump_metadata(pkg / "metadata.yaml", metadata)
    manifest = _write_manifest(pkg, metadata, stage="draft")
    return {
        "package_dir": str(pkg),
        "layers": layers,
        "nav": nav_info,
        "metadata": metadata,
        "manifest": manifest,
    }


def load_metadata(package_dir) -> dict:
    return yaml.safe_load(Path(package_dir, "metadata.yaml").read_text(encoding="utf-8"))


def _dump_metadata(path, metadata: dict) -> None:
    path.write_text(yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8")


def register_relocalization_assets(package_dir, generator_note: str) -> dict:
    """Register the BBS asset directory in metadata.yaml (post-BBS write-back)."""
    pkg = Path(package_dir)
    metadata = load_metadata(pkg)
    metadata.setdefault("assets", {})["relocalization_assets"] = "relocalization_assets"
    metadata["relocalization_generator"] = generator_note
    metadata["relocalization_generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _dump_metadata(pkg / "metadata.yaml", metadata)
    return metadata


def _write_manifest(pkg: Path, metadata: dict, stage: str) -> dict:
    files = {}
    for asset, rel in metadata["assets"].items():
        p = pkg / rel
        if p.is_file():
            files[str(rel)] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        elif p.is_dir():
            entries = sorted(
                str(e.relative_to(pkg)) for e in p.rglob("*") if e.is_file()
            )
            files[str(rel)] = {"files": len(entries)}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "map_id": metadata["map_id"],
        "map_version": metadata["map_version"],
        "stage": stage,
        "manifest_generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": files,
    }
    (pkg / "export_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return manifest
