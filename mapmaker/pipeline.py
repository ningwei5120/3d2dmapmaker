"""End-to-end pipeline: load -> denoise -> masks -> transform -> ground -> export -> BBS -> validate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from . import bbs, cloud
from .ground import segment_ground
from .package import export_draft_package
from .pcd_io import read_pcd
from .validate import validate_map_package


@dataclass
class ProcessConfig:
    map_id: str
    map_version: str
    resolution: float = 0.10
    margin: float = 2.0
    voxel: float = 0.05
    denoise: bool = True
    sor_k: int = 16
    sor_std: float = 1.0
    ground_cell: float = 1.0
    ground_thickness: float = 0.20
    obstacle_min_height: float = 0.15
    delete_masks: List[dict] = field(default_factory=list)
    origin_xy: Optional[Tuple[float, float]] = None
    origin_z: float = 0.0
    yaw_deg: float = 0.0
    vision_fill: str = "interior"
    trajectory_path: Optional[str] = None
    ground_mode: str = "plane"  # "plane" | "terrain" | "csf" (cloth simulation, slopes)
    terrain_cell: float = 2.0
    csf_cloth_resolution: float = 0.5
    csf_rigidness: int = 2
    csf_threshold: float = 0.5
    max_rel_z: Optional[float] = None  # cut points above this height over local terrain (top occluders)
    top_cut_method: str = "height"  # "height" (threshold) or "suspend" (support analysis)
    top_min_height: float = 1.5
    top_support_radius: float = 0.6
    top_support_depth: float = 2.0
    top_min_support: int = 30
    canopy_remove: bool = False  # cluster trees, split trunks/canopy, delete canopy
    canopy_voxel: float = 0.35
    canopy_split: float = 2.5
    canopy_method: str = "combined"  # valley | width | combined
    z_min: Optional[float] = None  # world-Z clipping for 2D projection
    z_max: Optional[float] = None
    map_opening: int = 0  # occupancy post-processing: opening cells
    map_closing: int = 0
    map_min_cluster: int = 0
    inflation_m: float = 0.0
    run_bbs: bool = True
    run_compare: bool = True
    decimate_for_pgm: float = 0.0  # 0 = disabled; >0 decimates before layer build


def run_pipeline(input_pcd, out_dir, config: ProcessConfig) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    def stage(name: str, **kw) -> None:
        entry = {"stage": name, "at": time.strftime("%H:%M:%S"), **kw}
        log.append(entry)

    points, _ = read_pcd(input_pcd)
    stage("load", points=int(len(points)), source=str(input_pcd))

    if config.denoise and len(points) > 10:
        keep = cloud.statistical_outlier_mask(points, k=config.sor_k, std_ratio=config.sor_std)
        removed = int((~keep).sum())
        points = points[keep]
        stage("denoise", removed=removed, remaining=int(len(points)))

    if config.voxel > 0 and len(points) > 100:
        points, _ = cloud.voxel_downsample(points, config.voxel)
        stage("downsample", voxel=config.voxel, remaining=int(len(points)))

    if config.delete_masks:
        keep = cloud.apply_delete_masks(points, config.delete_masks)
        removed = int((~keep).sum())
        points = points[keep]
        stage("manual_delete", removed=removed, remaining=int(len(points)))

    if config.origin_xy is not None or abs(config.yaw_deg) > 1e-9:
        R, t = cloud.correction_transform(
            config.origin_xy or (0.0, 0.0), config.yaw_deg, origin_z=config.origin_z
        )
        points = cloud.apply_transform(points, R, t)
        stage("origin_correction", origin=list(config.origin_xy or (0.0, 0.0)), yaw_deg=config.yaw_deg)

    ground_mask = segment_ground(
        points, cell=config.ground_cell, thickness=config.ground_thickness
    )
    if config.ground_mode == "terrain":
        from .ground import segment_ground_terrain

        ground_mask = segment_ground_terrain(
            points, cell=config.terrain_cell, thickness=max(config.ground_thickness, 0.3)
        )
    elif config.ground_mode == "csf":
        from .ground import segment_ground_csf

        ground_mask = segment_ground_csf(
            points,
            cloth_resolution=config.csf_cloth_resolution,
            rigidness=config.csf_rigidness,
            threshold=config.csf_threshold,
        )
    ratio = float(np.count_nonzero(ground_mask)) / max(1, len(points))
    stage("ground_segmentation", mode=config.ground_mode, ground_ratio=round(ratio, 4))

    if config.canopy_remove:
        from .canopy import separate_canopy

        canopy_result = separate_canopy(
            points, ground_mask, cluster_voxel=config.canopy_voxel, default_split=config.canopy_split
        )
        keep = ~canopy_result["canopy_mask"]
        removed = int(canopy_result["canopy_mask"].sum())
        points = points[keep]
        ground_mask = ground_mask[keep]
        stage(
            "canopy_remove",
            clusters=canopy_result["stats"]["clusters"],
            removed=removed,
            trunks_kept=canopy_result["stats"]["trunk_points"],
        )

    if config.max_rel_z is not None or config.top_cut_method == "suspend":
        from .topcut import top_cut as _top_cut

        keep, cut_stats = _top_cut(
            points,
            ground_mask,
            method=config.top_cut_method,
            max_rel_z=config.max_rel_z,
            terrain_cell=config.terrain_cell,
            min_height=config.top_min_height,
            support_radius=config.top_support_radius,
            support_depth=config.top_support_depth,
            min_support=config.top_min_support,
        )
        removed = int((~keep).sum())
        points = points[keep]
        ground_mask = ground_mask[keep]
        stage("top_cut", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in cut_stats.items()})

    if config.z_min is not None or config.z_max is not None:
        zmask = np.ones(len(points), dtype=bool)
        if config.z_min is not None:
            zmask &= points[:, 2] >= float(config.z_min)
        if config.z_max is not None:
            zmask &= points[:, 2] <= float(config.z_max)
        points = points[zmask]
        ground_mask = ground_mask[zmask]
        stage("z_clip", z_min=config.z_min, z_max=config.z_max,
              excluded=int((~zmask).sum()), remaining=int(len(points)))

    obstacles = points[~ground_mask]
    obstacles_path = None
    if len(obstacles):
        from .pcd_io import write_pcd

        obstacles_path = out_dir / "obstacles.pcd"
        write_pcd(obstacles_path, obstacles)
        stage("obstacles_export", points=int(len(obstacles)), path=str(obstacles_path))

    trajectory = None
    if config.vision_fill == "rays":
        if not config.trajectory_path:
            raise ValueError("vision_fill='rays' 需要 --trajectory 轨迹文件 (x y [yaw] 每行)")
        from .visibility import load_trajectory

        trajectory = load_trajectory(config.trajectory_path)
        if (
            config.origin_xy is not None
            or abs(config.yaw_deg) > 1e-9
            or abs(config.origin_z) > 1e-9
        ):
            from .cloud import correction_transform

            R, t = correction_transform(
                config.origin_xy or (0.0, 0.0), config.yaw_deg, origin_z=config.origin_z
            )
            xyz = trajectory[:, :3] @ R.T + t
            trajectory = np.column_stack(
                [xyz[:, 0], xyz[:, 1], trajectory[:, 2] - np.deg2rad(config.yaw_deg)]
            )
        stage("trajectory", poses=int(len(trajectory)), source=config.trajectory_path)

    export = export_draft_package(
        out_dir,
        points,
        ground_mask,
        map_id=config.map_id,
        map_version=config.map_version,
        resolution=config.resolution,
        margin=config.margin,
        obstacle_min_height=config.obstacle_min_height,
        vision_fill=config.vision_fill,
        trajectory=trajectory,
        map_opts={
            "opening_cells": config.map_opening,
            "closing_cells": config.map_closing,
            "min_cluster_cells": config.map_min_cluster,
            "inflation_m": config.inflation_m,
        },
    )
    layers = export["layers"]
    stage(
        "export_draft",
        grid=f"{layers['width']}x{layers['height']}",
        origin=[round(v, 3) for v in layers["origin"]],
        resolution=layers["resolution"],
        vision_fill=layers["vision_fill"],
    )

    bbs_summary = None
    if config.run_bbs:
        bbs_summary = bbs.add_relocalization_assets(out_dir)
        stage(
            "bbs_pipeline",
            blocks=bbs_summary["blocks"],
            keyframes=bbs_summary["keyframes"],
            downsampled_points=bbs_summary["downsampled_points"],
        )

    report = validate_map_package(out_dir)
    stage("validate", result=report["result"])

    comparison = None
    if config.run_compare:
        from .compare import compare_package_validation

        comparison = compare_package_validation(out_dir)
        stage(
            "dual_compare",
            conclusion=comparison["conclusion"],
            agree=comparison["agree"],
            mismatches=comparison["mismatches"],
        )

    params_rel = None
    try:
        import dataclasses

        import yaml

        from . import __version__

        params = {
            "schema_version": 1,
            "generator": f"3d2dmapmaker {__version__}",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": "batch_pipeline",
            "config": dataclasses.asdict(config),
            "constants": {
                "free_thresh": 0.196,
                "occupied_thresh": 0.65,
                "unknown_pgm_value": 205,
                "bbs_min_level_m": 0.5,
                "bbs_levels": 5,
            },
            "stages": log,
        }
        params_rel = "processing_parameters.yaml"
        (out_dir / params_rel).write_text(
            yaml.safe_dump(params, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        stage("parameters_recorded", path=params_rel)
    except Exception:  # noqa: BLE001 - record must never break the pipeline
        params_rel = None

    return {
        "package_dir": str(out_dir),
        "result": report["result"],
        "report": report,
        "comparison": comparison,
        "stages": log,
        "bbs": bbs_summary,
        "ground_ratio": ratio,
        "grid": (layers["width"], layers["height"]),
        "origin": layers["origin"],
        "resolution": layers["resolution"],
        "obstacles": str(obstacles_path) if obstacles_path else None,
        "parameters": params_rel,
    }
