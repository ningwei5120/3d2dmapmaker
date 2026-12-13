"""Interactive editing session (CloudCompare-style workflow) for the web UI.

Each session owns one working cloud and applies pipeline steps on demand:
denoise -> ground -> manual delete -> origin correction -> export.
Every mutating step is snapshotted so the UI can undo.

The batch CLI keeps using pipeline.run_pipeline; both paths share the same
processing primitives and produce identical map packages.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import bbs, cloud
from .ground import segment_ground
from .package import export_draft_package
from .pcd_io import read_pcd, write_pcd
from .scene import synthetic_scan
from .validate import validate_map_package

PREVIEW_VOXEL = 0.08
PREVIEW_MAX = 200_000
UNDO_LIMIT = 12


@dataclass
class Session:
    sid: str
    workdir: Path
    name: str
    points: np.ndarray
    points_total: int
    ground_mask: Optional[np.ndarray] = None
    canopy_mask: Optional[np.ndarray] = None
    corrections: list = field(default_factory=list)
    history: list = field(default_factory=list)
    undo_stack: list = field(default_factory=list)
    export_result: Optional[dict] = None
    map_edits: Optional[dict] = None
    top_cut_removed: int = 0
    _last_grid: Optional[dict] = None
    _preview: Optional[tuple] = None

    # -- helpers ---------------------------------------------------------
    def _log(self, op: str, **detail) -> None:
        self.history.append({"op": op, "at": time.strftime("%H:%M:%S"), **detail})

    def _snapshot(self) -> None:
        self.undo_stack.append(
            (
                self.points.copy(),
                None if self.ground_mask is None else self.ground_mask.copy(),
                None if self.canopy_mask is None else self.canopy_mask.copy(),
                len(self.history),
                list(self.corrections),
            )
        )
        if len(self.undo_stack) > UNDO_LIMIT:
            self.undo_stack.pop(0)

    def _invalidate(self) -> None:
        self._preview = None
        self.export_result = None

    def _slice_masks(self, keep: np.ndarray) -> None:
        if self.ground_mask is not None:
            self.ground_mask = self.ground_mask[keep]
        if self.canopy_mask is not None:
            self.canopy_mask = self.canopy_mask[keep]

    # -- operations ------------------------------------------------------
    def denoise(self, k: int = 16, std_ratio: float = 1.0) -> int:
        self._snapshot()
        keep = cloud.statistical_outlier_mask(self.points, k=k, std_ratio=std_ratio)
        removed = int((~keep).sum())
        self.points = self.points[keep]
        self._slice_masks(keep)
        self._log("denoise", k=int(k), std_ratio=float(std_ratio), removed=removed)
        self._invalidate()
        return removed

    def ground(self, cell: float = 1.0, thickness: float = 0.20, mode: str = "plane") -> int:
        self._snapshot()
        if mode == "terrain":
            from .ground import segment_ground_terrain

            self.ground_mask = segment_ground_terrain(
                self.points, cell=max(cell, 1.0), thickness=max(thickness, 0.3)
            )
        else:
            self.ground_mask = segment_ground(self.points, cell=cell, thickness=thickness)
        self.canopy_mask = None  # terrain changed: old canopy labels are stale
        g = int(self.ground_mask.sum())
        self._log(
            "ground",
            mode=mode,
            cell=float(cell),
            thickness=float(thickness),
            ground=g,
            non_ground=int(len(self.points) - g),
        )
        self._invalidate()
        return g

    def top_cut(
        self,
        max_rel_z: float | None = 2.5,
        terrain_cell: float = 2.0,
        method: str = "height",
        min_height: float = 1.5,
        support_radius: float = 0.6,
        support_depth: float = 2.0,
        min_support: int = 30,
    ) -> dict:
        """Top-occluder removal.

        method='height' : cut everything above `max_rel_z` over local terrain.
        method='suspend': geometric support analysis — delete high points that
                          hang without a populated column below them (crowns,
                          eaves), keep tall supported trunks/pillars.
        """
        from .topcut import top_cut as _top_cut

        if self.ground_mask is None:
            raise ValueError("请先执行地面分离，再做顶部裁切")
        self._snapshot()
        keep, stats = _top_cut(
            self.points,
            self.ground_mask,
            method=method,
            max_rel_z=max_rel_z,
            terrain_cell=terrain_cell,
            min_height=min_height,
            support_radius=support_radius,
            support_depth=support_depth,
            min_support=min_support,
        )
        removed = int((~keep).sum())
        self.points = self.points[keep]
        self._slice_masks(keep)
        self.top_cut_removed += removed
        self._log("top_cut", method=method, terrain_cell=float(terrain_cell),
                  removed=removed, **{k: v for k, v in stats.items() if k not in ("method", "removed")})
        self._invalidate()
        return {"removed": removed, **stats}

    def delete_preview(self, masks: list) -> dict:
        """Dry-run: how many points would be deleted, without mutating anything."""
        if not masks:
            return {"would_remove": 0, "would_remain": int(len(self.points))}
        keep = cloud.apply_delete_masks(self.points, masks)
        removed = int(np.count_nonzero(~keep))
        return {"would_remove": removed, "would_remain": int(len(self.points) - removed)}

    def delete(self, masks: list) -> int:
        if not masks:
            return 0
        self._snapshot()
        keep = cloud.apply_delete_masks(self.points, masks)
        removed = int((~keep).sum())
        self.points = self.points[keep]
        self._slice_masks(keep)
        self._log("delete", masks=len(masks), removed=removed)
        self._invalidate()
        return removed

    def origin_matrix(self, x: float, y: float, z: float, yaw_deg: float,
                      roll_deg: float = 0.0, pitch_deg: float = 0.0) -> dict:
        """The exact transform session.origin() would apply, for UI previews.

        Returns a THREE.js column-major 4x4 (p' = M p) built by the same code
        path as the commit — preview and commit cannot diverge.
        """
        from .cloud import correction_matrix_column_major

        return {
            "matrix": correction_matrix_column_major(
                (x, y), yaw_deg, roll_deg, pitch_deg, origin_z=z
            )
        }

    def origin(self, x: float, y: float, yaw_deg: float,
               roll_deg: float = 0.0, pitch_deg: float = 0.0, z: float = 0.0) -> None:
        self._snapshot()
        R, t = cloud.correction_transform((x, y), yaw_deg, roll_deg, pitch_deg, origin_z=z)
        self.points = cloud.apply_transform(self.points, R, t)
        self.corrections.append({
            "x": float(x), "y": float(y), "z": float(z),
            "yaw_deg": float(yaw_deg), "roll_deg": float(roll_deg), "pitch_deg": float(pitch_deg),
        })
        self._log("origin", x=float(x), y=float(y), z=float(z), yaw_deg=float(yaw_deg),
                  roll_deg=float(roll_deg), pitch_deg=float(pitch_deg))
        self._invalidate()

    def pca_suggest(self) -> dict:
        from .align import pca_suggest

        return pca_suggest(self.points, self.ground_mask)

    def canopy_remove(
        self,
        cluster_voxel: float = 0.35,
        default_split: float = 2.5,
        min_cluster_points: int = 30,
    ) -> dict:
        """Separate trees into trunk/canopy and delete the canopy points."""
        from .canopy import separate_canopy

        if self.ground_mask is None:
            raise ValueError("请先执行地面分离，再做冠层分离")
        self._snapshot()
        result = separate_canopy(
            self.points,
            self.ground_mask,
            cluster_voxel=cluster_voxel,
            default_split=default_split,
            min_cluster_points=min_cluster_points,
        )
        canopy_mask = result["canopy_mask"]
        keep = ~canopy_mask
        removed = int(canopy_mask.sum())
        self.points = self.points[keep]
        self.ground_mask = self.ground_mask[keep]
        stats = result["stats"]
        self._log(
            "canopy_remove",
            cluster_voxel=float(cluster_voxel),
            default_split=float(default_split),
            clusters=stats["clusters"],
            canopy_removed=removed,
            trunks_kept=stats["trunk_points"],
        )
        self._invalidate()
        return {"removed": removed, "clusters": stats["clusters"], "trunks_kept": stats["trunk_points"]}

    def canopy_remove(
        self,
        cluster_voxel: float = 0.35,
        default_split: float = 2.5,
        min_cluster_points: int = 30,
        action: str = "mark",
        method: str = "combined",
        bin_m: float = 0.25,
        search_lo: float = 0.8,
        search_hi: float = 3.5,
        min_radius: float = 0.8,
        growth: float = 2.5,
    ) -> dict:
        """Separate trees into trunk/canopy. action='mark' tags the canopy layer
        (kept in the cloud for the layer tree); action='remove' also deletes it.
        method='valley'|'width'|'combined'; bin_m/search_lo/search_hi tune the
        valley detector; min_radius/growth tune the crown-width detector."""
        from .canopy import separate_canopy

        if self.ground_mask is None:
            raise ValueError("请先执行地面分离，再做冠层分离")
        self._snapshot()
        result = separate_canopy(
            self.points,
            self.ground_mask,
            cluster_voxel=cluster_voxel,
            default_split=default_split,
            min_cluster_points=min_cluster_points,
            method=method,
            bin_m=bin_m,
            search_lo=search_lo,
            search_hi=search_hi,
            min_radius=min_radius,
            growth=growth,
        )
        canopy_mask = result["canopy_mask"]
        stats = result["stats"]
        self.canopy_mask = canopy_mask
        removed = 0
        if action == "remove":
            keep = ~canopy_mask
            removed = int(canopy_mask.sum())
            self.points = self.points[keep]
            self._slice_masks(keep)
            self.canopy_mask = None
        self._log(
            "canopy_" + ("remove" if action == "remove" else "mark"),
            method=method,
            cluster_voxel=float(cluster_voxel),
            default_split=float(default_split),
            clusters=stats["clusters"],
            canopy=removed if action == "remove" else int(canopy_mask.sum()),
            trunks_kept=stats["trunk_points"],
        )
        self._invalidate()
        return {
            "removed": removed,
            "marked": 0 if action == "remove" else int(canopy_mask.sum()),
            "clusters": stats["clusters"],
            "trunks_kept": stats["trunk_points"],
        }

    def map_preview(
        self,
        resolution: float = 0.10,
        vision_fill: str = "interior",
        obstacle_min_height: float = 0.15,
        z_min: float | None = None,
        z_max: float | None = None,
        map_opts: dict | None = None,
    ) -> dict:
        """Fast 2D map preview with the current edits (no package, no BBS).

        z_min / z_max clip the points that participate in the 2D projection
        (world Z); None = no limit. map_opts applies occupancy post-processing
        (opening/closing/min-cluster/inflation). Renders exactly like export.
        """
        import time as _time

        from .navmap import _preview_image
        from .png import write_png
        from .projection import OCCUPIED, UNKNOWN, build_layers

        pts_out = self.points
        gm_out = self.ground_mask
        if gm_out is None:
            from .ground import segment_ground

            gm_out = segment_ground(self.points, cell=1.0, thickness=0.20)
        if self.canopy_mask is not None and self.canopy_mask.any():
            keep = ~self.canopy_mask
            pts_out = self.points[keep]
            gm_out = gm_out[keep]
        if z_min is not None or z_max is not None:
            zmask = np.ones(len(pts_out), dtype=bool)
            if z_min is not None:
                zmask &= pts_out[:, 2] >= float(z_min)
            if z_max is not None:
                zmask &= pts_out[:, 2] <= float(z_max)
            pts_out = pts_out[zmask]
            gm_out = gm_out[zmask]
        layers = build_layers(
            pts_out,
            gm_out,
            resolution=resolution,
            vision_fill=vision_fill,
            obstacle_min_height=obstacle_min_height,
            map_opts=map_opts,
        )
        self._last_grid = self._edit_grid_of(layers)
        occ = self._apply_edits(layers["occupancy"], self._last_grid)
        total = occ.size
        preview_scale = max(1, int(np.ceil(max(occ.shape) / 640)))
        stats = {
            "grid": f"{layers['width']}x{layers['height']}",
            "origin": [round(v, 2) for v in layers["origin"]],
            "resolution": layers["resolution"],
            "free_pct": round(float((occ == 254).sum()) / total * 100, 1),
            "occupied_pct": round(float((occ == OCCUPIED).sum()) / total * 100, 1),
            "unknown_pct": round(float((occ == UNKNOWN).sum()) / total * 100, 1),
            "ground_ratio": round(layers["ground_ratio"], 3),
            "vision_fill": layers["vision_fill"],
            "map_optimize": layers.get("map_optimize"),
            "edit_cells": self._edit_count(),
            "preview_scale": preview_scale,
            "points": int(len(pts_out)),
        }
        fname = f"map_preview-{int(_time.time() * 1000)}.png"
        write_png(
            self.workdir / fname,
            _preview_image(occ, layers["origin"], layers["resolution"]),
        )
        return {"preview_file": fname, "stats": stats}

    def delete_class(self, cls: str) -> int:
        """Delete one whole class: 'ground', 'non_ground' or 'canopy'."""
        if cls == "canopy":
            if self.canopy_mask is None or not self.canopy_mask.any():
                raise ValueError("还没有标记冠层，请先执行冠层分离")
            self._snapshot()
            keep = ~self.canopy_mask
            removed = int(self.canopy_mask.sum())
            self.points = self.points[keep]
            self._slice_masks(keep)
            self.canopy_mask = None
            self._log("delete_class", cls=cls, removed=removed)
            self._invalidate()
            return removed
        if self.ground_mask is None:
            raise ValueError("请先执行地面分离")
        if cls not in ("ground", "non_ground"):
            raise ValueError("cls 必须是 ground / non_ground / canopy")
        self._snapshot()
        keep = ~self.ground_mask if cls == "ground" else self.ground_mask
        removed = int(np.count_nonzero(~keep))
        self.points = self.points[keep]
        self._slice_masks(keep)
        self._log("delete_class", cls=cls, removed=removed)
        self._invalidate()
        return removed

    # -- clustering & cluster delete -------------------------------------
    def _cluster_mask(self, point, radius: float = 0.5, min_points: int = 20) -> np.ndarray:
        """Voxel-connected cluster around the picked world point.

        Uses 26-connected voxel labeling (same engine as canopy separation):
        fast on full scenes, and physically clusters a tree/object rather than
        leaking through single-point bridges.
        """
        from .canopy import _voxel_labels

        if len(self.points) == 0:
            raise ValueError("点云为空")
        from scipy.spatial import cKDTree  # type: ignore

        voxel = max(float(radius) / 2.0, 0.05)
        labels = _voxel_labels(self.points, voxel)
        seed = int(cKDTree(self.points).query(np.asarray(point, dtype=np.float64))[1])
        mask = labels == labels[seed]
        if int(mask.sum()) < int(min_points):
            raise ValueError(f"该处聚类只有 {int(mask.sum())} 点（小于 {min_points}），未选中")
        return mask

    def cluster_preview(self, point, radius: float = 0.5, min_points: int = 20) -> dict:
        mask = self._cluster_mask(point, radius, min_points)
        sel = self.points[mask]
        return {
            "would_remove": int(len(sel)),
            "would_remain": int(len(self.points) - len(sel)),
            "bbox": [round(float(v), 2) for v in (*sel.min(axis=0), *sel.max(axis=0))],
            "centroid": [round(float(v), 2) for v in sel.mean(axis=0)],
            "radius": float(radius),
        }

    def cluster_delete(self, point, radius: float = 0.5, min_points: int = 20) -> int:
        mask = self._cluster_mask(point, radius, min_points)
        self._snapshot()
        keep = ~mask
        removed = int(mask.sum())
        self.points = self.points[keep]
        self._slice_masks(keep)
        self._log("cluster_delete", removed=removed, radius=float(radius))
        self._invalidate()
        return removed

    # -- 2D map edit layer ----------------------------------------------
    def _edit_grid_of(self, layers: dict) -> dict:
        return {
            "w": int(layers["width"]),
            "h": int(layers["height"]),
            "ox": float(layers["origin"][0]),
            "oy": float(layers["origin"][1]),
            "res": float(layers["resolution"]),
        }

    def _edit_count(self) -> dict:
        e = self.map_edits
        if not e:
            return {"free": 0, "occ": 0}
        return {"free": int(e["free"].sum()), "occ": int(e["occ"].sum())}

    def _apply_edits(self, occ: np.ndarray, grid: dict) -> np.ndarray:
        e = self.map_edits
        if not e:
            return occ
        same = (
            e["w"] == grid["w"] and e["h"] == grid["h"]
            and abs(e["res"] - grid["res"]) < 1e-9
            and abs(e["ox"] - grid["ox"]) < 1e-6 and abs(e["oy"] - grid["oy"]) < 1e-6
        )
        if not same:
            self.map_edits = None
            return occ
        out = occ.copy()
        flat = out.reshape(-1)
        flat[e["free"]] = 254
        flat[e["occ"]] = 0
        return out

    def map_edit(self, op: str, cells=None, line=None, width: int = 1) -> dict:
        """Brush editing on the last preview grid.

        op: 'erase' (free), 'paint' (occupied), 'line' (wall: two cell coords,
        width in cells), 'reset'.
        """
        if self._last_grid is None:
            raise ValueError("请先点一次「预览 2D 地图」再编辑")
        g = self._last_grid
        n = g["w"] * g["h"]
        if op == "reset":
            self.map_edits = None
            return {"reset": True, **self._edit_count()}
        if self.map_edits is None:
            self.map_edits = {
                "w": g["w"], "h": g["h"], "ox": g["ox"], "oy": g["oy"], "res": g["res"],
                "free": np.zeros(n, dtype=bool),
                "occ": np.zeros(n, dtype=bool),
            }
        e = self.map_edits
        if (e["w"], e["h"]) != (g["w"], g["h"]):
            raise ValueError("预览网格已变化，请重新预览后再编辑")

        def idx_of(c, r):
            return int(np.clip(r, 0, g["h"] - 1)) * g["w"] + int(np.clip(c, 0, g["w"] - 1))

        target_cells = []
        if cells:
            for cell in cells:
                target_cells.append(int(np.clip(cell, 0, n - 1)))
        if op == "line" and line:
            (c0, r0), (c1, r1) = line
            dc, dr = abs(c1 - c0), abs(r1 - r0)
            steps = max(dc, dr, 1)
            half = max(0, int(width) // 2)
            for s in range(steps + 1):
                c = int(round(c0 + (c1 - c0) * s / steps))
                r = int(round(r0 + (r1 - r0) * s / steps))
                for du in range(-half, half + 1):
                    for dv in range(-half, half + 1):
                        target_cells.append(idx_of(c + du, r + dv))
        if not target_cells:
            raise ValueError("没有要编辑的格子")
        arr = np.asarray(target_cells, dtype=np.int64)
        if op == "erase":
            e["free"][arr] = True
            e["occ"][arr] = False
        elif op in ("paint", "line"):
            e["occ"][arr] = True
            e["free"][arr] = False
        else:
            raise ValueError(f"unknown map edit op: {op}")
        self._log("map_edit", edit=op, cells=int(len(arr)), **self._edit_count())
        return {"op": op, "edited": int(len(arr)), **self._edit_count()}

    # -- 3D point-cloud export ------------------------------------------
    def export_points(self, path: str | None = None) -> dict:
        """Write the current edited cloud as a PCD to a user-chosen path."""
        from .pcd_io import write_pcd

        default_name = f"{self.sid}-points.pcd"
        if not path:
            p = Path.home() / "3d2dmapmaker_exports" / default_name
        else:
            p = Path(path).expanduser()
            if p.is_dir():
                p = p / default_name
            elif p.suffix == "":
                p = p.with_suffix(".pcd")
            elif p.suffix.lower() != ".pcd":
                raise ValueError("仅支持 .pcd 格式")
        p.parent.mkdir(parents=True, exist_ok=True)
        write_pcd(p, self.points)
        self._log("export_points", path=str(p), points=int(len(self.points)))
        return {"path": str(p), "points": int(len(self.points))}

    def undo(self) -> None:
        if not self.undo_stack:
            raise ValueError("没有可撤销的操作")
        pts, gm, cm, hlen, corr = self.undo_stack.pop()
        self.points, self.ground_mask, self.canopy_mask, self.corrections = pts, gm, cm, corr
        self.history = self.history[:hlen]
        self._invalidate()

    def export(
        self,
        map_id: str,
        map_version: str,
        resolution: float = 0.10,
        vision_fill: str = "interior",
        run_bbs: bool = True,
        obstacle_min_height: float = 0.15,
        z_min: float | None = None,
        z_max: float | None = None,
        map_opts: dict | None = None,
    ) -> dict:
        if self.ground_mask is None:
            self._snapshot()
            self.ground_mask = segment_ground(self.points, cell=1.0, thickness=0.20)
            self._log("ground_auto", ground=int(self.ground_mask.sum()))
        pkg = self.workdir / f"map_package-{int(time.time())}"
        pts_out = self.points
        gm_out = self.ground_mask
        canopy_excluded = 0
        if self.canopy_mask is not None and self.canopy_mask.any():
            keep = ~self.canopy_mask
            canopy_excluded = int(self.canopy_mask.sum())
            pts_out = self.points[keep]
            gm_out = self.ground_mask[keep]
            self._log("canopy_excluded", points=canopy_excluded)
        z_range_excluded = 0
        if z_min is not None or z_max is not None:
            zmask = np.ones(len(pts_out), dtype=bool)
            if z_min is not None:
                zmask &= pts_out[:, 2] >= float(z_min)
            if z_max is not None:
                zmask &= pts_out[:, 2] <= float(z_max)
            z_range_excluded = int((~zmask).sum())
            pts_out = pts_out[zmask]
            gm_out = gm_out[zmask]
            self._log("z_clip", z_min=z_min, z_max=z_max, excluded=z_range_excluded)
        export_draft_package(
            pkg,
            pts_out,
            gm_out,
            map_id=map_id,
            map_version=map_version,
            resolution=resolution,
            vision_fill=vision_fill,
            obstacle_min_height=obstacle_min_height,
            map_opts=map_opts,
            map_edits=self.map_edits,
        )
        if map_opts:
            self._log("map_optimize", **{k: v for k, v in (map_opts or {}).items() if v})

        # navigable point cloud = non-ground, non-canopy obstacles (trunks / pillars / walls)
        obstacles = pts_out[~gm_out]
        obstacles_rel = None
        if len(obstacles):
            from .pcd_io import write_pcd

            obstacles_rel = "obstacles.pcd"
            write_pcd(pkg / obstacles_rel, obstacles)
            self._log("obstacles_export", points=int(len(obstacles)), path=obstacles_rel)

        params_rel = self._write_parameters(pkg, map_id, map_version, resolution, vision_fill, run_bbs)

        summary = bbs.add_relocalization_assets(pkg) if run_bbs else None
        quality = None
        if run_bbs:
            try:
                from .bbs_quality import evaluate_bbs_quality

                quality = evaluate_bbs_quality(pkg)
            except Exception as exc:  # noqa: BLE001 - quality must never break export
                quality = {"grade": None, "score": None, "error": str(exc), "metrics": {}}
        report = validate_map_package(pkg)
        comparison = None
        try:
            from .compare import compare_package_validation

            comparison = compare_package_validation(pkg)
        except Exception as exc:  # noqa: BLE001 - comparison must never break export
            comparison = {"conclusion": "ERROR", "ros2_error": str(exc), "items": [], "agree": 0, "mismatches": 0}
        rel = str(pkg.relative_to(self.workdir))
        self.export_result = {
            "result": report["result"],
            "report": report,
            "package_rel": rel,
            "bbs": summary,
            "bbs_quality": quality,
            "comparison": comparison,
            "obstacles": obstacles_rel,
            "parameters": params_rel,
        }
        self._log(
            "export",
            result=report["result"],
            compare=(comparison or {}).get("conclusion", ""),
            resolution=float(resolution),
            vision_fill=vision_fill,
            run_bbs=bool(run_bbs),
            package=rel,
        )
        return self.export_result

    def _write_parameters(self, pkg: Path, map_id: str, map_version: str,
                          resolution: float, vision_fill: str, run_bbs: bool) -> str:
        """Record every method and parameter used in this session, alongside the package."""
        import yaml

        from . import __version__

        params = {
            "schema_version": 1,
            "generator": f"3d2dmapmaker {__version__}",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "map_id": map_id,
            "map_version": map_version,
            "source": {
                "name": self.name,
                "points_total": self.points_total,
            },
            "current": {
                "points": int(len(self.points)),
                "ground_points": int(self.ground_mask.sum()) if self.ground_mask is not None else None,
                "obstacle_points": int((~self.ground_mask).sum()) if self.ground_mask is not None else None,
            },
            "steps": self.history,
            "export": {
                "resolution_m": float(resolution),
                "vision_fill": vision_fill,
                "run_bbs": bool(run_bbs),
            },
            "constants": {
                "free_thresh": 0.196,
                "occupied_thresh": 0.65,
                "unknown_pgm_value": 205,
                "obstacle_min_height_m": 0.15,
                "preview_voxel_m": PREVIEW_VOXEL,
                "bbs_min_level_m": 0.5,
                "bbs_levels": 5,
            },
        }
        (pkg / "processing_parameters.yaml").write_text(
            yaml.safe_dump(params, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        return "processing_parameters.yaml"

    def bbs_rebuild(
        self,
        package_rel: str | None = None,
        tile_size: float = 20.0,
        tile_stride: float = 10.0,
        block_size: float = 40.0,
        rings: int = 20,
        sectors: int = 60,
        max_radius: float = 20.0,
    ) -> dict:
        """Re-run the post-map BBS asset pipeline on an exported package."""
        from .bbs import add_relocalization_assets
        from .compare import compare_package_validation
        from .validate import validate_map_package

        if package_rel is None:
            if self.export_result is None:
                raise ValueError("还没有导出地图包，请先导出再生成 BBS 资产")
            package_rel = self.export_result["package_rel"]
        pkg = self.workdir / package_rel
        if not (pkg / "metadata.yaml").is_file():
            raise ValueError(f"找不到地图包: {package_rel}")

        summary = add_relocalization_assets(
            pkg,
            tile_size=tile_size,
            tile_stride=tile_stride,
            block_size=block_size,
            rings=rings,
            sectors=sectors,
            max_radius=max_radius,
        )
        report = validate_map_package(pkg)
        quality = None
        try:
            from .bbs_quality import evaluate_bbs_quality

            quality = evaluate_bbs_quality(pkg)
        except Exception as exc:  # noqa: BLE001 - quality must never break rebuild
            quality = {"grade": None, "score": None, "error": str(exc), "metrics": {}}
        comparison = None
        try:
            comparison = compare_package_validation(pkg)
        except Exception as exc:  # noqa: BLE001 - comparison must never break rebuild
            comparison = {"conclusion": "ERROR", "ros2_error": str(exc), "items": [], "agree": 0, "mismatches": 0}
        self.export_result = {
            "result": report["result"],
            "report": report,
            "package_rel": package_rel,
            "bbs": summary,
            "bbs_quality": quality,
            "comparison": comparison,
            "obstacles": (self.export_result or {}).get("obstacles"),
            "parameters": (self.export_result or {}).get("parameters"),
        }
        self._log(
            "bbs_rebuild",
            package=package_rel,
            blocks=summary["blocks"],
            keyframes=summary["keyframes"],
            tile_size=float(tile_size),
            block_size=float(block_size),
            rings=int(rings),
            sectors=int(sectors),
            quality=f"{(quality or {}).get('grade', '-')}/{(quality or {}).get('score', '-')}",
            result=report["result"],
            compare=(comparison or {}).get("conclusion", ""),
        )
        return {"summary": summary, "report": report, "comparison": comparison, "quality": quality}

    # -- views -----------------------------------------------------------
    def preview(self) -> tuple[bytes, Optional[bytes], int]:
        if self._preview is not None:
            return self._preview
        voxel = PREVIEW_VOXEL
        cls_extra = None
        if self.ground_mask is not None:
            cls_extra = {"cls": self.ground_mask.astype(np.float64)}
            if self.canopy_mask is not None:
                cls_extra["cp"] = self.canopy_mask.astype(np.float64)
        while True:
            pts, extra = cloud.voxel_downsample(self.points, voxel, extra=cls_extra)
            if len(pts) <= PREVIEW_MAX or voxel > 5.0:
                break
            voxel *= 1.5
        cls_bytes = None
        if cls_extra is not None:
            cls = np.where(extra["cls"] > 0.5, 0, 1).astype(np.uint8)
            if "cp" in extra:
                cls = np.where(extra["cp"] > 0.5, 2, cls).astype(np.uint8)
            cls_bytes = cls.tobytes()
        xyz = pts.astype(np.float32).tobytes()
        self._preview = (xyz, cls_bytes, len(pts))
        return self._preview

    def state(self) -> dict:
        ground = None
        if self.ground_mask is not None:
            g = int(self.ground_mask.sum())
            if g > 0:
                ground = {"done": True, "ground": g, "non_ground": int(len(self.points) - g)}
        canopy = None
        if self.canopy_mask is not None:
            c = int(self.canopy_mask.sum())
            if c > 0:
                canopy = {"done": True, "canopy": c}
        top_cut = None
        if self.top_cut_removed > 0:
            top_cut = {"removed": int(self.top_cut_removed)}
        export = None
        if self.export_result is not None:
            cmp = self.export_result.get("comparison") or {}
            export = {
                "result": self.export_result["result"],
                "checks": self.export_result["report"]["checks"],
                "details": self.export_result["report"]["details"],
                "package_rel": self.export_result["package_rel"],
                "obstacles": self.export_result.get("obstacles"),
                "parameters": self.export_result.get("parameters"),
                "bbs": {
                    "blocks": (self.export_result.get("bbs") or {}).get("blocks"),
                    "keyframes": (self.export_result.get("bbs") or {}).get("keyframes"),
                    "downsampled_points": (self.export_result.get("bbs") or {}).get("downsampled_points"),
                } if self.export_result.get("bbs") else None,
                "bbs_quality": {
                    "grade": (self.export_result.get("bbs_quality") or {}).get("grade"),
                    "score": (self.export_result.get("bbs_quality") or {}).get("score"),
                } if self.export_result.get("bbs_quality") else None,
                "comparison": {
                    "conclusion": cmp.get("conclusion", ""),
                    "agree": cmp.get("agree", 0),
                    "mismatches": cmp.get("mismatches", 0),
                },
            }
        return {
            "sid": self.sid,
            "name": self.name,
            "points_total": self.points_total,
            "points": int(len(self.points)),
            "ground": ground,
            "canopy": canopy,
            "top_cut": top_cut,
            "corrections": self.corrections,
            "history": self.history,
            "preview_points": self.preview()[2],
            "has_classes": self.ground_mask is not None,
            "can_undo": bool(self.undo_stack),
            "export": export,
        }


class SessionManager:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, Session] = {}

    def _new(self, name: str) -> Session:
        sid = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        workdir = self.root / sid
        workdir.mkdir(parents=True)
        return Session(sid=sid, workdir=workdir, name=name, points=np.zeros((0, 3)), points_total=0)

    def create_from_pcd(self, path: Path, name: str) -> Session:
        pts, _ = read_pcd(path)
        session = self._new(name)
        session.points = pts.astype(np.float64)
        session.points_total = int(len(pts))
        write_pcd(session.workdir / "input.pcd", pts)
        session._log("load", points=session.points_total, source=name)
        self.sessions[session.sid] = session
        return session

    def create_demo(self) -> Session:
        session = self._new("demo_scene")
        session.points = synthetic_scan()
        session.points_total = int(len(session.points))
        write_pcd(session.workdir / "input.pcd", session.points)
        session._log("load", points=session.points_total, source="synthetic_scan")
        self.sessions[session.sid] = session
        return session

    def get(self, sid: str) -> Session:
        if sid not in self.sessions:
            raise KeyError(sid)
        return self.sessions[sid]
