"""Package self-check: port of the agt validators in ~/ros2_ws (map_validator / validate_nav_map)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np
import yaml

from .navmap import FREE_THRESH, read_pgm


def validate_map_package(package_dir) -> dict:
    pkg = Path(package_dir)
    checks: dict[str, tuple[bool, str]] = {}

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = (bool(ok), detail)

    meta_path = pkg / "metadata.yaml"
    if not meta_path.is_file():
        return _report(pkg, {"metadata": (False, "metadata.yaml missing")}, {})

    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    add("metadata", True, str(meta_path))
    add("schema_version", meta.get("schema_version") == 1, repr(meta.get("schema_version")))
    add("frame_id", meta.get("frame_id") == "map", repr(meta.get("frame_id")))
    add("map_identity", bool(meta.get("map_id")) and bool(meta.get("map_version")), f"{meta.get('map_id')}/{meta.get('map_version')}")

    assets = meta.get("assets") or {}
    detail = {"metadata": meta, "sizes": {}}

    def asset_path(key: str):
        rel = assets.get(key)
        return (pkg / rel) if rel else None

    # ---- navigation map ----
    nav_yaml_path = asset_path("navigation_map")
    nav_ok, nav_detail = False, "missing asset navigation_map"
    if nav_yaml_path and nav_yaml_path.is_file():
        try:
            nav_yaml = yaml.safe_load(nav_yaml_path.read_text(encoding="utf-8")) or {}
            image = str(nav_yaml.get("image", ""))
            pgm = nav_yaml_path.parent / image
            checks_list = []
            checks_list.append((pgm.is_file(), "map.pgm_next_to_yaml"))
            if pgm.is_file():
                w, h, maxval, payload = read_pgm(pgm)
                detail["sizes"]["map.pgm"] = (w, h)
                checks_list.append((maxval == 255, "pgm_maxval_255"))
                checks_list.append((payload.size == w * h, "pgm_payload_size"))
                occupied = payload <= 64
                free = payload >= 250
                checks_list.append((occupied.any() and free.any(), "occupied_and_free_present"))
                unknown = payload == 205
                negate = int(nav_yaml.get("negate", 0))
                free_thresh = float(nav_yaml.get("free_thresh", 0.196))
                unknown_rule = not (unknown.any() and negate == 0 and free_thresh > 50.0 / 255.0)
                checks_list.append((unknown_rule, "unknown_not_free"))
            else:
                # keep sizes filled by other layers best-effort
                pass
            resolution = float(nav_yaml.get("resolution", 0) or 0)
            checks_list.append((resolution > 0, "resolution_positive"))
            origin = nav_yaml.get("origin") or []
            checks_list.append((len(origin) == 3, "origin_len_3"))
            ot = float(nav_yaml.get("occupied_thresh", 0.65))
            ft = float(nav_yaml.get("free_thresh", FREE_THRESH))
            checks_list.append((0.0 <= ft < ot <= 1.0, "threshold_order"))
            nav_ok = all(ok for ok, _ in checks_list)
            failed = [name for ok, name in checks_list if not ok]
            nav_detail = "nav map ok" if nav_ok else "nav map failed: " + ", ".join(failed)
        except Exception as exc:  # noqa: BLE001 - report instead of crash
            nav_detail = f"nav map unreadable: {exc}"
    add("navigation_map", nav_ok, nav_detail)

    # ---- terrain layer dimensions ----
    terrain_ok = True
    terrain_detail = []
    base_dims = detail["sizes"].get("map.pgm")
    for key in ("elevation", "slope", "obstacle"):
        p = asset_path(key)
        if p is None:
            continue
        if not p.is_file():
            terrain_ok = False
            terrain_detail.append(f"{key}: missing")
            continue
        try:
            w, h, _, _ = read_pgm(p)
            detail["sizes"][p.name] = (w, h)
            if base_dims and (w, h) != base_dims:
                terrain_ok = False
                terrain_detail.append(f"{key}: dims {w}x{h} != {base_dims[0]}x{base_dims[1]}")
        except Exception as exc:  # noqa: BLE001
            terrain_ok = False
            terrain_detail.append(f"{key}: {exc}")
    add("terrain_layers", terrain_ok, "; ".join(terrain_detail) or "matched")

    # ---- localization map ----
    loc = asset_path("localization_map")
    loc_ok = bool(loc and loc.is_file() and loc.suffix == ".pcd")
    add("localization_map", loc_ok, str(loc) if loc else "missing")

    # ---- relocalization (BBS) assets ----
    rel = asset_path("relocalization_assets")
    rel_ok = polar_ok = bbs_ok = False
    rel_detail, polar_detail, bbs_detail = "missing", "missing", "missing"
    if rel and rel.is_dir():
        rel_ok = True
        rel_detail = str(rel)
        db = rel / "polar_context.db"
        yml = rel / "polar_context.yaml"
        polar_checks = [db.is_file(), yml.is_file()]
        if db.is_file():
            try:
                with open(db, "rb") as f:
                    header = f.read(16)
                polar_checks.append(header == b"SQLite format 3\x00")
                count = sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute(
                    "SELECT COUNT(*) FROM keyframes"
                ).fetchone()[0]
                polar_checks.append(count > 0)
                polar_detail = f"{count} keyframes"
            except Exception as exc:  # noqa: BLE001
                polar_checks.append(False)
                polar_detail = str(exc)
        polar_ok = all(polar_checks)
        vox = rel / "voxelmaps_coords"
        blocks = list(vox.glob("*.pcd")) if vox.is_dir() else []
        bbs_checks = [
            (rel / "global_map_downsampled.pcd").is_file(),
            vox.is_dir(),
            len(blocks) > 0,
            (rel / "relocalization_assets.yaml").is_file(),
        ]
        bbs_ok = all(bbs_checks)
        bbs_detail = f"{len(blocks)} blocks"
    add("relocalization_assets", rel_ok, rel_detail)
    add("polar_context", polar_ok, polar_detail)
    add("bbs_assets", bbs_ok, bbs_detail)

    return _report(pkg, checks, detail)


def _report(pkg: Path, checks: dict, detail: dict) -> dict:
    passed = all(ok for ok, _ in checks.values())
    report = {
        "result": "PASS" if passed else "FAIL",
        "map_id": (detail.get("metadata") or {}).get("map_id", ""),
        "map_version": (detail.get("metadata") or {}).get("map_version", ""),
        "metadata_path": str(pkg / "metadata.yaml"),
        "layers": {k: list(v) for k, v in (detail.get("sizes") or {}).items()},
        "checks": {name: "PASS" if ok else "FAIL" for name, (ok, _) in checks.items()},
        "details": {name: d for name, (_, d) in checks.items()},
        "validated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (pkg / "validation_report.yaml").write_text(
        yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return report
