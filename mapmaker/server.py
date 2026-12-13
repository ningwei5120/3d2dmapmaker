"""Web UI server: CloudCompare-style session workflow.

Tools exposed as first-class endpoints so every pipeline step has a button:
  POST /api/session                     upload pcd -> session
  POST /api/session/demo                synthetic scene -> session
  GET  /api/session/{sid}/state         counts / history / ground / corrections / export
  GET  /api/session/{sid}/points        binary preview (xyz float32 + class uint8)
  POST /api/session/{sid}/denoise       {k, std_ratio}
  POST /api/session/{sid}/ground        {cell, thickness}
  POST /api/session/{sid}/delete        {masks: [...]}  (box / cylinder / frustum)
  POST /api/session/{sid}/origin        {x, y, yaw_deg}
  POST /api/session/{sid}/undo          undo last step
  POST /api/session/{sid}/export        {map_id, map_version, resolution, vision_fill, run_bbs}
  GET  /files/{sid}/{path}              session artifacts (preview.png, metadata.yaml, ...)
"""

from __future__ import annotations

from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from .session import SessionManager

STATIC = Path(__file__).parent / "static"
WORKSPACE = Path("workspace").resolve()
manager = SessionManager(WORKSPACE)

app = FastAPI(title="3d2dmapmaker")


def _session(sid: str):
    try:
        return manager.get(sid)
    except KeyError:
        raise HTTPException(404, "会话不存在，请重新加载点云") from None


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/static/{relpath:path}")
def static_files(relpath: str):
    root = STATIC.resolve()
    target = (root / relpath).resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(target)


@app.post("/api/session")
async def create_session(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pcd"):
        raise HTTPException(400, "只接受 .pcd 文件")
    tmp = WORKSPACE / f"upload-{file.filename}"
    with open(tmp, "wb") as f:
        import shutil

        shutil.copyfileobj(file.file, f)
    session = manager.create_from_pcd(tmp, file.filename or "upload")
    tmp.unlink(missing_ok=True)
    return JSONResponse(session.state())


@app.post("/api/session/demo")
def create_demo_session():
    return JSONResponse(manager.create_demo().state())


@app.get("/api/session/{sid}/state")
def session_state(sid: str):
    return JSONResponse(_session(sid).state())


@app.get("/api/session/{sid}/points")
def session_points(sid: str):
    xyz, cls, n = _session(sid).preview()
    body = xyz if cls is None else xyz + cls
    return Response(
        content=body,
        media_type="application/octet-stream",
        headers={"X-Point-Count": str(n), "X-Has-Class": "1" if cls is not None else "0"},
    )


@app.post("/api/session/{sid}/denoise")
def op_denoise(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    removed = s.denoise(k=int(payload.get("k", 16)), std_ratio=float(payload.get("std_ratio", 1.0)))
    return JSONResponse({"removed": removed, "state": s.state()})


@app.post("/api/session/{sid}/ground")
def op_ground(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    ground = s.ground(
        cell=float(payload.get("cell", 1.0)),
        thickness=float(payload.get("thickness", 0.2)),
        mode=str(payload.get("mode", "plane")),
    )
    return JSONResponse({"ground": ground, "state": s.state()})


@app.post("/api/session/{sid}/top_cut")
def op_top_cut(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.top_cut(
            max_rel_z=float(payload.get("max_rel_z", 2.5)),
            terrain_cell=float(payload.get("terrain_cell", 2.0)),
            method=str(payload.get("method", "height")),
            min_height=float(payload.get("min_height", 1.5)),
            support_radius=float(payload.get("support_radius", 0.6)),
            support_depth=float(payload.get("support_depth", 2.0)),
            min_support=int(payload.get("min_support", 30)),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse({**result, "state": s.state()})


@app.post("/api/session/{sid}/map_preview")
def op_map_preview(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.map_preview(
            resolution=float(payload.get("resolution", 0.1)),
            vision_fill=str(payload.get("vision_fill", "interior")),
            obstacle_min_height=float(payload.get("obstacle_min_height", 0.15)),
            z_min=payload.get("z_min"),
            z_max=payload.get("z_max"),
            map_opts=payload.get("map_opts"),
        )
    except Exception as exc:  # noqa: BLE001 - surface to the UI
        raise HTTPException(500, f"预览失败: {exc}") from exc
    return JSONResponse(
        {
            "preview_url": f"/files/{sid}/{result['preview_file']}",
            "stats": result["stats"],
        }
    )


@app.post("/api/session/{sid}/delete/preview")
def op_delete_preview(sid: str, payload: dict = Body(...)):
    masks = payload.get("masks") or []
    if not isinstance(masks, list):
        raise HTTPException(400, "masks 必须是数组")
    return JSONResponse(_session(sid).delete_preview(masks))


@app.post("/api/session/{sid}/cluster_preview")
def op_cluster_preview(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.cluster_preview(
            payload.get("point") or [0, 0, 0],
            radius=float(payload.get("radius", 0.5)),
            min_points=int(payload.get("min_points", 20)),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse(result)


@app.post("/api/session/{sid}/cluster_delete")
def op_cluster_delete(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        removed = s.cluster_delete(
            payload.get("point") or [0, 0, 0],
            radius=float(payload.get("radius", 0.5)),
            min_points=int(payload.get("min_points", 20)),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse({"removed": removed, "state": s.state()})


@app.post("/api/session/{sid}/map_edit")
def op_map_edit(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.map_edit(
            op=str(payload.get("op", "")),
            cells=payload.get("cells"),
            line=payload.get("line"),
            width=int(payload.get("width", 1)),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse(result)


@app.post("/api/session/{sid}/export_points")
def op_export_points(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.export_points(path=payload.get("path") or None)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse(result)


@app.post("/api/session/{sid}/delete")
def op_delete(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    masks = payload.get("masks") or []
    if not isinstance(masks, list):
        raise HTTPException(400, "masks 必须是数组")
    removed = s.delete(masks)
    return JSONResponse({"removed": removed, "state": s.state()})


@app.post("/api/session/{sid}/origin_matrix")
def op_origin_matrix(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    return JSONResponse(
        s.origin_matrix(
            float(payload.get("x", 0.0)),
            float(payload.get("y", 0.0)),
            float(payload.get("z", 0.0)),
            float(payload.get("yaw_deg", 0.0)),
            roll_deg=float(payload.get("roll_deg", 0.0)),
            pitch_deg=float(payload.get("pitch_deg", 0.0)),
        )
    )


@app.post("/api/session/{sid}/origin")
def op_origin(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    s.origin(
        float(payload.get("x", 0.0)),
        float(payload.get("y", 0.0)),
        float(payload.get("yaw_deg", 0.0)),
        roll_deg=float(payload.get("roll_deg", 0.0)),
        pitch_deg=float(payload.get("pitch_deg", 0.0)),
        z=float(payload.get("z", 0.0)),
    )
    return JSONResponse({"state": s.state()})


@app.post("/api/session/{sid}/pca_suggest")
def op_pca_suggest(sid: str):
    s = _session(sid)
    try:
        return JSONResponse(s.pca_suggest())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/session/{sid}/canopy")
def op_canopy(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.canopy_remove(
            cluster_voxel=float(payload.get("cluster_voxel", 0.35)),
            default_split=float(payload.get("default_split", 2.5)),
            min_cluster_points=int(payload.get("min_cluster_points", 30)),
            action=str(payload.get("action", "mark")),
            method=str(payload.get("method", "combined")),
            bin_m=float(payload.get("bin_m", 0.25)),
            search_lo=float(payload.get("search_lo", 0.8)),
            search_hi=float(payload.get("search_hi", 3.5)),
            min_radius=float(payload.get("min_radius", 0.8)),
            growth=float(payload.get("growth", 2.5)),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse({**result, "state": s.state()})


@app.post("/api/session/{sid}/delete_class")
def op_delete_class(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        removed = s.delete_class(str(payload.get("cls", "")))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse({"removed": removed, "state": s.state()})


@app.post("/api/session/{sid}/undo")
def op_undo(sid: str):
    s = _session(sid)
    try:
        s.undo()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse({"state": s.state()})


@app.post("/api/session/{sid}/export")
def op_export(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.export(
            map_id=str(payload.get("map_id") or "field_a"),
            map_version=str(payload.get("map_version") or "v1"),
            resolution=float(payload.get("resolution", 0.1)),
            vision_fill=str(payload.get("vision_fill", "interior")),
            run_bbs=bool(payload.get("run_bbs", True)),
            obstacle_min_height=float(payload.get("obstacle_min_height", 0.15)),
            z_min=payload.get("z_min"),
            z_max=payload.get("z_max"),
            map_opts=payload.get("map_opts"),
        )
    except Exception as exc:  # noqa: BLE001 - surface to the UI
        raise HTTPException(500, f"导出失败: {exc}") from exc
    return JSONResponse({"result": result["result"], "package_rel": result["package_rel"], "state": s.state()})


@app.post("/api/session/{sid}/bbs")
def op_bbs_rebuild(sid: str, payload: dict = Body(...)):
    s = _session(sid)
    try:
        result = s.bbs_rebuild(
            package_rel=payload.get("package_rel") or None,
            tile_size=float(payload.get("tile_size", 20.0)),
            tile_stride=float(payload.get("tile_stride", 10.0)),
            block_size=float(payload.get("block_size", 40.0)),
            rings=int(payload.get("rings", 20)),
            sectors=int(payload.get("sectors", 60)),
            max_radius=float(payload.get("max_radius", 20.0)),
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse(
        {
            "blocks": result["summary"]["blocks"],
            "keyframes": result["summary"]["keyframes"],
            "downsampled_points": result["summary"]["downsampled_points"],
            "result": result["report"]["result"],
            "compare": (result["comparison"] or {}).get("conclusion", ""),
            "quality": result["quality"],
            "state": s.state(),
        }
    )


@app.get("/files/{sid}/{relpath:path}")
def files(sid: str, relpath: str):
    root = _session(sid).workdir.resolve()
    target = (root / relpath).resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(target)
