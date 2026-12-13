"""CLI entry: demo / process / bbs / validate / serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import ProcessConfig, run_pipeline
from .scene import synthetic_scan
from .validate import validate_map_package


def _config_from_args(args) -> ProcessConfig:
    masks = []
    if args.masks:
        masks = json.loads(Path(args.masks).read_text(encoding="utf-8"))
    origin = None
    origin_z = 0.0
    if args.origin:
        parts = [float(v) for v in args.origin.split(",")]
        if len(parts) not in (2, 3):
            raise SystemExit("--origin expects 'x,y' or 'x,y,z'")
        origin = (parts[0], parts[1])
        if len(parts) == 3:
            origin_z = parts[2]
    return ProcessConfig(
        map_id=args.map_id,
        map_version=args.map_version,
        resolution=args.resolution,
        voxel=args.voxel,
        denoise=not args.no_denoise,
        delete_masks=masks,
        origin_xy=origin,
        origin_z=origin_z,
        yaw_deg=args.yaw_deg,
        vision_fill=args.vision_fill,
        trajectory_path=args.trajectory,
        ground_mode=args.ground_mode,
        terrain_cell=args.terrain_cell,
        csf_cloth_resolution=args.csf_cloth_resolution,
        csf_rigidness=args.csf_rigidness,
        csf_threshold=args.csf_threshold,
        max_rel_z=args.max_rel_z,
        top_cut_method=args.top_cut_method,
        top_min_height=args.top_min_height,
        top_support_radius=args.top_support_radius,
        top_support_depth=args.top_support_depth,
        top_min_support=args.top_min_support,
        canopy_remove=args.canopy_remove,
        canopy_voxel=args.canopy_voxel,
        canopy_split=args.canopy_split,
        canopy_method=args.canopy_method,
        z_min=args.z_min,
        z_max=args.z_max,
        map_opening=args.map_opening,
        map_closing=args.map_closing,
        map_min_cluster=args.map_min_cluster,
        inflation_m=args.inflation_m,
        run_bbs=not args.skip_bbs,
        run_compare=not args.no_compare,
    )


def _print_report(result: dict) -> None:
    print(f"\n地图包: {result['package_dir']}")
    print(f"校验结果: {result['result']}")
    for name, state in result["report"]["checks"].items():
        detail = result["report"]["details"].get(name, "")
        print(f"  [{state}] {name:<24} {detail}")
    if result.get("bbs"):
        b = result["bbs"]
        print(
            f"BBS 资产: {b['blocks']} 个体素块, {b['keyframes']} 个关键帧, "
            f"降采样点数 {b['downsampled_points']} -> {b['assets_dir']}"
        )
    print("阶段日志:")
    for entry in result["stages"]:
        extra = {k: v for k, v in entry.items() if k not in ("stage", "at")}
        print(f"  {entry['at']} {entry['stage']:<20} {extra}")


def cmd_demo(args) -> int:
    out = Path(args.out)
    scan = out.parent / "demo_scan.pcd"
    from .pcd_io import write_pcd

    points = synthetic_scan()
    write_pcd(scan, points)
    print(f"已生成合成场景: {scan} ({len(points)} 点)")
    config = ProcessConfig(map_id=args.map_id, map_version="v1")
    result = run_pipeline(scan, out, config)
    _print_report(result)
    return 0 if result["result"] == "PASS" else 1


def cmd_process(args) -> int:
    config = _config_from_args(args)
    result = run_pipeline(args.input, args.out, config)
    _print_report(result)
    return 0 if result["result"] == "PASS" else 1


BBS_PRESETS = {
    "default": dict(tile_size=20.0, tile_stride=10.0, block_size=40.0, rings=20, sectors=60, max_radius=20.0),
    "sparse_grove": dict(tile_size=20.0, tile_stride=10.0, block_size=40.0, rings=20, sectors=60, max_radius=20.0),
    "dense_orchard": dict(tile_size=15.0, tile_stride=7.5, block_size=30.0, rings=16, sectors=48, max_radius=15.0),
    "urban": dict(tile_size=25.0, tile_stride=12.5, block_size=50.0, rings=24, sectors=72, max_radius=25.0),
    "large_field": dict(tile_size=30.0, tile_stride=15.0, block_size=50.0, rings=20, sectors=60, max_radius=30.0),
}


def cmd_bbs(args) -> int:
    from . import bbs
    from .bbs_quality import evaluate_bbs_quality

    params = dict(BBS_PRESETS[args.preset]) if args.preset else dict(BBS_PRESETS["default"])
    # 显式给出的 CLI 参数覆盖预设值（便于微调）
    for key in ("tile_size", "tile_stride", "block_size", "rings", "sectors", "max_radius"):
        value = getattr(args, key, None)
        if value is not None:
            params[key] = value
    summary = bbs.add_relocalization_assets(args.package, **params)
    print("BBS 资产已生成并回写 metadata.yaml:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    report = validate_map_package(args.package)
    print(f"校验结果: {report['result']}")
    quality = evaluate_bbs_quality(args.package)
    print(f"质量评分: {quality['grade']} · {quality['score']}/100")
    print(json.dumps(quality["metrics"], ensure_ascii=False, indent=2))
    return 0 if report["result"] == "PASS" else 1


def cmd_quality(args) -> int:
    from .bbs_quality import evaluate_bbs_quality

    quality = evaluate_bbs_quality(args.package)
    print(f"BBS 资产质量: {quality['grade']} · {quality['score']}/100")
    print(json.dumps(quality["metrics"], ensure_ascii=False, indent=2))
    print(f"报告: {Path(args.package) / 'bbs_quality_report.yaml'}")
    return 0


def cmd_validate(args) -> int:
    report = validate_map_package(args.package)
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))
    print(f"校验结果: {report['result']}  报告: {Path(args.package) / 'validation_report.yaml'}")
    return 0 if report["result"] == "PASS" else 1


def cmd_compare(args) -> int:
    from .compare import compare_package_validation

    report = compare_package_validation(args.package)
    print(f"本地: {report['local_result']} | ros2: {report['ros2_result']} | 结论: {report['conclusion']}")
    if report["ros2_error"]:
        print(f"ros2 错误: {report['ros2_error']}")
    for item in report["items"]:
        mark = "一致" if item["match"] == "YES" else "不一致"
        print(f"  {item['check']:<18} 本地={item['local']:<4} ros2={item['ros2']:<4} {mark}")
    print(f"报告: {Path(args.package) / 'comparison_report.yaml'}")
    return 0 if report["conclusion"] in ("CONSISTENT", "ROS2_UNAVAILABLE") else 1


def cmd_serve(args) -> int:
    try:
        import uvicorn  # type: ignore
    except ImportError:
        print("缺少 web 依赖，请执行: pip install '3d2dmapmaker[web]' 或 pip install fastapi uvicorn python-multipart")
        return 2
    uvicorn.run("mapmaker.server:app", host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mapmaker", description="3D 点云 -> 导航地图包(含 BBS 重定位资产)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    demo = sub.add_parser("demo", help="用合成场景跑通整条流水线")
    demo.add_argument("--out", default="demo_map")
    demo.add_argument("--map-id", default="demo_field")
    demo.add_argument(
        "--vision-fill", default="interior", choices=["none", "interior", "rays"]
    )
    demo.set_defaults(func=cmd_demo)

    proc = sub.add_parser("process", help="处理真实扫描并导出地图包 + BBS 资产")
    proc.add_argument("--input", required=True, help="输入 PCD 路径")
    proc.add_argument("--out", required=True, help="输出地图包目录")
    proc.add_argument("--map-id", required=True)
    proc.add_argument("--map-version", default="v1")
    proc.add_argument("--resolution", type=float, default=0.10, help="m/cell，默认 0.1")
    proc.add_argument("--voxel", type=float, default=0.05)
    proc.add_argument("--no-denoise", action="store_true")
    proc.add_argument("--masks", help="人工删除掩码 JSON 文件")
    proc.add_argument("--origin", help="原点修正: 'x,y'")
    proc.add_argument("--yaw-deg", type=float, default=0.0, help="方向修正: 度")
    proc.add_argument(
        "--vision-fill",
        default="interior",
        choices=["none", "interior", "rays"],
        help="unknown 空间补全: none/interior(无轨迹填空洞)/rays(轨迹扇形视界)",
    )
    proc.add_argument("--trajectory", help="rays 模式轨迹文件: 每行 'x y [yaw]'")
    proc.add_argument(
        "--ground-mode", default="plane", choices=["plane", "terrain", "csf"],
        help="地面模型: plane=RANSAC 平面; terrain=格网地形; csf=布料模拟滤波(坡地首选)",
    )
    proc.add_argument("--terrain-cell", type=float, default=2.0, help="terrain 模式格网尺寸 (m)")
    proc.add_argument("--csf-cloth-resolution", type=float, default=0.5, help="CSF 布料格网 (m)")
    proc.add_argument("--csf-rigidness", type=int, default=2, help="CSF 刚性 1/2/3")
    proc.add_argument("--csf-threshold", type=float, default=0.5, help="CSF 点到布料阈值 (m)")
    proc.add_argument(
        "--max-rel-z", type=float, default=None,
        help="顶部遮挡裁剪(高度法): 删除相对地形高度超过该值的点 (例: 2.5)",
    )
    proc.add_argument(
        "--top-cut-method", default="height", choices=["height", "suspend"],
        help="顶部遮挡算法: height=高度阈值; suspend=悬空支撑分析(保留高柱/树干, 删悬垂冠层)",
    )
    proc.add_argument("--top-min-height", type=float, default=1.5, help="suspend: 候选最低高度 (m)")
    proc.add_argument("--top-support-radius", type=float, default=0.6, help="suspend: 支撑圆柱半径 (m)")
    proc.add_argument("--top-support-depth", type=float, default=2.0, help="suspend: 支撑探测深度 (m)")
    proc.add_argument("--top-min-support", type=int, default=30, help="suspend: 判定有支撑的最少柱内点数")
    proc.add_argument("--canopy-remove", action="store_true", help="冠层分离: 逐株聚类后删除树冠、保留树干")
    proc.add_argument("--canopy-voxel", type=float, default=0.35, help="冠层聚类体素 (m)")
    proc.add_argument("--canopy-split", type=float, default=2.5, help="无谷点时的默认干冠分界高度 (m)")
    proc.add_argument(
        "--canopy-method", default="combined", choices=["valley", "width", "combined"],
        help="干冠切分算法: valley=高度谷点; width=冠幅突增; combined=联合(默认, 取更早分界)",
    )
    proc.add_argument("--z-min", type=float, default=None, help="2D 投影 Z 轴截取下限 (m, 世界系)")
    proc.add_argument("--z-max", type=float, default=None, help="2D 投影 Z 轴截取上限 (m, 世界系)")
    proc.add_argument("--map-opening", type=int, default=0, help="地图优化: 开运算去散点 (格)")
    proc.add_argument("--map-closing", type=int, default=0, help="地图优化: 闭运算填缝 (格)")
    proc.add_argument("--map-min-cluster", type=int, default=0, help="地图优化: 最小障碍簇 (格, 0=关)")
    proc.add_argument("--inflation-m", type=float, default=0.0, help="地图优化: 障碍膨胀半径 (m)")
    proc.add_argument("--skip-bbs", action="store_true", help="只出 draft 包，不生成 BBS 资产")
    proc.add_argument("--no-compare", action="store_true", help="跳过与 ros2 agt 校验器的双端比对")
    proc.set_defaults(func=cmd_process)

    b = sub.add_parser("bbs", help="对现有地图包补跑/调参 BBS 资产管线（含质量评价）")
    b.add_argument("--package", required=True)
    b.add_argument("--preset", choices=list(BBS_PRESETS), default=None,
                   help="参数预设: default/sparse_grove/dense_orchard/urban/large_field")
    b.add_argument("--tile-size", type=float, default=None)
    b.add_argument("--tile-stride", type=float, default=None)
    b.add_argument("--block-size", type=float, default=None)
    b.add_argument("--rings", type=int, default=None)
    b.add_argument("--sectors", type=int, default=None)
    b.add_argument("--max-radius", type=float, default=None)
    b.set_defaults(func=cmd_bbs)

    q = sub.add_parser("quality", help="评估已有 BBS 资产质量（覆盖率/关键帧/区分度评分）")
    q.add_argument("--package", required=True)
    q.set_defaults(func=cmd_quality)

    v = sub.add_parser("validate", help="按 agt 契约自检地图包")
    v.add_argument("--package", required=True)
    v.set_defaults(func=cmd_validate)

    c = sub.add_parser("compare", help="双端校验比对: 本地 vs ~/ros2_ws agt 校验器")
    c.add_argument("--package", required=True)
    c.set_defaults(func=cmd_compare)

    s = sub.add_parser("serve", help="启动网页端")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
