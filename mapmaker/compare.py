"""Dual validation: our local package check vs the agt validator in ~/ros2_ws.

Runs the ros2-side check in a subprocess with the ROS2 environment sourced so
we never import ROS2 packages into this process. Comparison is written to
<package>/comparison_report.yaml and summarized in the export result.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import yaml

from .validate import validate_map_package

ROS_SETUP = Path("/opt/ros/humble/setup.bash")
WS_SETUP = Path.home() / "ros2_ws/install/setup.bash"


def ros2_available() -> bool:
    if os.environ.get("MAPMAKER_SKIP_ROS2") == "1":
        return False
    return ROS_SETUP.is_file() and WS_SETUP.is_file()


def run_ros2_validation(package_dir, timeout: int = 180) -> dict:
    """Run agt_map_manager.validate_map_package in a sourced ROS2 subprocess."""
    if not ros2_available():
        return {"ok": False, "error": "ros2 环境不可用（缺少 /opt/ros/humble 或 ~/ros2_ws/install）"}
    metadata = Path(package_dir).resolve() / "metadata.yaml"
    script = (
        "import json\n"
        "from pathlib import Path\n"
        "from agt_map_manager.map_validator import validate_map_package\n"
        f"print(json.dumps(validate_map_package(Path(r'{metadata}')), default=str))\n"
    )
    cmd = (
        f"source {ROS_SETUP} >/dev/null 2>&1 && source {WS_SETUP} >/dev/null 2>&1 "
        f"&& python3 - <<'PY'\n{script}PY"
    )
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"ros2 校验超时（>{timeout}s）"}
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout or "unknown").strip()[-800:]}
    try:
        report = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        return {"ok": False, "error": f"无法解析 ros2 输出: {exc}"}
    return {"ok": True, "report": report}


# local check name -> ros2 check name (None = no ros2 counterpart)
_CHECK_MAP = {
    "navigation_map": "navigation_map",
    "localization_map": "localization_map",
    "polar_context": "polar_context",
    "bbs_assets": "bbs_assets",
    "frame_id": "frame_id",
    "metadata": "hash",
    "schema_version": "version_consistency",
}


def compare_package_validation(package_dir, write_report: bool = True) -> dict:
    """Run both validators and produce an item-by-item comparison."""
    pkg = Path(package_dir)
    local = validate_map_package(pkg)
    ros = run_ros2_validation(pkg)

    items = []
    agree = mismatches = 0
    if ros.get("ok"):
        ros_checks = ros["report"].get("checks", {})
        for local_name, ros_name in _CHECK_MAP.items():
            lv = local["checks"].get(local_name)
            rv = ros_checks.get(ros_name)
            if lv is None or rv is None:
                continue
            same = lv == rv
            agree += int(same)
            mismatches += int(not same)
            items.append(
                {"check": local_name, "local": lv, "ros2": rv, "match": "YES" if same else "NO"}
            )
        conclusion = "CONSISTENT" if mismatches == 0 else "MISMATCH"
        ros_result = ros["report"].get("result", "?")
    else:
        conclusion = "ROS2_UNAVAILABLE"
        ros_result = "-"

    report = {
        "schema_version": 1,
        "compared_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "package_dir": str(pkg),
        "local_result": local["result"],
        "ros2_result": ros_result,
        "ros2_error": ros.get("error", ""),
        "conclusion": conclusion,
        "agree": agree,
        "mismatches": mismatches,
        "items": items,
    }
    if write_report:
        (pkg / "comparison_report.yaml").write_text(
            yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    return report
