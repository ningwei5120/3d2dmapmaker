"""Nav2 map assets: map.yaml + four PGM layers + preview.png, aligned with the agt contract."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import yaml

from .png import write_png
from .projection import OCCUPIED, FREE, normalize_to_uint8, occupancy_to_pgm

FREE_THRESH = 0.196  # must stay <= 50/255 so unknown (205) cells are not read as free
OCCUPIED_THRESH = 0.65


def write_pgm(path, grid_top_down: np.ndarray) -> Tuple[int, int]:
    h, w = grid_top_down.shape
    payload = grid_top_down.astype(np.uint8).tobytes()
    header = f"P5\n# CREATOR 3d2dmapmaker\n{w} {h}\n255\n".encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(payload)
    return w, h


def read_pgm(path) -> Tuple[int, int, int, np.ndarray]:
    """Return (width, height, maxval, grid_top_down)."""
    data = Path(path).read_bytes()
    tokens = []
    i = 0
    while len(tokens) < 4:
        while i < len(data) and data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while i < len(data) and data[i : i + 1] not in (b"\n", b"\r"):
                i += 1
            continue
        j = i
        while j < len(data) and not data[j : j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    i += 1  # single whitespace after maxval
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic != b"P5" or maxval != 255:
        raise ValueError("expected binary P5 PGM with maxval 255")
    payload = np.frombuffer(data[i : i + w * h], dtype=np.uint8)
    if payload.size != w * h:
        raise ValueError("PGM payload size mismatch")
    return w, h, maxval, payload.reshape(h, w)


def write_nav_map(nav_dir, layers: dict, mask_pct: float | None = None) -> dict:
    """Write nav/map.yaml + map/elevation/slope/obstacle PGMs + preview.png."""
    nav_dir = Path(nav_dir)
    nav_dir.mkdir(parents=True, exist_ok=True)

    occ = occupancy_to_pgm(layers["occupancy"])
    elev_known = np.isfinite(layers["elevation"])
    if mask_pct is None:
        zlo = float(np.nanmin(layers["elevation"])) if elev_known.any() else 0.0
        zhi = float(np.nanmax(layers["elevation"])) if elev_known.any() else 1.0
    else:
        zlo, zhi = mask_pct
    if zhi <= zlo:
        zhi = zlo + 1.0

    elev_pgm = np.flipud(normalize_to_uint8(layers["elevation"], zlo, zhi))
    slope_pgm = np.flipud(
        np.clip(np.round(layers["slope_deg"] / 90.0 * 254.0), 0, 254).astype(np.uint8)
    )
    obstacle = layers["obstacle_height"]
    max_h = max(2.5, float(obstacle.max()) if obstacle.size else 2.5)
    obst_pgm = np.flipud(
        np.clip(np.round(obstacle / max_h * 254.0), 0, 254).astype(np.uint8)
    )

    dims = {
        "map.pgm": write_pgm(nav_dir / "map.pgm", occ),
        "elevation.pgm": write_pgm(nav_dir / "elevation.pgm", elev_pgm),
        "slope.pgm": write_pgm(nav_dir / "slope.pgm", slope_pgm),
        "obstacle.pgm": write_pgm(nav_dir / "obstacle.pgm", obst_pgm),
    }

    map_yaml = {
        "image": "map.pgm",
        "mode": "trinary",
        "resolution": float(layers["resolution"]),
        "origin": [float(layers["origin"][0]), float(layers["origin"][1]), 0.0],
        "negate": 0,
        "occupied_thresh": OCCUPIED_THRESH,
        "free_thresh": FREE_THRESH,
    }
    (nav_dir / "map.yaml").write_text(yaml.safe_dump(map_yaml, sort_keys=False), encoding="utf-8")

    write_png(nav_dir / "preview.png", _preview_image(layers["occupancy"], layers["origin"], layers["resolution"]))

    return {
        "dims": dims,
        "origin": map_yaml["origin"],
        "resolution": map_yaml["resolution"],
        "elevation_range_m": (zlo, zhi),
    }


def _preview_image(occupancy: np.ndarray, origin_xy, resolution: float, max_side: int = 640) -> np.ndarray:
    h, w = occupancy.shape
    scale = max(1, int(np.ceil(max(h, w) / max_side)))
    img = occupancy[::scale, ::scale]
    h2, w2 = img.shape
    rgb = np.empty((h2, w2, 3), np.uint8)
    rgb[img == FREE] = (246, 246, 246)
    rgb[img == OCCUPIED] = (0, 0, 0)
    rgb[(img != FREE) & (img != OCCUPIED)] = (190, 190, 190)
    # mark the map origin with a red dot (grid row 0 is bottom -> image row is flipped)
    ox = int(round((0.0 - origin_xy[0]) / resolution / scale))
    oy = int(round((0.0 - origin_xy[1]) / resolution / scale))
    flip_y = h2 - 1 - oy
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            xx, yy = ox + dx, flip_y + dy
            if 0 <= xx < w2 and 0 <= yy < h2:
                rgb[yy, xx] = (220, 30, 30)
    return rgb
