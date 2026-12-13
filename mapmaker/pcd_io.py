"""Minimal PCD reader/writer.

Read: ascii, binary, binary_compressed.
Write: binary (interleaved, float32 fields).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

_TYPE_MAP = {"F": "f4", "U": "u4", "I": "i4", "D": "f8"}


def _read_header(f) -> Dict:
    header = {}
    while True:
        raw = f.readline()
        if not raw:
            raise ValueError("unexpected EOF while parsing PCD header")
        line = raw.decode("ascii", "replace").strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0].upper()
        if key == "DATA":
            header["DATA"] = parts[1].lower()
            return header
        header[key] = parts[1:]


def _lzf_decompress(buf: bytes, out_len: int) -> bytes:
    out = bytearray()
    i, n = 0, len(buf)
    while i < n:
        ctrl = buf[i]
        i += 1
        if ctrl < 32:
            out += buf[i : i + ctrl + 1]
            i += ctrl + 1
        else:
            length = ctrl >> 5
            if length == 7:
                length += buf[i]
                i += 1
            ref = len(out) - ((ctrl & 0x1F) << 8) - buf[i] - 1
            i += 1
            if ref < 0:
                raise ValueError("corrupt LZF stream")
            for _ in range(length + 2):
                out.append(out[ref])
                ref += 1
    if len(out) != out_len:
        raise ValueError(f"LZF size mismatch: got {len(out)}, expected {out_len}")
    return bytes(out)


def read_pcd(path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Return (points Nx3 float64, extra_fields). Extra fields keyed by name."""
    path = Path(path)
    with open(path, "rb") as f:
        header = _read_header(f)
        fields = [s.upper().lower() for s in header["FIELDS"]]
        sizes = [int(s) for s in header.get("SIZE", ["4"] * len(fields))]
        types = [s.upper() for s in header.get("TYPE", ["F"] * len(fields))]
        counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
        if any(c != 1 for c in counts):
            raise NotImplementedError("PCD fields with COUNT>1 are not supported")
        npts = int(header.get("POINTS", header.get("WIDTH", ["0"]))[0])
        mode = header["DATA"]

        if mode == "ascii":
            arr = np.loadtxt(f, dtype=np.float64, ndmin=2)
            if arr.shape[0] != npts and arr.size:
                npts = arr.shape[0]
            data = {name: arr[:, i].copy() for i, name in enumerate(fields)}
        elif mode == "binary":
            dtype = np.dtype(
                [(name, np.dtype(_TYPE_MAP[t]).newbyteorder("<")) for name, t in zip(fields, types)]
            )
            buf = f.read(dtype.itemsize * npts)
            rec = np.frombuffer(buf, dtype=dtype, count=npts)
            data = {name: rec[name].astype(np.float64) for name in rec.dtype.names}
        elif mode == "binary_compressed":
            csize, usize = struct.unpack("<II", f.read(8))
            blob = f.read(csize)
            raw = _lzf_decompress(blob, usize)
            data = {}
            offset = 0
            for i, name in enumerate(fields):
                width = sizes[i]
                dt = np.dtype(_TYPE_MAP[types[i]])
                chunk = np.frombuffer(raw, dtype=dt, count=npts, offset=offset)
                data[name] = chunk.astype(np.float64)
                offset += npts * width
        else:
            raise ValueError(f"unsupported PCD DATA mode: {mode}")

    pts = np.column_stack([data.get("x"), data.get("y"), data.get("z")]).astype(np.float64)
    extra = {k: v for k, v in data.items() if k not in ("x", "y", "z")}
    return pts, extra


def write_pcd(path, points: np.ndarray, extra: Dict[str, np.ndarray] | None = None) -> None:
    """Write binary PCD. extra fields are cast to float32."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    names = ["x", "y", "z"]
    cols = [pts[:, 0], pts[:, 1], pts[:, 2]]
    if extra:
        for name in ("intensity",) + tuple(k for k in extra if k != "intensity"):
            if name in extra:
                names.append(name)
                cols.append(np.asarray(extra[name], dtype=np.float32))
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        f"FIELDS {' '.join(names)}\n"
        f"SIZE {' '.join(['4' for _ in names])}\n"
        f"TYPE {' '.join(['F' for _ in names])}\n"
        f"COUNT {' '.join(['1' for _ in names])}\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    )
    rec = np.empty(n, dtype=[(name, "<f4") for name in names])
    for name, col in zip(names, cols):
        rec[name] = col
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
