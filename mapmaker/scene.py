"""Synthetic demo scan used by the CLI demo and end-to-end tests."""

from __future__ import annotations

import numpy as np


def synthetic_scan(seed: int = 7) -> np.ndarray:
    """Ground plane + perimeter walls + pillar + tree + airborne outliers."""
    rng = np.random.default_rng(seed)

    gx, gy = np.meshgrid(np.arange(-12.0, 12.01, 0.15), np.arange(-12.0, 12.01, 0.15))
    ground = np.column_stack(
        [
            gx.ravel() + rng.normal(0, 0.01, gx.size),
            gy.ravel() + rng.normal(0, 0.01, gy.size),
            rng.normal(0, 0.015, gx.size),
        ]
    )

    ys = np.arange(-10.0, 10.01, 0.1)
    zs = np.arange(0.0, 2.01, 0.1)
    wall_x = np.array([[-10.0, y, z] for y in ys for z in zs] + [[10.0, y, z] for y in ys for z in zs])
    wall_y = np.array([[x, -10.0, z] for x in ys for z in zs] + [[x, 10.0, z] for x in ys for z in zs])

    px, py = np.meshgrid(np.arange(-0.5, 0.51, 0.1), np.arange(-0.5, 0.51, 0.1))
    pz = np.arange(0.0, 2.51, 0.1)
    pillar = np.array(
        [[3.0 + a, -4.0 + b, c] for a, b in zip(px.ravel(), py.ravel()) for c in pz]
    )

    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    tz = np.arange(0.0, 4.51, 0.15)
    tree = np.array(
        [[5.0 + 0.6 * np.cos(a), 5.0 + 0.6 * np.sin(a), z] for a in ang for z in tz]
    )

    outliers = np.column_stack(
        [
            rng.uniform(-12, 12, 3000),
            rng.uniform(-12, 12, 3000),
            rng.uniform(3.5, 8.0, 3000),
        ]
    )

    return np.vstack([ground, wall_x, wall_y, pillar, tree, outliers])
