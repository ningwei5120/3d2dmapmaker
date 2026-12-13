import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mapmaker.ground import relative_heights, segment_ground_terrain
from mapmaker.pcd_io import write_pcd
from mapmaker.pipeline import ProcessConfig, run_pipeline


def sloped_scene(seed=3):
    """Sloped ground + tree trunks + canopy blobs to emulate the grove test data."""
    rng = np.random.default_rng(seed)
    n = 24000
    x = rng.uniform(-15, 15, n)
    y = rng.uniform(-15, 15, n)
    z = 0.12 * x + 0.08 * y + rng.normal(0, 0.03, n)  # tilted ground
    ground = np.column_stack([x, y, z])

    trunks = []
    canopy = []
    for cx, cy in [(-6, -4), (0, 5), (6, -3), (-3, 8)]:
        t = rng.uniform(0, 2 * np.pi, 900)
        r = rng.uniform(0, 0.25, 900)
        zz = rng.uniform(0.2, 2.3, 900)
        trunks.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t), 0.12 * cx + 0.08 * cy + zz]))
        t = rng.uniform(0, 2 * np.pi, 1200)
        r = rng.uniform(0, 1.6, 1200)
        zz = rng.uniform(2.8, 5.5, 1200)
        canopy.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t), 0.12 * cx + 0.08 * cy + zz]))
    return np.vstack([ground, *trunks, *canopy])


class TerrainPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mapmaker-terrain-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_terrain_ground_mask(self):
        pts = sloped_scene()
        mask = segment_ground_terrain(pts, cell=2.0, thickness=0.3)
        h = relative_heights(pts, cell=2.0)
        self.assertGreater(int(mask.sum()), 0)
        self.assertLess(np.abs(h[mask]).max(), 0.35)
        self.assertGreater(int((h > 2.5).sum()), 100)

    def test_pipeline_sloped_with_top_cut_and_skip_compare(self):
        os.environ["MAPMAKER_SKIP_ROS2"] = "1"
        try:
            scan = self.tmp / "grove.pcd"
            write_pcd(scan, sloped_scene())
            out = self.tmp / "grove_map"
            cfg = ProcessConfig(
                map_id="grove_test",
                map_version="v1",
                ground_mode="terrain",
                terrain_cell=2.0,
                max_rel_z=2.5,
            )
            result = run_pipeline(scan, out, cfg)
            self.assertEqual(result["result"], "PASS", result["report"])
            stages = {s["stage"]: s for s in result["stages"]}
            self.assertIn("top_cut", stages)
            self.assertGreater(stages["top_cut"]["removed"], 0)
            self.assertIsNotNone(result["obstacles"])
            obs_path = Path(result["obstacles"])
            self.assertTrue(obs_path.is_file())
            from mapmaker.pcd_io import read_pcd

            obstacles, _ = read_pcd(obs_path)
            h = relative_heights(obstacles, cell=2.0)
            self.assertLessEqual(float(h.max()), 2.6, "canopy must be cut, trunks kept")
            self.assertEqual(result["comparison"]["conclusion"], "ROS2_UNAVAILABLE")
        finally:
            os.environ.pop("MAPMAKER_SKIP_ROS2", None)


if __name__ == "__main__":
    unittest.main()
