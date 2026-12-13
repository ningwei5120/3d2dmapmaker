import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from mapmaker.cloud import correction_transform
from mapmaker.session import SessionManager


class SessionWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mapmaker-session-"))
        self.manager = SessionManager(self.tmp / "workspace")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_state_after_create(self):
        st = self.manager.create_demo().state()
        self.assertGreater(st["points"], 1000)
        self.assertEqual(st["points_total"], st["points"])
        self.assertTrue(st["history"])
        self.assertFalse(st["can_undo"])

    def test_denoise_removes_points(self):
        s = self.manager.create_demo()
        before = len(s.points)
        removed = s.denoise()
        self.assertGreater(removed, 0)
        self.assertEqual(len(s.points), before - removed)

    def test_ground_and_classes(self):
        s = self.manager.create_demo()
        s.ground(cell=1.0, thickness=0.2)
        st = s.state()
        self.assertTrue(st["ground"]["done"])
        self.assertGreater(st["ground"]["ground"], 0)
        self.assertGreater(st["ground"]["non_ground"], 0)
        xyz, cls, n = s.preview()
        self.assertIsNotNone(cls)
        self.assertEqual(len(xyz), n * 12)
        self.assertEqual(len(cls), n)

    def test_frustum_delete(self):
        s = self.manager.create_demo()
        pts = s.points
        hi = pts[:, 2].max()
        lo = hi - 1.0
        in_band = int((pts[:, 2] >= lo).sum())
        self.assertGreater(in_band, 0)
        m = pts[:, :2].min(axis=0) - 1
        M = pts[:, :2].max(axis=0) + 1
        corners = [
            [m[0], m[1], lo], [M[0], m[1], lo], [M[0], M[1], lo], [m[0], M[1], lo],
            [m[0], m[1], hi + 1], [M[0], m[1], hi + 1], [M[0], M[1], hi + 1], [m[0], M[1], hi + 1],
        ]
        removed = s.delete([{"type": "frustum", "corners": corners}])
        self.assertGreaterEqual(removed, in_band)
        self.assertTrue((s.points[:, 2] < lo).all())

    def test_origin_correction(self):
        s = self.manager.create_demo()
        marker = np.array([[1.0, 2.0, 0.0]])
        R, t = correction_transform((1.0, 2.0), 90.0)
        moved = marker @ R.T + t
        np.testing.assert_allclose(moved[0, :2], [0.0, 0.0], atol=1e-9)
        n0 = len(s.points)
        s.origin(1.0, 2.0, 90.0)
        self.assertEqual(len(s.points), n0)
        self.assertEqual(len(s.corrections), 1)

    def test_polygon_keep_and_preview(self):
        s = self.manager.create_demo()
        pts = s.points.copy()
        x0, y0 = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        poly = [[x0 - 2, y0 - 2], [x0 + 2, y0 - 2], [x0 + 2, y0 + 2], [x0 - 2, y0 + 2]]
        mask = {"type": "polygon", "points": poly, "zmin": -1e9, "zmax": 1e9}
        n_inside = int(
            np.count_nonzero(
                (pts[:, 0] > x0 - 2) & (pts[:, 0] < x0 + 2) & (pts[:, 1] > y0 - 2) & (pts[:, 1] < y0 + 2)
            )
        )
        self.assertGreater(n_inside, 0)
        preview = s.delete_preview([mask])
        self.assertEqual(preview["would_remove"], n_inside)
        self.assertEqual(preview["would_remain"], len(pts) - n_inside)
        # keep mode: only the polygon interior survives
        s.delete([{**mask, "mode": "keep"}])
        self.assertEqual(len(s.points), n_inside)
        self.assertTrue((np.abs(s.points[:, 0] - x0) < 2.01).all())
        # protect mode: polygon interior survives a full-scene delete
        s2 = self.manager.create_demo()
        whole = {"type": "box", "min": [-1e9, -1e9, -1e9], "max": [1e9, 1e9, 1e9]}
        s2.delete([whole, {**mask, "mode": "protect"}])
        self.assertEqual(len(s2.points), n_inside)

    def test_undo_restores(self):
        s = self.manager.create_demo()
        n0 = len(s.points)
        s.denoise()
        self.assertLess(len(s.points), n0)
        s.undo()
        self.assertEqual(len(s.points), n0)
        with self.assertRaises(ValueError):
            s.undo()

    def test_top_cut_removes_high_points(self):
        s = self.manager.create_demo()
        s.ground()
        before = len(s.points)
        result = s.top_cut(max_rel_z=2.0, terrain_cell=2.0)
        removed = result["removed"]
        self.assertGreater(removed, 0)
        self.assertEqual(len(s.points), before - removed)
        from mapmaker.ground import relative_heights

        h = relative_heights(s.points, cell=2.0)
        self.assertLessEqual(float(h.max()), 2.1)

    def test_export_passes(self):
        s = self.manager.create_demo()
        s.denoise()
        s.ground()
        result = s.export(map_id="unit_field", map_version="v1")
        self.assertEqual(result["result"], "PASS", result["report"])
        pkg = s.workdir / result["package_rel"]
        meta = yaml.safe_load((pkg / "metadata.yaml").read_text())
        self.assertEqual(meta["assets"]["relocalization_assets"], "relocalization_assets")
        self.assertTrue((pkg / "validation_report.yaml").is_file())

    def test_bbs_rebuild_post_processing(self):
        import os

        os.environ["MAPMAKER_SKIP_ROS2"] = "1"
        try:
            s = self.manager.create_demo()
            s.ground()
            export = s.export(map_id="bbs_field", map_version="v1", run_bbs=False)
            self.assertIsNone(export["bbs"])
            # post-processing rebuild with custom parameters
            result = s.bbs_rebuild(tile_size=15.0, tile_stride=7.5, block_size=30.0,
                                   rings=16, sectors=48, max_radius=15.0)
            self.assertEqual(result["report"]["result"], "PASS", result["report"])
            self.assertGreaterEqual(result["summary"]["keyframes"], 1)
            self.assertGreaterEqual(result["summary"]["blocks"], 1)
            meta = yaml.safe_load((s.workdir / export["package_rel"] / "metadata.yaml").read_text())
            self.assertEqual(meta["assets"]["relocalization_assets"], "relocalization_assets")
            assets = s.workdir / export["package_rel"] / "relocalization_assets"
            self.assertTrue((assets / "voxelmaps_coords" / "voxel_params.txt").is_file())
            polar = yaml.safe_load((assets / "polar_context.yaml").read_text())
            self.assertEqual(int(polar.get("rings", 0)), 16)
            self.assertEqual(s.history[-1]["op"], "bbs_rebuild")
            # quality evaluation
            quality = result["quality"]
            self.assertIn(quality["grade"], ("A", "B", "C", "D"))
            self.assertGreater(quality["score"], 0)
            m = quality["metrics"]
            self.assertGreater(m["coverage"], 0.95, "blocks must cover the downsampled map")
            self.assertGreater(m["keyframes"], 0)
            self.assertTrue((s.workdir / export["package_rel"] / "bbs_quality_report.yaml").is_file())
        finally:
            os.environ.pop("MAPMAKER_SKIP_ROS2", None)

    def test_bbs_presets_exposed(self):
        from mapmaker.cli import BBS_PRESETS

        for name in ("default", "sparse_grove", "dense_orchard", "urban", "large_field"):
            self.assertIn(name, BBS_PRESETS)
            preset = BBS_PRESETS[name]
            for key in ("tile_size", "tile_stride", "block_size", "rings", "sectors", "max_radius"):
                self.assertIn(key, preset)
        self.assertLess(BBS_PRESETS["dense_orchard"]["tile_size"],
                        BBS_PRESETS["large_field"]["tile_size"])


if __name__ == "__main__":
    unittest.main()
