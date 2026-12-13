import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mapmaker.align import pca_suggest
from mapmaker.canopy import separate_canopy
from mapmaker.cloud import correction_transform
from mapmaker.session import SessionManager


def grove_scene(seed=5, yaw_deg=0.0, pitch_deg=0.0):
    """Trunks + canopy blobs on a sloped, anisotropic ground strip (recoverable yaw)."""
    rng = np.random.default_rng(seed)
    n = 16000
    x = rng.uniform(-15, 15, n)
    y = rng.uniform(-4, 4, n)
    z = 0.06 * x + 0.03 * y + rng.normal(0, 0.02, n)
    parts = [np.column_stack([x, y, z])]
    for cx, cy in [(-5, -2), (1, 3), (6, -1), (-3, 2), (8, 1)]:
        t = rng.uniform(0, 2 * np.pi, 500)
        r = rng.uniform(0, 0.2, 500)
        zz = rng.uniform(0.2, 2.2, 500)
        parts.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t), 0.06 * cx + 0.03 * cy + zz]))
        t = rng.uniform(0, 2 * np.pi, 700)
        r = rng.uniform(0, 1.4, 700)
        zz = rng.uniform(3.0, 5.0, 700)
        parts.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t), 0.06 * cx + 0.03 * cy + zz]))
    pts = np.vstack(parts)
    if yaw_deg or pitch_deg:
        R, t = correction_transform((0.0, 0.0), yaw_deg, 0.0, pitch_deg)
        pts = pts @ R.T + t
    return pts


class CanopyTest(unittest.TestCase):
    def test_trunks_kept_canopy_split(self):
        pts = grove_scene()
        from mapmaker.ground import segment_ground_terrain

        gm = segment_ground_terrain(pts, cell=2.0, thickness=0.3)
        result = separate_canopy(pts, gm, cluster_voxel=0.35, default_split=2.5)
        stats = result["stats"]
        # trunk column and floating canopy blob can each be a component (>5 ok)
        self.assertGreaterEqual(stats["clusters"], 5)
        self.assertGreater(stats["canopy_points"], 2000)
        self.assertGreater(stats["trunk_points"], 1500)
        self.assertFalse((result["canopy_mask"] & result["trunk_mask"]).any())


class PcaSuggestTest(unittest.TestCase):
    def test_suggest_recovers_known_tilt(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(-15, 15, 12000)
        y = rng.uniform(-4, 4, 12000)
        z = np.tan(np.radians(4.0)) * x + rng.normal(0, 0.01, 12000)
        pts = np.column_stack([x, y, z])
        suggest = pca_suggest(pts)
        self.assertAlmostEqual(abs(suggest["pitch_deg"]), 4.0, delta=0.5)
        yaw = abs(suggest["yaw_deg"]) % 180.0
        self.assertTrue(min(yaw, 180.0 - yaw) < 2.0, f"yaw suggestion {suggest['yaw_deg']} not axis-aligned")

    def test_transform_levels_normal(self):
        pts = grove_scene(pitch_deg=5.0)
        suggest = pca_suggest(pts)
        R, t = correction_transform(suggest["origin"], suggest["yaw_deg"],
                                    suggest["roll_deg"], suggest["pitch_deg"])
        moved = pts @ R.T + t
        again = pca_suggest(moved)
        self.assertAlmostEqual(abs(again["pitch_deg"]), 0.0, delta=0.8)
        self.assertAlmostEqual(abs(again["roll_deg"]), 0.0, delta=0.8)


class SessionExtrasTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mapmaker-extras-"))
        self.manager = SessionManager(self.tmp)
        self.session = self.manager.create_demo()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_delete_class(self):
        s = self.session
        s.ground()
        g = int(s.ground_mask.sum())
        n0 = len(s.points)
        removed = s.delete_class("ground")
        self.assertEqual(removed, g)
        self.assertEqual(len(s.points), n0 - g)
        self.assertFalse(s.ground_mask.any())

    def test_origin_with_roll_pitch(self):
        s = self.manager.create_demo()
        n0 = len(s.points)
        s.origin(1.0, 2.0, 10.0, roll_deg=1.0, pitch_deg=2.0)
        self.assertEqual(len(s.points), n0)
        self.assertEqual(s.corrections[-1]["roll_deg"], 1.0)

    def test_origin_with_z_shift(self):
        from mapmaker.cloud import correction_transform

        s = self.manager.create_demo()
        z_before = float(np.median(s.points[:, 2]))
        s.origin(0.0, 0.0, 0.0, z=z_before)
        z_after = float(np.median(s.points[:, 2]))
        self.assertAlmostEqual(z_after, 0.0, delta=0.05)
        self.assertEqual(s.corrections[-1]["z"], z_before)
        # transform math: marker point -> world origin including Z
        R, t = correction_transform((1.0, 2.0), 90.0, origin_z=3.0)
        moved = np.array([[1.0, 2.0, 3.0]]) @ R.T + t
        np.testing.assert_allclose(moved[0], [0.0, 0.0, 0.0], atol=1e-9)

    def test_canopy_via_session(self):
        s = self.manager.create_demo()
        s.ground()
        result = s.canopy_remove(cluster_voxel=0.4, default_split=1.5)
        self.assertEqual(result["removed"], 0, "mark action must not delete points")
        self.assertGreater(result["marked"], 0)
        st = s.state()
        self.assertTrue(st["canopy"]["done"])
        self.assertEqual(st["canopy"]["canopy"], result["marked"])
        self.assertEqual(len(s.points), st["points"])
        # canopy layer participates in preview classes (value 2)
        _xyz, cls, n = s.preview()
        self.assertIn(2, set(cls))
        # delete the canopy layer
        removed = s.delete_class("canopy")
        self.assertEqual(removed, result["marked"])
        self.assertIsNone(s.canopy_mask)

    def test_export_excludes_canopy(self):
        import os

        os.environ["MAPMAKER_SKIP_ROS2"] = "1"
        try:
            s = self.manager.create_demo()
            s.ground()
            nonground = int((~s.ground_mask).sum())
            marked = s.canopy_remove(cluster_voxel=0.4, default_split=1.5)["marked"]
            export = s.export(map_id="canopy_field", map_version="v1")
            self.assertEqual(export["result"], "PASS", export["report"])
            # navigable obstacles exclude the canopy
            from mapmaker.pcd_io import read_pcd

            obstacles, _ = read_pcd(s.workdir / export["package_rel"] / export["obstacles"])
            self.assertEqual(len(obstacles), nonground - marked)
            # session cloud is unchanged by export
            self.assertEqual(len(s.points), s.state()["points"])
            # undo removes the canopy marking (snapshot taken before canopy_remove)
            s.undo()
            self.assertIsNone(s.canopy_mask)
        finally:
            os.environ.pop("MAPMAKER_SKIP_ROS2", None)


class CsfGroundTest(unittest.TestCase):
    def test_csf_on_slope(self):
        try:
            import CSF  # noqa: F401
        except ImportError:
            self.skipTest("cloth-simulation-filter 未安装")
        from mapmaker.ground import segment_ground_csf

        pts = grove_scene()
        mask = segment_ground_csf(pts, cloth_resolution=0.7, threshold=0.3)
        z = pts[:, 2]
        ground_frac = mask.mean()
        self.assertGreater(ground_frac, 0.25)
        self.assertLess(ground_frac, 0.75)
        # trunk/canopy points (z well above local ground) must not be called ground
        upper = z > (0.06 * pts[:, 0] + 0.03 * pts[:, 1] + 2.5)
        self.assertLess(mask[upper].mean(), 0.05)


class TopCutAlgorithmsTest(unittest.TestCase):
    def _scene(self):
        rng = np.random.default_rng(7)
        n = 12000
        x = rng.uniform(-10, 10, n)
        y = rng.uniform(-10, 10, n)
        z = rng.normal(0, 0.02, n)
        ground = np.column_stack([x, y, z])
        # a tall, well-supported pillar (0.15..3.2 m, thin column)
        t = rng.uniform(0, 2 * np.pi, 1500)
        r = rng.uniform(0, 0.15, 1500)
        zz = rng.uniform(0.15, 3.2, 1500)
        pillar = np.column_stack([5 + r * np.cos(t), -3 + r * np.sin(t), zz])
        # a floating canopy blob far from any support (3..4.5 m, wide)
        t = rng.uniform(0, 2 * np.pi, 1500)
        r = rng.uniform(0, 1.2, 1500)
        zz = rng.uniform(3.0, 4.5, 1500)
        canopy = np.column_stack([-5 + r * np.cos(t), 4 + r * np.sin(t), zz])
        return np.vstack([ground, pillar, canopy])

    def test_suspend_keeps_pillar_removes_canopy(self):
        from mapmaker.ground import segment_ground_terrain
        from mapmaker.topcut import top_cut

        pts = self._scene()
        gm = segment_ground_terrain(pts, cell=2.0, thickness=0.3)
        keep, stats = top_cut(pts, gm, method="suspend", min_height=1.5,
                              support_radius=0.6, support_depth=2.0, min_support=30)
        kept = pts[keep]
        # pillar top (z>2.5 near x=5,y=-3) must survive
        pillar_top = (np.hypot(kept[:, 0] - 5, kept[:, 1] + 3) < 0.5) & (kept[:, 2] > 2.5)
        self.assertGreater(int(pillar_top.sum()), 100)
        # floating canopy must be gone
        canopy_left = (np.hypot(kept[:, 0] + 5, kept[:, 1] - 4) < 1.6) & (kept[:, 2] > 2.8)
        self.assertLess(int(canopy_left.sum()), 20)
        self.assertGreater(stats["removed"], 1000)

    def test_height_method_still_works(self):
        from mapmaker.ground import segment_ground_terrain
        from mapmaker.topcut import top_cut

        pts = self._scene()
        gm = segment_ground_terrain(pts, cell=2.0, thickness=0.3)
        keep, stats = top_cut(pts, gm, method="height", max_rel_z=2.5)
        self.assertTrue((pts[keep, 2] < 2.6).all())
        self.assertGreater(stats["removed"], 500)


class CanopyMethodsTest(unittest.TestCase):
    def test_width_and_combined(self):
        from mapmaker.ground import segment_ground_terrain

        pts = grove_scene()
        gm = segment_ground_terrain(pts, cell=2.0, thickness=0.3)
        for method in ("valley", "width", "combined"):
            result = separate_canopy(pts, gm, method=method)
            stats = result["stats"]
            self.assertEqual(stats["method"], method)
            self.assertGreater(stats["canopy_points"], 1000, method)
            self.assertGreater(stats["trunk_points"], 1000, method)


class MapPreviewTest(unittest.TestCase):
    def test_preview_generates_png_and_stats(self):
        import tempfile
        import shutil as _shutil

        tmp = Path(tempfile.mkdtemp(prefix="mapmaker-preview-"))
        try:
            mgr = SessionManager(tmp)
            s = mgr.create_demo()
            s.ground()
            out = s.map_preview(resolution=0.2)
            self.assertTrue((s.workdir / out["preview_file"]).is_file())
            st = out["stats"]
            self.assertGreater(st["free_pct"], 0)
            self.assertLessEqual(st["free_pct"] + st["occupied_pct"] + st["unknown_pct"], 100.5)
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)

    def test_obstacle_height_param_affects_occupancy(self):
        import tempfile
        import shutil as _shutil

        tmp = Path(tempfile.mkdtemp(prefix="mapmaker-preview2-"))
        try:
            mgr = SessionManager(tmp)
            s = mgr.create_demo()
            s.ground()
            low = s.map_preview(resolution=0.2, obstacle_min_height=0.05)["stats"]
            high = s.map_preview(resolution=0.2, obstacle_min_height=0.6)["stats"]
            self.assertGreaterEqual(low["occupied_pct"], high["occupied_pct"],
                                    "raising obstacle_min_height must not increase obstacles")
            # resolution affects grid size
            coarse = s.map_preview(resolution=0.4)["stats"]
            fine = s.map_preview(resolution=0.1)["stats"]
            cw = int(coarse["grid"].split("x")[0])
            fw = int(fine["grid"].split("x")[0])
            self.assertGreater(fw, cw)
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)

    def test_z_clip_filters_projection(self):
        import os
        import tempfile
        import shutil as _shutil

        tmp = Path(tempfile.mkdtemp(prefix="mapmaker-zclip-"))
        try:
            mgr = SessionManager(tmp)
            s = mgr.create_demo()
            s.ground()
            full = s.map_preview(resolution=0.2)["stats"]
            # clip away everything above 1m: obstacles must shrink, points drop
            clipped = s.map_preview(resolution=0.2, z_max=1.0)["stats"]
            self.assertLess(clipped["points"], full["points"])
            self.assertLess(clipped["occupied_pct"], full["occupied_pct"])
            # export with the same clip passes and logs z_clip
            os.environ["MAPMAKER_SKIP_ROS2"] = "1"
            s.export(map_id="zclip", map_version="v1", z_max=1.0)
            ops = [h["op"] for h in s.history]
            self.assertIn("z_clip", ops)
        finally:
            os.environ.pop("MAPMAKER_SKIP_ROS2", None)
            _shutil.rmtree(tmp, ignore_errors=True)


class MapOptimizeTest(unittest.TestCase):
    def _grid(self):
        import numpy as np

        occ = np.full((60, 60), 254, np.uint8)  # all free
        occ[:, :5] = 205  # unknown border
        occ[10, 10] = 0  # isolated speckle
        occ[30:35, 30:35] = 0  # a real 5x5 obstacle
        return occ

    def test_opening_and_min_cluster_remove_speckle(self):
        from mapmaker.map_optimize import optimize_occupancy

        occ = self._grid()
        out, stats = optimize_occupancy(occ, 0.1, opening_cells=1)
        self.assertEqual(int(out[10, 10]), 254, "speckle must be freed by opening")
        self.assertGreater(stats["removed_cells"], 0)
        self.assertEqual(int(out[32, 32]), 0, "real block kept by opening")
        out2, _ = optimize_occupancy(occ, 0.1, min_cluster_cells=10)
        self.assertEqual(int(out2[10, 10]), 254, "1-cell cluster removed")
        self.assertEqual(int(out2[32, 32]), 0, "real obstacle kept")

    def test_inflation_grows_obstacles_into_free_only(self):
        from mapmaker.map_optimize import optimize_occupancy

        occ = self._grid()
        out, stats = optimize_occupancy(occ, 0.1, inflation_m=0.3)
        self.assertEqual(int(out[30, 28]), 0, "free cell within 0.3m inflated")
        self.assertGreater(stats["inflated_cells"], 0)
        # unknown cells are never converted into obstacles by inflation
        self.assertEqual(int((out == 0)[:, :5].sum()), int((occ == 0)[:, :5].sum()))

    def test_preview_stats_include_optimize(self):
        import tempfile
        import shutil as _shutil

        tmp = Path(tempfile.mkdtemp(prefix="mapmaker-opt-"))
        try:
            mgr = SessionManager(tmp)
            s = mgr.create_demo()
            s.ground()
            out = s.map_preview(resolution=0.2, map_opts={"inflation_m": 0.3})
            mo = out["stats"]["map_optimize"]
            self.assertIsNotNone(mo)
            self.assertGreater(mo["inflated_cells"], 0)
            base = s.map_preview(resolution=0.2)["stats"]
            self.assertGreaterEqual(out["stats"]["occupied_pct"], base["occupied_pct"])
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)


class MapEditTest(unittest.TestCase):
    def _session(self, tmp):
        mgr = SessionManager(tmp)
        s = mgr.create_demo()
        s.ground()
        return s

    def test_cluster_preview_and_delete(self):
        import tempfile
        import shutil as _shutil

        tmp = Path(tempfile.mkdtemp(prefix="mapmaker-cluster-"))
        try:
            s = self._session(tmp)
            n0 = len(s.points)
            seed = s.points[len(s.points) // 2]
            preview = s.cluster_preview(seed, radius=0.5, min_points=20)
            self.assertGreater(preview["would_remove"], 0)
            removed = s.cluster_delete(seed, radius=0.5, min_points=20)
            self.assertEqual(removed, preview["would_remove"])
            self.assertEqual(len(s.points), n0 - removed)
            # radius is a real knob: tiny radius selects strictly fewer points
            tiny = s.cluster_preview(seed, radius=0.05, min_points=1)["would_remove"]
            self.assertLessEqual(tiny, removed)
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)

    def test_map_edit_paint_erase_reset(self):
        import tempfile
        import shutil as _shutil

        tmp = Path(tempfile.mkdtemp(prefix="mapmaker-mapedit-"))
        try:
            s = self._session(tmp)
            base = s.map_preview(resolution=0.2)["stats"]
            w, h = (int(v) for v in base["grid"].split("x"))
            cells = [(h // 2) * w + (w // 2 + i) for i in range(40)]
            s.map_edit("paint", cells=cells)
            after = s.map_preview(resolution=0.2)["stats"]
            self.assertGreaterEqual(after["occupied_pct"], base["occupied_pct"])
            self.assertGreater(after["edit_cells"]["occ"], 0)
            s.map_edit("erase", cells=cells[:20])
            erased = s.map_preview(resolution=0.2)["stats"]
            self.assertGreater(erased["edit_cells"]["free"], 0)
            # wall line
            s.map_edit("line", line=[[5, 5], [25, 5]], width=3)
            stats = s.map_preview(resolution=0.2)["stats"]
            self.assertGreater(stats["edit_cells"]["occ"], 20)
            s.map_edit("reset")
            reset = s.map_preview(resolution=0.2)["stats"]
            self.assertEqual(reset["edit_cells"]["occ"], 0)
            self.assertEqual(reset["edit_cells"]["free"], 0)
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)

    def test_export_points_to_chosen_path(self):
        import tempfile
        import shutil as _shutil

        tmp = Path(tempfile.mkdtemp(prefix="mapmaker-pcdexp-"))
        try:
            s = self._session(tmp)
            out = s.export_points(path=str(tmp / "sub" / "edited.pcd"))
            self.assertTrue((tmp / "sub" / "edited.pcd").is_file())
            self.assertEqual(out["points"], len(s.points))
            from mapmaker.pcd_io import read_pcd

            pts, _ = read_pcd(tmp / "sub" / "edited.pcd")
            self.assertEqual(len(pts), len(s.points))
            with self.assertRaises(ValueError):
                s.export_points(path=str(tmp / "x.xyz"))
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
