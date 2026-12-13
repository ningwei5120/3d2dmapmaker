import unittest

import numpy as np

from mapmaker.visibility import FREE, OCCUPIED, UNKNOWN, interior_fill, ray_fill


class InteriorFillTest(unittest.TestCase):
    def test_enclosed_hole_filled_border_unknown_kept(self):
        occ = np.full((12, 12), UNKNOWN, np.uint8)
        occ[2:10, 2:10] = FREE
        occ[5:7, 5:7] = UNKNOWN  # enclosed hole inside free region
        filled_grid, filled = interior_fill(occ)
        self.assertEqual(filled, 4)
        self.assertTrue((filled_grid[5:7, 5:7] == FREE).all())
        self.assertTrue((filled_grid[0, :] == UNKNOWN).all(), "border unknown must stay unknown")

    def test_pocket_walled_off_from_free_not_filled(self):
        occ = np.full((12, 12), UNKNOWN, np.uint8)
        occ[4:9, 4:9] = OCCUPIED  # 3x3 wall ring... fill ring cells
        occ[5:8, 5:8] = OCCUPIED
        occ[6, 6] = UNKNOWN  # 1-cell pocket fully enclosed by obstacles
        filled_grid, filled = interior_fill(occ)
        self.assertEqual(filled, 0)
        self.assertEqual(filled_grid[6, 6], UNKNOWN)

    def test_no_unknown_noop(self):
        occ = np.full((6, 6), FREE, np.uint8)
        filled_grid, filled = interior_fill(occ)
        self.assertEqual(filled, 0)
        self.assertTrue((filled_grid == FREE).all())


class RayFillTest(unittest.TestCase):
    def test_rays_fill_up_to_wall(self):
        occ = np.full((24, 24), UNKNOWN, np.uint8)
        occ[:, 17] = OCCUPIED  # vertical wall blocks +x rays
        occ[12, 20] = OCCUPIED  # keep marker beyond the wall for sanity
        filled_grid, filled = ray_fill(
            occ, [(0.5, 0.5)], resolution=1.0, origin=(0.0, 0.0),
            max_range=30.0, angle_step_deg=10.0,
        )
        self.assertGreater(filled, 0)
        self.assertEqual(filled_grid[0, 12], FREE, "cell before wall must be free")
        self.assertEqual(filled_grid[0, 17], OCCUPIED, "wall unchanged")
        self.assertEqual(filled_grid[12, 20], OCCUPIED, "behind wall untouched")
        self.assertEqual(filled_grid[0, 20], UNKNOWN, "cells beyond wall stay unknown")

    def test_trajectory_loader(self):
        import tempfile
        from pathlib import Path

        from mapmaker.visibility import load_trajectory

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "poses.txt"
            p.write_text("# x y yaw\n1.0 2.0 0.5\n3.5,4.5\n", encoding="utf-8")
            poses = load_trajectory(p)
        np.testing.assert_allclose(poses[0], [1.0, 2.0, 0.5])
        np.testing.assert_allclose(poses[1], [3.5, 4.5, 0.0])


if __name__ == "__main__":
    unittest.main()
