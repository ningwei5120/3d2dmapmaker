import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from mapmaker.navmap import read_pgm
from mapmaker.pcd_io import read_pcd, write_pcd
from mapmaker.pipeline import ProcessConfig, run_pipeline
from mapmaker.scene import synthetic_scan


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="mapmaker-test-"))
        scan = cls.tmp / "scan.pcd"
        write_pcd(scan, synthetic_scan())
        cls.pkg = cls.tmp / "pkg"
        config = ProcessConfig(
            map_id="test_field",
            map_version="v1",
            delete_masks=[{"type": "box", "min": [-12, -12, 6.5], "max": [12, 12, 9]}],
        )
        cls.result = run_pipeline(scan, cls.pkg, config)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_validation_passes(self):
        self.assertEqual(self.result["result"], "PASS", self.result["report"])

    def test_draft_assets(self):
        meta = yaml.safe_load((self.pkg / "metadata.yaml").read_text())
        self.assertEqual(meta["schema_version"], 1)
        self.assertEqual(meta["frame_id"], "map")
        self.assertEqual(meta["assets"]["navigation_map"], "nav/map.yaml")
        self.assertEqual(meta["assets"]["localization_map"], "localization/map.pcd")
        self.assertTrue((self.pkg / "localization/map.pcd").is_file())

    def test_bbs_assets_registered(self):
        meta = yaml.safe_load((self.pkg / "metadata.yaml").read_text())
        self.assertEqual(meta["assets"]["relocalization_assets"], "relocalization_assets")
        assets = self.pkg / "relocalization_assets"
        self.assertTrue((assets / "polar_context.db").is_file())
        self.assertTrue((assets / "polar_context.yaml").is_file())
        self.assertTrue((assets / "global_map_downsampled.pcd").is_file())
        self.assertTrue((assets / "relocalization_assets.yaml").is_file())
        self.assertGreater(len(list((assets / "voxelmaps_coords").glob("*.pcd"))), 0)

    def test_layers_share_grid(self):
        dims = set()
        for name in ("map.pgm", "elevation.pgm", "slope.pgm", "obstacle.pgm"):
            w, h, maxval, payload = read_pgm(self.pkg / "nav" / name)
            self.assertEqual(maxval, 255)
            self.assertEqual(payload.size, w * h)
            dims.add((w, h))
        self.assertEqual(len(dims), 1)

    def test_pgm_semantics(self):
        _, _, _, payload = read_pgm(self.pkg / "nav" / "map.pgm")
        self.assertTrue((payload <= 64).any(), "no occupied cells")
        self.assertTrue((payload >= 250).any(), "no free cells")
        map_yaml = yaml.safe_load((self.pkg / "nav/map.yaml").read_text())
        self.assertLessEqual(map_yaml["free_thresh"], 50.0 / 255.0)
        self.assertLess(map_yaml["free_thresh"], map_yaml["occupied_thresh"])
        self.assertEqual(len(map_yaml["origin"]), 3)

    def test_manual_delete_applied(self):
        points, _ = read_pcd(self.pkg / "localization/map.pcd")
        self.assertLess(points[:, 2].max(), 6.5)

    def test_validation_report_file(self):
        report = yaml.safe_load((self.pkg / "validation_report.yaml").read_text())
        self.assertEqual(report["result"], "PASS")
        for key in ("navigation_map", "localization_map", "polar_context", "bbs_assets"):
            self.assertEqual(report["checks"][key], "PASS")

    def test_negative_case_unknown_as_free(self):
        from mapmaker.validate import validate_map_package

        bad = self.tmp / "bad_pkg"
        shutil.copytree(self.pkg, bad)
        map_yaml_path = bad / "nav" / "map.yaml"
        cfg = yaml.safe_load(map_yaml_path.read_text())
        cfg["free_thresh"] = 0.3
        map_yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        report = validate_map_package(bad)
        self.assertEqual(report["result"], "FAIL")
        self.assertEqual(report["checks"]["navigation_map"], "FAIL")


if __name__ == "__main__":
    unittest.main()
