"""Run with python benchmarks/turn_slim/recto_preservation_test.py."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from recto_preservation import audit, reference


class RectoTest(unittest.TestCase):
    def test_half_height(self):
        profiles = np.full((5, 31), 30.0)
        profiles[0, 13:18] = 130.0
        profiles[1, 12:15] = profiles[1, 16:19] = 130.0
        profiles[2, 14:17] = 81.0
        profiles[3, 12:19] = 62.0
        profiles[3, 13:18] = 90.0
        profiles[4, 14:16] = 160.0
        x = reference(profiles)
        np.testing.assert_allclose(x[0], [2.5, 2.5])
        np.testing.assert_allclose(x[2], [1.5, 2 - 50 / 51])
        self.assertTrue(np.isnan(x[[1, 4]]).all())

    def test_orientation_and_preservation(self):
        with tempfile.TemporaryDirectory() as temp:
            roots = [Path(temp) / v for v in ("base", "a", "b")]
            for root in roots:
                d = root / "case"
                (d / "tifxyz/layers").mkdir(parents=True)
                for f in [
                    "mask",
                    "x",
                    "y",
                    "z",
                    "normal-x",
                    "normal-y",
                    "normal-z",
                    "layers/0000",
                    "layers/0000-mask",
                ]:
                    (d / "tifxyz" / (f + ".tif")).write_bytes(b"pixel")
                np.save(d / "mask.npy", np.array([[True, True]]))
                np.save(d / "xyz.npy", np.array([[[16.0, 1.0, 1.0], [16.0, 2.0, 1.0]]]))
                np.save(d / "normals.npy", np.array([[[1.0, 0, 0], [-1.0, 0, 0]]]))
            w = np.indices((3, 4, 33))[-1].astype(float)
            np.save(roots[0] / "w.npy", w)
            np.save(
                roots[0] / "ct.npy",
                np.where((w >= 15) & (w < 20), 130, 30).astype("uint8"),
            )
            grid = {"origin_xyz": [0, 0, 0], "spacing_xyz": [1, 1, 1]}
            (roots[0] / "case.json").write_text(
                json.dumps(
                    {
                        "sheet_lock": {"surface_side": "recto"},
                        "grid": grid,
                        "ct_grid": grid,
                        "ct": "ct.npy",
                        "field": "w.npy",
                    }
                )
            )
            result = audit(roots[0], roots[1:])
            self.assertEqual(result["crops"]["case"]["reoriented_to_plus_W"], 1)
            self.assertEqual(result["pooled"]["half_height"]["mae_vox"], 1.5)
            self.assertEqual(result["pooled"]["assessed"], 2)
            (roots[1] / "case/tifxyz/layers/0000.tif").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed sampler"):
                audit(roots[0], roots[1:])


if __name__ == "__main__":
    unittest.main()
