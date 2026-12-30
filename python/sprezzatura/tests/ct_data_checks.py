"""Exercise the private viewer export without a CT archive or a model."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs_tools"))
from real_ct_preview import ROOT, export_ct, viewer_data


class PrivateViewerChecks(unittest.TestCase):
    def test_refuse_public_output_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            with self.assertRaisesRegex(ValueError, "outside Git"):
                export_ct(work, ROOT / "docs")
            (work / "assets/ct").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "outside Git"):
                export_ct(work, work)

    def test_projection_and_missing_samples(self) -> None:
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest("Run this check in the notebook environment")

        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            crop = work / "crop"
            cpu = crop / "cpu"
            prep = cpu / "prepare/complete"
            solve = cpu / "solve/sweep-1"
            partial = work / "partial/sweep-1"
            plan = work / "model/winding/winding-surface"
            bundle = cpu / "products/render/data/tifxyz"
            for path in (prep, solve, partial, plan, bundle / "layers"):
                path.mkdir(parents=True)
            grid = {
                "shape_zyx": [2, 2, 2],
                "spacing_xyz": [1] * 3,
                "origin_xyz": [0] * 3,
            }
            (crop / "cpu-source.json").write_text(json.dumps({"grid": grid}))
            volume = np.arange(8).reshape(2, 2, 2)
            np.save(crop / "ct.npy", volume)
            np.save(prep / "observed.npy", volume > 0)
            np.save(prep / "weights.npy", np.ones_like(volume))
            np.save(prep / "target.npy", np.zeros((*volume.shape, 3)))
            np.save(solve / "field.npy", volume)
            np.save(partial / "field.npy", volume + 1)
            (solve / "receipt.json").write_text('{"relative":0.0}')
            (partial / "receipt.json").write_text('{"relative":1.0}')
            (plan / "winding_tiles.json").write_text('{"tiles":[{"path":"test.npz"}]}')
            np.savez(plan / "test.npz", surface_prob=volume / 8)
            (crop / "cpu-audit.json").write_text('{"max_error_sheets":0.003}')
            (crop / "cpu-audit-result.json").write_text(
                '{"max_error_sheets":0.002,"max_stretch":1,"unobserved_centers":1}'
            )
            (bundle / "meta.json").write_text(
                '{"shape_yx":[1,3],"voxel_um":1,"output_origin_xyz_um":[0,0,0]}'
            )

            def save(name: str, values: list[float]) -> None:
                Image.fromarray(np.array([values], dtype=np.float32)).save(
                    bundle / (name + ".tif")
                )

            save("mask", [0, 1, 1])
            save("x", [-1, 0.5, 1])
            save("y", [-1, 0.25, 1])
            save("z", [-1, 0.75, 1])
            for i in range(3):
                save(f"layers/{i:04}", [np.nan, 0, np.nan])
                save(f"layers/{i:04}-mask", [0, 1, 0])
            data = viewer_data(work)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["review"], [0, 1])
            self.assertEqual(data["covered"], [0, 1, 1])
            self.assertEqual(data["valid"][0], [0, 1, 0])
            self.assertEqual(data["layers"][0], [None, 0, None])
            self.assertEqual(data["xyz"], [None] * 3 + [0.5, 0.25, 0.75, 1, 1, 1])
            self.assertEqual(data["values"], [None, 4, 7])
            self.assertEqual(data["prob"][7], 0.875)
            self.assertEqual(data["target"], [0] * 8)
            self.assertEqual(data["partial"][7], 8)
            self.assertEqual(data["weights"][0], 1)
            self.assertEqual(data["observed"][0], 0)
            save("layers/0001-mask", [0, 1, 1])
            with self.assertRaisesRegex(ValueError, "mask"):
                viewer_data(work)


if __name__ == "__main__":
    unittest.main()
