"""Run with the installed science wheels and pinned AFV dependency."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qualification import operation_science as ops


class TileProduct(unittest.TestCase):
    def test_reopen_and_reject_corruption(self):
        ops.installed()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = root / "plan"
            suite = ops.Replay()
            ops.tiles(suite.run, root)
            evidence = suite.rows["scroll tiles"]["evidence"]
            self.assertEqual(evidence["observed_nodes"], 3840)
            self.assertEqual(evidence["sheet_centres"], 1280)
            tile = plan / "tiles/000-000-000"
            report = tile / "FIELD.json"
            checkpoint = tile / "field/CHECKPOINT.json"
            doc = ops.read(checkpoint)
            record = doc["chunks"]["0-0-0"]
            payload = checkpoint.parent / record["path"]

            frame = ops.read(root / "tiles.json")["frame"]

            def verify():
                return ops.tile_product(plan, (16, 16, 20), [9.6] * 3, frame)

            original = payload.read_bytes()
            payload.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "chunk hash"):
                verify()
            payload.write_bytes(original)
            with np.load(payload) as archive:
                arrays = dict(archive)

            # Even consistent hashes cannot certify a different support or sheet.
            def replace(**changes):
                np.savez(payload, **(arrays | changes))
                record.update(sha256=ops.sha(payload), bytes=payload.stat().st_size)
                ops.write(checkpoint, doc)
                field = ops.read(report)
                field["checkpoint_sha256"] = ops.sha(checkpoint)
                ops.write(report, field)

            replace()
            self.assertEqual(verify()["sheet_centres"], 1280)
            replace(observed=np.zeros_like(arrays["observed"]))
            with self.assertRaises(AssertionError):
                verify()
            delta = arrays["delta"].copy()
            delta[:, :, 16:] += 1
            replace(delta=delta)
            with self.assertRaisesRegex(AssertionError, "sheet assignment"):
                verify()
            shifted = arrays["delta"].copy()
            shifted[1, 1, :] += 1
            replace(delta=shifted)
            with self.assertRaisesRegex(AssertionError, "sheet assignment"):
                verify()
            # Preserve the support, X ordering and every centre, but change
            # a single non-centre node and rehash the entire product.
            damaged = arrays["delta"].copy()
            damaged[1, 1, 5] += 0.001
            replace(delta=damaged)
            with self.assertRaisesRegex(AssertionError, "global residual"):
                verify()
            doc["identity"]["rtol"] = 1e-3
            replace()
            with self.assertRaisesRegex(AssertionError, "tolerance"):
                verify()
            doc["identity"]["rtol"] = 1e-6
            replace()
            check = verify()["independent_residual"]
            self.assertTrue(check["global_converged"])
            self.assertFalse(check["physical_acceptance"])
            self.assertEqual(check["free_nodes"], 5119)
            self.assertLessEqual(check["relative_residual"], 1e-6)
            payload.unlink()
            with self.assertRaises((OSError, ValueError)):
                verify()


if __name__ == "__main__":
    unittest.main()
