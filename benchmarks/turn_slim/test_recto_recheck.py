"""Independent numerical checks for the whole-turn replay."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from recto_preservation import digest
from recto_recheck import recheck, svd


class RecheckTest(unittest.TestCase):
    def test_svd(self):
        xyz = np.array([[[1.0, 1.0, 0.0], [1.0, 1.0, 2.0], [1.0, 4.0, 1.0]]])
        uv = np.array([[[0.0, 0.0], [1.0, 0.0], [0.5, 6.0]]])
        s, n = svd(xyz, uv)
        np.testing.assert_allclose(s, [[2.0, 0.5]])
        np.testing.assert_allclose(n, [[-6.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            svd(xyz * 0, uv)

    def test_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prefix = root / "turn"
            safe = root / "safe"
            final = root / "final"
            safe.mkdir()
            final.mkdir()
            xyz = np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f8"
            )
            xyz.tofile(prefix.with_suffix(".pos"))
            xyz[:, :2].tofile(prefix.with_suffix(".uv"))
            np.array([[0, 1, 2]], dtype="<i4").tofile(prefix.with_suffix(".tri"))
            np.tile(
                np.array([0.0, 0.0, 1.0, -1.0, -1.0, 0.0], dtype="<f8"), (3, 1)
            ).tofile(prefix.with_suffix(".rays"))
            shift = np.zeros((3, 3))
            np.save(safe / "shift.npy", shift)
            hashes = {
                k: digest(prefix.with_suffix("." + k)) for k in ("tri", "rays", "pos")
            }
            hashes["shift"] = digest(safe / "shift.npy")
            for name, field in [("vertex", "hashes"), ("centroid", "sha256")]:
                (safe / (name + ".json")).write_text(
                    json.dumps({"pass": True, field: hashes})
                )
            shift[:, 1:] = 0.25
            np.save(final / "shift.npy", shift)
            np.save(final / "fit.npy", np.zeros(1))
            args = prefix, prefix.with_suffix(".uv"), safe, final
            r = recheck(*args)
            self.assertTrue(
                r["physical_and_embedding_checks"] and r["within_one_percent"]
            )
            shift[0, 0] = 1e-14
            np.save(final / "shift.npy", shift)
            with self.assertRaises(ValueError):
                recheck(*args)


if __name__ == "__main__":
    unittest.main()
