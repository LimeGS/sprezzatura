"""Exercise physical rollback without using CT targets to select vertices."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from recto_gate import library
from recto_rollback import rollback


class RollbackTest(unittest.TestCase):
    def test_restore_lost_rays(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            base = path / "fixture"
            triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f8")
            points = np.vstack(
                [triangle, triangle + [0, 0, 12.4], triangle + [55, 0, 0]]
            )
            faces = np.arange(9, dtype="<i4").reshape(-1, 3)
            rays = np.tile(np.array([0, 0, 1, -3, -3.5, 0.1], dtype="<f8"), (9, 1))
            points.tofile(base.with_suffix(".pos"))
            faces.tofile(base.with_suffix(".tri"))
            rays.tofile(base.with_suffix(".rays"))
            update = np.tile([-0.6, 0.7, 0.8], (9, 1))
            update[:3, 0] = 0.6
            source = base.with_suffix(".npy")
            np.save(source, update)
            out = path / "result"
            trace = rollback(base, source, out, library())
            self.assertTrue(trace["accepted"])
            self.assertEqual(
                trace["rounds"][0],
                {"vertex_losses": 6, "centroid_losses": 2, "restored": 6},
            )
            self.assertEqual(len(trace["rounds"]), 2)
            expected = update.copy()
            expected[:6, 0] = 0
            np.testing.assert_array_equal(np.load(out / "shift.npy"), expected)
            for file in ["vertex.json", "centroid.json"]:
                self.assertTrue(json.loads((out / file).read_text())["pass"])


if __name__ == "__main__":
    unittest.main()
