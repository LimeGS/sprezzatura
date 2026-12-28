"""Small controls for native XYZ order, persistence, and mesh chord handling."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fibre import angle, prepare
from sites import exact_ct, membership


class TestLines(unittest.TestCase):
    def test_line_and_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            origin = np.array([2350, 3320, 20270])
            (folder / "frame.json").write_text(
                json.dumps({"ct_origin_xyz": origin.tolist()})
            )
            z, y, x = np.mgrid[-15:16, -15:16, -15:16]
            for i, sq in enumerate((z * z + y * y, z * z + x * x, x * x + y * y)):
                raw = (20 + 190 * np.exp(-sq / 4)).astype("u1")
                np.save(folder / "ct.npy", raw)
                a = exact_ct(folder, origin + 15)
                self.assertTrue(a["persistent"])
                self.assertGreater(abs(a["xyz_direction"][i]), 0.999)
            np.save(folder / "ct.npy", np.ones_like(z, "u1"))
            self.assertFalse(exact_ct(folder, origin + 15)["identifiable"])

    def test_plane_angles(self):
        x = np.array([1.0, 0, 0])
        self.assertAlmostEqual(angle(x, -x), 90.0)
        self.assertAlmostEqual(angle(x, [0.0, 1.0, 0.0]), 0.0)
        self.assertAlmostEqual(angle(x, [0.5, 0.5**0.5, 0.5]), 30.0)

    def test_masks_and_applied_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            y, x = np.indices((25, 25)).reshape(2, -1)
            pts = np.stack([x, y, x * 0 + 20], axis=1).astype("f4")
            n = np.broadcast_to([0.0, 0.0, 1.0], pts.shape)
            np.savez(folder / "90.npz", row=y, col=x, old_xyz=pts, normals=n)
            i = (y == 12) & (x == 12)
            np.savez(
                folder / "accepted90.npz",
                row=y[i],
                col=x[i],
                old_xyz=pts[i],
                new_xyz=pts[i] + [0, 0, 0.25],
            )
            data = prepare(folder, folder, 90)
            j = (data["row"] == 12) & (data["col"] == 12)
            np.testing.assert_allclose(data["xyz"][j], [[12, 12, 20.25]])
            np.testing.assert_allclose(data["mesh6"][j], [[0, 0, 1]])
            valid = ~((y == 12) & (x == 11))
            np.savez(
                folder / "90.npz",
                row=y[valid],
                col=x[valid],
                old_xyz=pts[valid],
                normals=n[valid],
            )
            data = prepare(folder, folder, 90)
            self.assertFalse(((data["row"] == 12) & (data["col"] == 12)).any())

    def test_independent_windows(self):
        pts = {
            "row": np.array([0, 0, 30]),
            "col": np.array([20, 0, 0]),
            "xyz": np.array([[0, 0, 20], [0, 30, 0], [0, 0, 0]]),
        }
        g = membership(pts, 0, 0, [0, 0, 0])
        self.assertEqual(g["uv_disc"].tolist(), [True, True, False])
        self.assertEqual(g["ct_ball"].tolist(), [True, False, True])
        self.assertEqual(g["both"].tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
