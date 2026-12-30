"""Subpixel coverage and anchor controls."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from patch_raster import covered, supplement


class RasterTest(unittest.TestCase):
    def test_centers(self):
        # Lattice points strictly inside count. Edge-only contacts do not.
        uv = np.array(
            [
                [[0, 0], [1, 0], [0, 1]],
                [[0, 0], [2, 0], [0, 2]],
                [[0, 0], [3, 0], [0, 3]],
                [[-0.2, -0.2], [0.6, -0.2], [-0.2, 0.6]],
                [[2.1, 0], [2.2, 0], [2.1, 700]],
                [[-1, 2.01], [15, 2.01], [11, 2.07]],
            ],
            float,
        )
        np.testing.assert_array_equal(covered(uv), [0, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(covered(uv + np.array([-194, 317])), covered(uv))
        with self.assertRaises(ValueError):
            covered(uv[:, ::-1])
        with self.assertRaises(ValueError):
            covered(uv * np.nan)

    def test_exhaustive(self):
        rng = np.random.default_rng(2101)
        uv = rng.uniform(-8, 8, (3000, 3, 2))
        swap = np.linalg.det(uv[:, 1:] - uv[:, :1]) < 0
        uv[swap] = uv[swap, ::-1]
        i, j = np.indices((17, 17)) - 8
        points = np.column_stack([i.ravel(), j.ravel()])
        a, b = (np.roll(uv, -1, axis=1) - uv).transpose(2, 0, 1)
        expected = np.zeros(len(uv), bool)
        for x, y in points:
            expected |= (a * (y - uv[:, :, 1]) > b * (x - uv[:, :, 0])).all(1)
        np.testing.assert_array_equal(covered(uv), expected)

    def test_supplement(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            prefix = folder / "s"
            xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [1.0, 1, 0]])
            xyz.tofile(folder / "s.pos")
            n = np.tile([0.0, 0, 1.0, 0, 0, 0], (4, 1))
            n.tofile(folder / "s.rays")
            np.array([[0, 1, 2], [2, 1, 3]], dtype="i4").tofile(folder / "s.tri")
            np.arange(31 * 4, dtype="f4").reshape(-1, 31).tofile(folder / "s.ct")
            np.save(folder / "shift.npy", np.tile([-0.5, 0.0, 0.0], (4, 1)))
            np.save(
                folder / "uv.npy",
                np.array([[0, 0], [1, 0], [0, 1], [0, 4], [4, 0], [4, 4]], float),
            )
            np.save(folder / "tri.npy", np.arange(6, dtype="i4").reshape(2, 3))
            np.save(folder / "index.npy", np.array([0, 1, 2, 2, 1, 3], dtype="i4"))
            np.save(folder / "chart.npy", np.asarray([0, 1], dtype="i4"))
            out = folder / "anchor.npz"
            report = supplement(
                prefix, folder / "s.ct", folder / "shift.npy", folder, out
            )
            self.assertEqual(report["anchors"], 1)
            self.assertEqual(report["faces"], 2)
            self.assertEqual(report["center_hit_area_fraction"], 0.5)
            with np.load(out, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["face"], [0])
                np.testing.assert_array_equal(data["chart"], [0])
                np.testing.assert_allclose(data["uv"], [[1 / 3, 1 / 3]])
                np.testing.assert_allclose(data["xyz"], [[1 / 3, 1 / 3, -0.5]])
                np.testing.assert_allclose(data["stack"], [np.arange(2, 29) + 30.5])


if __name__ == "__main__":
    unittest.main()
