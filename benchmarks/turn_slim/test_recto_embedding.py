"""Run python benchmarks/turn_slim/test_recto_embedding.py."""

import unittest

import numpy as np
from recto_centroid import centers
from recto_embedding import verify


class UVTest(unittest.TestCase):
    def test_sweep(self):
        t = np.array([[0, 1, 2], [0, 2, 3]])
        square = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
        result = verify(square, t)
        self.assertEqual(result["positive_faces"], 2)
        self.assertEqual(result["boundary_edges"], 4)
        both = np.vstack((t, t + 4))
        for other in [square, square + 1, square * 0.5 + 0.25]:
            with self.assertRaises(ValueError):
                verify(np.vstack((square, other)), both)
        verify(np.vstack((square, square + [0.0, 4.0])), both)
        for bad in [t[:, ::-1], np.vstack((t, t)), t - 1]:
            with self.assertRaises(ValueError):
                verify(square, bad)

    def test_exact_small_orientation(self):
        tri = np.array([[0, 1, 2]])
        u = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, np.nextafter(1.0, 2.0)]])
        self.assertEqual(verify(u, tri)["exact_orientation_fallbacks"], 1)
        with self.assertRaises(ValueError):
            verify(u, tri[:, ::-1])

    def test_center(self):
        x = np.eye(3)
        tri = np.array([[0, 1, 2]])
        p, n = centers(x, x, tri)
        np.testing.assert_allclose(p, 1 / 3)
        np.testing.assert_allclose(n, 1 / np.sqrt(3))
        with self.assertRaises(ValueError):
            centers(x, 2 * x, tri)


if __name__ == "__main__":
    unittest.main()
