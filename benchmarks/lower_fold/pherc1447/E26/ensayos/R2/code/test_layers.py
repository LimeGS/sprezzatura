import unittest

import numpy as np

from lift import neighbors, walk
from refine_obj import refine


class Layers(unittest.TestCase):
    def test_walk_overlapping_but_distinct(self):
        # Two squares with identical UVs and disjoint vertex IDs.
        f = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]])
        uv = np.tile([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], (2, 1))
        matrix = np.linalg.inv(
            np.concatenate((uv[f], np.ones((4, 3, 1))), 2).transpose(0, 2, 1)
        )
        p = np.tile([0.2, 0.1, 1.0], (3, 1))
        q = np.array([[0.8, 0.8, 1.0], [0.8, 0.8, 1.0], [1.2, 0.4, 1.0]])
        out = walk(np.array([0, 2, 2]), p, q, matrix, neighbors(f))
        np.testing.assert_array_equal(out, [1, 3, -1])

    def test_interior_and_edge(self):
        z = {
            "tri": np.array([[0, 1, 2]]),
            "xyz_vox": np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]),
            "sample_xyz_vox": np.array([[1.0, 1.0, 0.0]]),
            "source_face": np.array([0]),
            "shape_yx": np.array([4, 4]),
            "offsets": np.r_[np.zeros(6, dtype=int), np.ones(11, dtype=int)],
            "uv_um": np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]]) * 8.64,
        }
        xyz, faces, _, parent, idx, stats = refine(z)
        self.assertEqual(len(faces), 3)
        np.testing.assert_array_equal(parent, [0, 0, 0])
        np.testing.assert_array_equal(xyz[idx], z["sample_xyz_vox"])
        self.assertLess(stats["max_abs_area_error_vox2"], 1e-10)
        z["offsets"] = np.r_[np.zeros(2, dtype=int), np.ones(15, dtype=int)]
        z["sample_xyz_vox"] = np.array([[1.0, 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "on-edge"):
            refine(z)
