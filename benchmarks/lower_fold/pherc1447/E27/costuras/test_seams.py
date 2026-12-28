"""Regression tests for the geometric, topological and sample-preservation claims."""

import unittest
from pathlib import Path

import numpy as np

from align import numerical
from baseline import directional, read, reciprocal
from continuity import measure
from corners import valid_link
from partition import cut
from stitch import twins


class SeamRegression(unittest.TestCase):
    def test_midpoint_distance_and_tie(self):
        a = np.array([[[0.0, 0, 0], [2.0, 0, 0]]])
        b = a + np.array([0.0, 3, 0])
        self.assertEqual(directional(a, b)["max_vox"], 3.0)
        self.assertEqual(directional(a, b)["length_over_2vox"], 2.0)
        i, j = reciprocal(a[0], a[0, [0, 0, 1]])
        np.testing.assert_array_equal(i, [1])
        np.testing.assert_array_equal(j, [2])

    def test_three_plane_indexed_cut(self):
        p = np.array(
            [[-1.0, -1.0, -0.8], [1.0, -1.0, 0.1], [1.0, 1.0, 0.75], [-1.0, 1.0, -0.1]]
        )
        t = np.array([[0, 1, 2], [0, 2, 3]], "i4")
        q, f, local, label, parent, record = cut(
            p, t, p[:, :2], np.array([0.13, -0.07, 0.0])
        )
        np.testing.assert_array_equal(q[: len(p)], p)
        np.testing.assert_allclose(q[f][:, :, :2], local, atol=1e-14)
        self.assertEqual(set(parent), {0, 1})
        self.assertGreater(len(set(label)), 3)
        self.assertEqual(len(record), 3)
        self.assertLess(max(r["max_area_vector_error_vox2"] for r in record), 1e-12)

    def test_twin_requires_two_reversed_edges_not_just_a_neighbour(self):
        p = np.array([[1.0, 1, 1], [2.0, 1, 1], [2.0, 1, 1], [1.0, 1, 1]])
        for edge, owner, expected in [
            ([[0, 1], [2, 3]], [0, 1], True),
            ([[0, 1], [3, 2]], [0, 1], False),
            ([[0, 1], [2, 3]], [1, 1], False),
            ([[0, 1], [2, 3], [2, 3]], [0, 1, 2], False),
        ]:
            _, _, bad = twins(p, np.array(edge), np.array(owner))
            self.assertEqual(not bad.any(), expected)

    def test_ulp_chain_is_rejected(self):
        a = np.ones((3, 3))
        a[1, 0] += np.spacing(1.0)
        a[2, 0] += 2 * np.spacing(1.0)
        with self.assertRaises(ValueError):
            numerical(a, np.arange(3))
        self.assertEqual(numerical(a, np.arange(2)), 1)
        np.testing.assert_array_equal(a[0], a[1])

    def test_nonmanifold_fan_rejected(self):
        self.assertTrue(valid_link([(0, 1), (1, 2), (2, 0)]))
        self.assertTrue(valid_link([(0, 1), (1, 2)]))
        self.assertFalse(valid_link([(0, 1), (2, 3)]))
        self.assertFalse(valid_link([(0, 1), (1, 2), (1, 3)]))
        self.assertFalse(valid_link([(0, 1), (1, 0)]))

    def test_linear_metric(self):
        p = np.array([[[0.0, 0, 0], [2.0, 0, 0], [1.0, 1, 0]]])
        _, twice, err = measure(p, p[:, :, :2] * 1.25)
        self.assertEqual(twice[0], 2.0)
        self.assertAlmostEqual(err[0], 0.25)

    def test_replayed_pilot_evidence(self):
        for tag in ("AB90", "AB91", "CD90", "CD91"):
            with self.subTest(tag=tag):
                result = read(Path("audit-" + tag + ".json"))
                c = read(Path("corners-" + tag + ".json"))
                seam = read(Path("stitch-" + tag + ".json"))
                domain = read(Path("partition-" + tag + ".json"))
                profile = read(Path("continuity-" + tag + ".json"))
                self.assertEqual(len(domain["final"]), 3)
                self.assertEqual(
                    sum(r["unpaired"] + r["crossings"] for r in domain["final"]), 0
                )
                self.assertAlmostEqual(
                    domain["source_area_vox2"], domain["area_vox2"], places=7
                )
                self.assertGreater(seam["paired_core"], 0)
                self.assertEqual(seam["unmatched_guard"], 0)
                self.assertEqual(result["border"]["unpaired_new"], 0)
                self.assertEqual(result["border"]["inherited_broken"], 0)
                self.assertEqual(result["area"]["flipped"], 0)
                self.assertEqual(result["area"]["lost_over_2vox_mm2"], 0)
                self.assertLessEqual(result["area"]["vertex_shift_vox"]["maximum"], 1.0)
                self.assertEqual(result["crossings"]["new"], 0)
                self.assertEqual(result["crossings"]["different_tiles"], 0)
                self.assertGreater(c["three_or_more_tiles"], 0)
                self.assertEqual(c["bad_links"], 0)
                self.assertEqual(profile["ct"]["gap_after"]["maximum"], 0.0)
                self.assertEqual(
                    profile["ct"]["samples_per_side"], 3 * seam["paired_core"]
                )
                self.assertEqual(read(Path("between-" + tag[:2] + ".json"))["pairs"], 0)


if __name__ == "__main__":
    unittest.main()
