"""Synthetic checks for CT orientation, XYZ storage and mutual exclusion."""

import unittest

import numpy as np

import joint


class TestJoint(unittest.TestCase):
    def test_xyz(self):
        z, y, x = np.indices((16, 13, 10))
        vol = (10 * z + 2 * y + x).astype("u1")
        self.assertAlmostEqual(
            float(joint.sample(vol, np.array([[4.5, 1, 3.25]]))[0]), 39
        )

    def test_bands(self):
        p = np.zeros((4, 31))
        p[:, 12:19] = 120
        p[1, :] = 120
        p[2, 10] = 150
        p[3, 13:17] = 0
        x, ok = joint.profile_edges(p)
        self.assertEqual(ok.tolist(), [True, False, False, False])
        self.assertAlmostEqual(float(x[0]), -3.5)

    def test_root_and_sign(self):
        q = np.array([[21.0, 22.0, 17.5]], "f4")
        z, _y, _x = np.indices((24, 24, 24))
        field = ((-90.125 + (z * 2 - 20) * 0.07) * 1.016).astype("f4")
        ct = np.zeros((48, 48, 48), "u1")
        ct[17:24, :, :] = 120
        zero = np.zeros(3, "f4")
        axis = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 48.0]])
        p, n, nr, nb = joint.proposals(q, 90, field, ct, zero, zero, axis)
        self.assertEqual((nr, nb), (1, 1))
        self.assertGreater(n[0, 2], 0.99)
        self.assertAlmostEqual(p[0, 2], 16.5, delta=0.1)
        ct[:] = 0
        np.testing.assert_equal(
            joint.proposals(q, 90, field, ct, zero, zero, axis)[0], q
        )

    def test_perimeter_and_missing_uv(self):
        y, x = np.indices((7, 7))
        q = np.stack([x + 9.0, y + 9.0, x * 0.0 + 12.0], axis=-1).reshape(-1, 3)
        # The hole at (2,2) freezes its immediate neighbors.
        ix = np.arange(49) != 16
        a = {
            "row": y.ravel()[ix],
            "col": x.ravel()[ix],
            "old_xyz": q[ix],
            "control_xyz": q[ix] + [0.0, 0.0, 0.05],
        }
        joint.perimeter(a, np.zeros(3), (24, 24, 24), 7.0)
        moved = (a["control_xyz"] != a["old_xyz"]).any(1)
        self.assertEqual(moved.sum(), 16)
        self.assertTrue(np.all((a["row"][moved] > 0) & (a["col"][moved] > 0)))
        # Any approach to the CT crop boundary must be rejected.
        a["control_xyz"][:, 2] = 5.0
        joint.perimeter(a, np.zeros(3), (24, 24, 24), 7.0)
        np.testing.assert_equal(a["old_xyz"], a["control_xyz"])

    def test_boundary_band(self):
        p = np.zeros((2, 31))
        p[0, 1:18] = 120
        p[1, 10:30] = 120
        _, ok = joint.profile_edges(p)
        self.assertFalse(ok.any())

    def test_fold_guard(self):
        y, x = np.indices((3, 3))
        q = np.stack((x, y, 0 * x), axis=-1).reshape(-1, 3).astype(float)
        a = {"row": y.ravel(), "col": x.ravel(), "old_xyz": q, "control_xyz": q.copy()}
        a["control_xyz"][4, 0] = 3
        self.assertEqual(joint.guard(a), 1)
        np.testing.assert_equal(a["control_xyz"], q)
        self.assertEqual(joint.diagnose(dict(a, new_xyz=q))["new_xyz"]["count"], 8)

    def test_pair(self):
        def item(x, y):
            return {
                "old_xyz": np.array([[x, 0.0, 0.0]]),
                "control_xyz": np.array([[y, 0.0, 0.0]]),
            }

        a, b = item(0, 1), item(7, 6)
        self.assertEqual(joint.joint(a, b, 6.0)[1], 1)
        self.assertEqual(joint.joint(b, a, 6.0)[1], 1)
        self.assertEqual(joint.joint(a, item(9, 8), 6.0)[1], 0)
        self.assertEqual(joint.joint(a, item(4, 4), 6.0)[1], 1)


if __name__ == "__main__":
    unittest.main()
