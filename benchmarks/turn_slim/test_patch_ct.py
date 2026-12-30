"""Tests for the E20 CT source map and chart transfer."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from patch_ct import audit, barycentric, edges, profile, trilinear


class PatchTransfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.path = self.p / "mesh"
        self.xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [1.0, 1, 0]])
        self.xyz.tofile(self.path.with_suffix(".pos"))
        np.tile([0.0, 0, 1.0, 0.0, 0.0, 0.0], (4, 1)).tofile(
            self.path.with_suffix(".rays")
        )
        self.faces = np.array([[0, 1, 2], [2, 1, 3]], dtype="i4")
        self.faces.tofile(self.path.with_suffix(".tri"))
        self.ct = np.arange(4 * 31, dtype="f4").reshape(-1, 31)
        self.ct.tofile(self.path.with_suffix(".ct"))
        self.shift = np.zeros((4, 3))
        self.shift[:, 0] = [-0.8, -0.7, -0.5, 0]
        np.save(self.p / "shift.npy", self.shift)
        self.index = self.faces.ravel()
        self.tri = np.arange(6, dtype="i4").reshape(2, 3)
        self.uv = self.xyz[self.index, :2].copy()
        self.uv[3:] = 7 * self.uv[3:] + 3.5
        self.chart = np.array([0, 1], dtype="i4")
        for attr in ("index", "uv", "tri", "chart"):
            np.save(self.p / (attr + ".npy"), getattr(self, attr))

    def run_audit(self):
        return audit(
            self.path, self.path.with_suffix(".ct"), self.p / "shift.npy", self.p, 8
        )

    def test_transfer(self):
        report = self.run_audit()
        self.assertTrue(report["pass"])
        self.assertEqual(report["sampled_seam_pairs"], 1)
        self.assertEqual(report["charts_tested"], 2)
        self.assertLess(report["max_profile_diff"], 1e-10)
        self.assertLess(report["max_xyz_diff_vox"], 1e-10)
        self.assertLess(report["max_paired_seam_diff"], 1e-10)

    def test_sampler_check(self):
        reference = self.p / "recheck.json"
        reference.write_text(
            json.dumps(
                {
                    "physical_and_embedding_checks": True,
                    "signed_depth_identical": True,
                    "sha256": self.run_audit()["sha256"],
                }
            )
        )
        self.shift[0, 0] -= 0.05
        np.save(self.p / "shift.npy", self.shift)
        with self.assertRaisesRegex(ValueError, "Mismatched E20"):
            audit(
                self.path,
                self.path.with_suffix(".ct"),
                self.p / "shift.npy",
                self.p,
                8,
                reference=reference,
            )

    def test_corrupt_corner(self):
        self.index[3] = 0
        np.save(self.p / "index.npy", self.index)
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_invalid_uv(self):
        self.uv[0] = self.uv[1]
        np.save(self.p / "uv.npy", self.uv)
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_unsplit(self):
        pairs, n = edges(self.faces, self.faces, np.zeros(2, dtype=int), 8)
        self.assertEqual(n, 0)
        self.assertEqual(pairs.shape, (0, 2))
        pairs, n = edges(self.faces, self.tri, np.zeros(2, dtype=int), 8)
        self.assertEqual(n, 1)
        self.assertEqual(pairs.shape, (1, 2))

    def test_inverse(self):
        target = np.array([[0.2, 0.35, 0.45]])
        uv = self.uv[:3][None]
        p = np.einsum("nf,nfd->nd", target, uv)
        np.testing.assert_allclose(barycentric(uv, p), target)
        with self.assertRaises(ValueError):
            barycentric(uv, p + 2)

    def test_shifted_profile(self):
        q = profile(self.ct, self.shift[:, 0])
        np.testing.assert_allclose(q, self.ct[:, 2:-2] + self.shift[:, :1])
        with self.assertRaises(ValueError):
            profile(self.ct, np.array([np.nan] * 4))

    def test_chunk_crossing(self):
        def chunk(x, y, z):
            k, j, i = np.indices((4, 4, 4))
            return 4 * x + i + 2 * (4 * y + j) + 3 * (4 * z + k)

        p = np.array([[3.25, 3.5, 3.75], [0.01, 6.5, 1.2]])
        np.testing.assert_allclose(
            trilinear(p, chunk, 4), p @ np.array([1.0, 2.0, 3.0])
        )


if __name__ == "__main__":
    unittest.main()
