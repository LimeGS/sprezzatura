"""Run with python benchmarks/turn_slim/test_atlas.py."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import atlas
import atlas_compare
import numpy as np


def grid(n):
    y, x = np.indices((n, n), dtype=np.float64)
    return np.stack((x, y, np.zeros_like(x)), axis=-1), np.ones(x.shape, dtype=bool)


class AtlasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        binary = Path(cls.tmp.name) / "libatlas.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("atlas.cpp")),
                "-o",
                str(binary),
            ],
            check=True,
        )
        cls.lib = atlas.library(binary)

    def check(self, x, m, r=None):
        if r is None:
            r = x
        out = atlas.solve(self.lib, x, m, r, 0.01)
        receipt = atlas.score(self.lib, x, m, r, *out, 0.01, exact=True)
        self.assertEqual(receipt["material"]["exceeds"], 0)
        self.assertTrue(receipt["exact_material_check"])
        self.assertTrue(receipt["positive_area"])
        self.assertTrue(receipt["no_interior_overlap_within_charts"])
        return receipt

    def test_developable(self):
        x, m = grid(9)
        for curved in [False, True]:
            if curved:
                theta = x[:, :, 0] * 0.4
                x[:, :, 0] = np.cos(theta)
                x[:, :, 2] = np.sin(theta)
            r = self.check(x, m)
            self.assertEqual(r["triangles"], 128)
            self.assertEqual(r["topology"]["charts"], 1)
            self.assertEqual(r["topology"]["cut_edges"], 0)
            self.assertLess(r["material"]["max"], 1e-8)

    def test_cone(self):
        x, m = grid(3)
        x[1, 1, 2] = 3.0
        r = self.check(x, m)
        self.assertEqual(r["triangles"], 8)
        self.assertGreater(r["topology"]["charts"], 1)
        self.assertGreater(r["topology"]["cut_length_um"], 0.0)

    def test_hole_and_disconnected_support(self):
        x, m = grid(11)
        m[3, 3] = False
        m[:, 6] = False
        x[~m] = np.nan
        r = self.check(x, m)
        self.assertEqual(r["cells"], 76)
        self.assertEqual(r["topology"]["charts"], 2)
        self.assertEqual(r["topology"]["cut_length_um"], 0.0)

    def test_joint_certificate(self):
        x, m = grid(3)
        for scale in [0.5, 2.0]:
            # Two fixed sources require at least 1/3 error even for one face.
            r = self.check(x, m, x * scale)
            self.assertEqual(r["joint"]["numerator"], 3333333333)
            self.assertEqual(r["exact_counts"]["incompatible_faces"], 8)
            self.assertEqual(r["exact_counts"]["recto_exceeds"], 8)
        # Equality at the prescribed ratio is allowed.
        r = self.check(99 * x, m, 101 * x)
        self.assertEqual(r["exact_counts"]["incompatible_faces"], 0)
        self.assertEqual(r["joint"]["numerator"], 99999999)

    def test_invalid_input(self):
        x, m = grid(3)
        with self.assertRaises(ValueError):
            self.check(x, ~m)
        x[1, 1] = x[1, 0]
        with self.assertRaises(ValueError):
            self.check(x, m)
        x[1, 1] = np.nan
        with self.assertRaises(ValueError):
            self.check(x, m)

    def test_duplicate_and_flipped_faces(self):
        x, m = grid(2)
        ids, labels, uv = atlas.solve(self.lib, x, m, x, 0.01)
        self.assertNotEqual(
            self.lib.atlas_check(
                2, np.zeros(2, dtype=np.int64), np.repeat(uv, 2, axis=0)
            ),
            0,
        )
        with self.assertRaises(ValueError):
            atlas.score(self.lib, x, m, x, ids, labels, -uv * [1, -1], 0.01)
        with self.assertRaises(ValueError):
            atlas.score(self.lib, x, m, x, ids, labels, uv * 2, 0.01)
        with self.assertRaises(ValueError):
            atlas.score(self.lib, x, m, x, ids[:, ::-1], labels, uv, 0.01)
        with self.assertRaises(ValueError):
            atlas.exact_check(x.reshape(1, 4, 3), x.reshape(1, 4, 3), uv * 2, 0.01)

    def test_inverse_control(self):
        r, m = grid(4)
        x = 2 * r
        paths = [Path(self.tmp.name) / name for name in ("recto.npz", "fit.npz")]
        for path, material in zip(paths, [r, x], strict=True):
            ids, chart, uv = atlas.solve(self.lib, material, m, r, 0.01)
            np.savez(
                path, material=material, mask=m, recto=r, ids=ids, chart=chart, uv_um=uv
            )
        case, _ = atlas_compare.compare(self.lib, *paths, 1.0, 0.01)
        self.assertEqual(case["incompatible_faces"], 18)
        self.assertAlmostEqual(case["recto_uv_on_fit"]["max"], 0.5)
        self.assertAlmostEqual(case["fit_uv_on_recto"]["max"], 1.0)
        with self.assertRaises(ValueError):
            atlas_compare.compare(self.lib, *paths[::-1], 1.0, 0.01)

    def test_recto_normals(self):
        x, m = grid(4)
        ids = atlas.source(x, m, x)
        normals = np.zeros_like(x)
        normals[:, :, 2] = 1
        self.assertEqual(atlas.normal_disagreements(x, normals, ids), 0)
        self.assertEqual(atlas.normal_disagreements(x, -normals, ids), 18)


if __name__ == "__main__":
    unittest.main()
