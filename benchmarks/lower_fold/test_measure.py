"""Independent coverage, physical-length and NumPy SVD oracles."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import measure


class MeasureTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((11, 13))
        self.uv = np.stack((x, y), axis=-1).astype(float)
        self.xyz = np.stack((x, y, 0 * y), axis=-1).astype(float)
        self.mask = np.ones(y.shape, bool)
        self.label = np.zeros_like(x)

    def test_identity_and_orthogonal_reflection(self):
        r = measure.evaluate(self.xyz, self.mask, None, None)
        self.assertEqual(
            (r["triangles"], r["covered_vertices"], r["area_vox2"]), (240, 143, 120)
        )
        self.assertEqual((r["max_pct"], r["cut_edges"], r["flips"]), (0, 0, 0))
        s = measure.evaluate(self.xyz, self.mask, self.uv[..., ::-1], None)
        self.assertEqual((s["max_pct"], s["flips"]), (0, 240))
        s = measure.evaluate(self.xyz, self.mask, self.uv * [0, 1], None)
        self.assertEqual((s["max_pct"], s["collapsed_uv"]), (100, 240))

    def test_labels_on_cells_include_zero_and_ignore_boundary(self):
        self.xyz *= np.array([2.0, 3.0, 1.0])
        self.label[5:, :] = 1
        self.label[:, 7:] += 2
        self.label[-1, :] = -1
        self.label[:, -1] = -1
        with patch.object(measure, "_SIDE", 5):
            r = measure.evaluate(self.xyz, self.mask, self.uv, self.label)
        self.assertEqual((r["cut_edges"], r["cut_length_vox"]), (22, 54))
        self.assertAlmostEqual(r["area_vox2"], 720)
        self.assertAlmostEqual(r["max_pct"], 200 / 3)
        self.assertAlmostEqual(r["p95_pct"], 200 / 3, delta=0.000051)

    def test_holes_diagonal_memmap_and_strides(self):
        rng = np.random.default_rng(55)
        self.mask = rng.random(self.mask.shape) > 0.21
        self.xyz += rng.normal(size=self.xyz.shape) * 0.21
        self.uv += rng.normal(size=self.uv.shape) * 0.45
        self.uv[~self.mask] = np.nan
        self.label[:] = rng.integers(0, 3, size=self.mask.shape)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "source.npy"
            np.save(
                path, np.ascontiguousarray(self.xyz.transpose(2, 0, 1).astype("f4"))
            )
            x = np.load(path, mmap_mode="r").transpose(1, 2, 0)
            with patch.object(measure, "_SIDE", 3):
                m = measure.evaluate(x, self.mask, self.uv, self.label)
            self.assertFalse(x.flags.writeable)
            self.assertFalse(x.flags.c_contiguous)
            x = x.astype(float)
        used = set()
        cells = {}
        errors = []
        area = length = seams = flips = 0
        for y in range(10):
            for z in range(12):
                if not self.mask[y : y + 2, z : z + 2].all():
                    continue
                cells[y, z] = self.label[y, z]
                a, b, c, d = (y, z), (y, z + 1), (y + 1, z), (y + 1, z + 1)
                used.update((a, b, c, d))
                for nb, k in [((y - 1, z), b), ((y, z - 1), c)]:
                    if nb in cells and cells[nb] != cells[y, z]:
                        length += np.linalg.norm(x[a] - x[k])
                        seams += 1
                for p, q, s in ((a, b, c), (d, c, b)):
                    du = np.array([self.uv[q] - self.uv[p], self.uv[s] - self.uv[p]])
                    xt = np.array([x[q] - x[p], x[s] - x[p]])
                    area += np.linalg.norm(np.cross(*xt)) / 2
                    flips += int(np.linalg.det(du) < 0)
                    jac = np.linalg.pinv(xt) @ du
                    errors.append(
                        np.max(abs(np.linalg.svd(jac, compute_uv=False) - 1)) * 100
                    )
        self.assertEqual(
            (len(used), seams, flips, len(errors)),
            (m["covered_vertices"], m["cut_edges"], m["flips"], m["triangles"]),
        )
        self.assertAlmostEqual(length, m["cut_length_vox"])
        self.assertAlmostEqual(area, m["area_vox2"])
        for q in (50, 95):
            self.assertAlmostEqual(
                m[f"p{q}_pct"],
                np.percentile(errors, q),
                delta=m[f"p{q}_bound_pct"] + 1e-9,
            )
        self.assertAlmostEqual(max(errors), m["max_pct"])
        self.assertAlmostEqual(np.sqrt(np.mean(np.square(errors))), m["rms_pct"])

    def test_no_clipped_tail(self):
        m = measure.evaluate(self.xyz, self.mask, self.uv * 1050, None)
        self.assertAlmostEqual(m["p95_pct"], 104900, delta=m["p95_bound_pct"])
        self.assertEqual(m["max_pct"], 104900)

    def test_invalid_geometry_fails_closed(self):
        with self.assertRaises(ValueError):
            measure.evaluate(self.xyz, self.mask[:-1], None, None)
        with self.assertRaises(ValueError):
            measure.evaluate(self.xyz, self.mask, None, -1 - self.label)
        with self.assertRaises(ValueError):
            measure.evaluate(self.xyz, ~self.mask, None, None)
        self.uv[0, 0] = np.nan
        with self.assertRaises(ValueError):
            measure.evaluate(self.xyz, self.mask, self.uv, None)
        self.xyz[0, 0] = self.xyz[0, 1]
        with self.assertRaises(ValueError):
            measure.evaluate(self.xyz, self.mask, None, None)


if __name__ == "__main__":
    unittest.main()
