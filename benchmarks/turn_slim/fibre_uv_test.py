"""Run with python benchmarks/turn_slim/fibre_uv_test.py."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fibre_uv import Geometry, assess, match, read_curves, run, solve


class TestFibreUV(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:31, :32]
        self.xyz = np.stack((x, y, 0 * x), -1).astype(float)
        self.mask = np.ones(x.shape, bool)
        self.g = Geometry(self.xyz, self.mask, 1.0)
        t = np.arange(5.0, 26.0)
        self.lines = [(1, np.c_[t, a + 0.12 * t, 0 * t]) for a in [5.0, 15.0]] + [
            (0, np.c_[b - 0.10 * t, t, 0 * t]) for b in [10.0, 20.0]
        ]
        self.obs = match(self.g, self.lines, 1.0)

    def test_orientation(self):
        slope = np.where(self.obs.family, 0.12, 0.10)
        np.testing.assert_allclose(
            self.obs.angles(self.g.base), np.rad2deg(np.arctan(slope))
        )
        rev = match(self.g, [(family, p[::-1]) for family, p in self.lines], 1.0)
        np.testing.assert_allclose(
            solve(self.g, rev, 4.0, 4), solve(self.g, self.obs, 4.0, 4), atol=1e-10
        )

    def test_planar_fit(self):
        plain, weighted, r = assess(self.g, self.obs, 20.0, 8)
        np.testing.assert_allclose(plain, self.g.base, atol=1.0e-10)
        self.assertLess(
            r["weighted"]["angles"]["mean_curve_angle_deg"],
            r["unweighted"]["angles"]["mean_curve_angle_deg"],
        )
        self.assertEqual(r["weighted"]["flips"], 0)
        edge = np.setdiff1d(np.arange(len(plain)), self.g.free)
        np.testing.assert_array_equal(weighted[edge], self.g.base[edge])
        holdout = []
        for fold in r["holdout"]:
            test = set(map(int, fold["weighted"]["per_curve"]))
            self.assertTrue(test.isdisjoint(fold["train_curves"]))
            holdout.extend(test)
        self.assertCountEqual(holdout, range(len(self.lines)))
        self.assertFalse(r["preserved_peak_p95_rms"])

    def test_support(self):
        self.mask[12, 11] = False
        g = Geometry(self.xyz, self.mask, 1.0)
        self.assertEqual(len(g.source), len(self.g.source) - 8)
        with self.assertRaisesRegex(ValueError, "No eligible"):
            match(g, [(k, p + [0, 0, 5]) for k, p in self.lines], 1.0)
        one = match(g, self.lines[:1], 1.0)
        self.assertEqual(assess(g, one, 10.0, 3)[2]["holdout"], [])

    def test_paired_grid(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "material"
            recto = base / "recto"
            for folder, dz in [(source, 10.0), (recto, 0.0)]:
                folder.mkdir()
                np.save(folder / "xyz.npy", self.xyz + [0, 0, dz])
                np.save(folder / "mask.npy", self.mask)
            recipe = base / "cfg.json"
            recipe.write_text(
                json.dumps(
                    {
                        "pitch_um": 1,
                        "fibres": "tracks",
                        "ct_grid": {"origin_xyz": [0, 0, -1], "spacing_xyz": [1, 1, 2]},
                    }
                )
            )
            tracks = base / "tracks"
            with tracks.open("wb") as f:
                f.write(b"SPZFIBR1")
                for axis, points in self.lines:
                    f.write(struct.pack("<BI", axis, len(points)))
                    (points + [0, 0, 0.5]).astype("<f4").tofile(f)
            out = base / "out"
            r = run(recipe, source, out, iterations=3, recto=recto)
            self.assertEqual(r["weighted"]["angles"]["curves"], 4)
            self.assertEqual(
                r["recto"]["weighted"]["maximum"], r["weighted"]["maximum"]
            )
            self.assertEqual(np.load(out / "uv.npy").shape, (*self.mask.shape, 2))
            self.mask[0, 0] = False
            np.save(recto / "mask.npy", self.mask)
            with self.assertRaisesRegex(ValueError, "masks differ"):
                run(recipe, source, base / "bad", recto=recto)
            tracks.write_bytes(tracks.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                list(read_curves(tracks, np.zeros(3), np.ones(3)))


if __name__ == "__main__":
    unittest.main()
