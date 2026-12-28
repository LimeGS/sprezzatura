"""Controls for fixed CT support and independent UV charts."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from patch_audit import audit, charts, distribution
from recto_preservation import digest


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        self.xyz = np.column_stack((self.uv, np.zeros(4)))
        self.t = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        self.i = np.arange(4, dtype=np.int32)
        self.label = np.zeros(2, np.int32)

    def check(self, **overrides):
        inputs = {
            "xyz": self.xyz,
            "faces": self.t,
            "index": self.i,
            "uv": self.uv,
            "tri": self.t,
            "chart": self.label,
        }
        return charts(**(inputs | overrides))

    def test_identity_and_split(self):
        uncut = self.check()
        self.assertEqual(uncut["seams"]["edges"], 0)
        self.assertEqual(uncut["charts"], 1)
        idx = self.t.ravel()
        split = self.check(
            index=idx,
            uv=self.uv[idx],
            tri=np.arange(6, dtype=np.int32).reshape(2, 3),
            chart=np.array([0, 1]),
        )
        self.assertEqual(split["seams"]["edges"], 1)
        self.assertEqual(split["seams"]["extra_pieces"], 1)
        self.assertAlmostEqual(split["seams"]["length_vox"], np.sqrt(2))
        self.assertTrue(split["pass"])
        self.assertAlmostEqual(split["area_mm2"], (8.64e-3) ** 2)

    def test_overlaps_and_orientation(self):
        # Two separate triangles cover the same area in a single UV domain.
        uv = np.vstack([self.uv[:3], self.uv[:3] * 0.5])
        tri = np.arange(6, dtype=np.int32).reshape(2, 3)
        with self.assertRaises(ValueError):
            self.check(index=self.t.ravel(), tri=tri, uv=uv, allow_disconnected=True)
        result = self.check(
            index=self.t.ravel(), tri=tri, uv=uv, chart=np.array([0, 2])
        )
        self.assertFalse(result["pass"])
        self.assertFalse(result["embedding"]["positive_area_overlap"])
        for bad in (self.uv[:, ::-1], self.uv * 0, self.uv * np.nan):
            with self.assertRaises(ValueError):
                self.check(uv=bad)

    def test_identity_and_connectivity_required(self):
        split = self.t.ravel()
        tri = np.arange(6, dtype=np.int32).reshape(2, 3)
        uv = self.uv[split]
        uv[3:] += 2
        with self.assertRaises(ValueError):
            self.check(index=split, tri=tri, uv=uv)
        for bad in (
            {"index": self.i[::-1]},
            {"tri": self.t[:-1]},
            {"tri": self.t[::-1]},
            {"tri": self.t - 1},
            {"chart": np.array([1])},
            {"chart": np.array([1, -1])},
            {"uv": np.vstack((self.uv, self.uv[:1]))},
        ):
            with self.assertRaises(ValueError):
                self.check(**bad)

    def test_area_weighted_percentiles(self):
        d = distribution(np.array([0.0, 0.2, 0.8]), np.array([90.0, 9.0, 1.0]))
        self.assertEqual(d["area"]["median"], 0)
        self.assertEqual(d["area"]["p95"], 0.2)
        self.assertEqual(d["area"]["p99"], 0.2)
        self.assertEqual(d["face"]["median"], 0.2)
        self.assertFalse(d["pass"])

    def test_branched_seam_graph(self):
        # Split all edges on a fan around vertex 4. Four odd endpoints
        # require exactly two edge-disjoint walks, even at one junction.
        uv = np.vstack([self.uv, [[0.5, 0.5]]])
        tri = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], np.int32)
        report = charts(
            np.c_[uv, np.zeros(len(uv))], tri, np.arange(5), uv, tri, np.arange(4)
        )
        self.assertTrue(report["pass"])
        self.assertEqual(report["seams"]["edges"], 4)
        self.assertEqual(report["seams"]["source_boundary_edges"], 4)
        self.assertEqual(report["seams"]["seam_components"], 1)
        self.assertEqual(report["seams"]["minimum_trails_on_these_edges"], 2)
        self.assertEqual(report["seams"]["extra_pieces"], 3)

    def test_nonmanifold(self):
        tri = np.vstack([self.t, self.t[:1]])
        with self.assertRaisesRegex(ValueError, "Non-manifold"):
            self.check(faces=tri, tri=tri, chart=np.arange(3))

    def test_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "input"
            safe = base / "safe"
            safe.mkdir()
            xyz = self.xyz
            n = np.zeros((4, 6))
            n[:, 2] = 1
            n[:, 3:5] = -1
            files = {}
            for k, v in (("pos", xyz), ("rays", n), ("tri", self.t)):
                path = source.with_suffix("." + k)
                v.tofile(path)
                files[k] = digest(path)
            np.save(safe / "shift.npy", np.zeros_like(xyz))
            np.save(base / "shift.npy", np.zeros_like(xyz))
            files["shift"] = digest(safe / "shift.npy")
            coverage = {
                "lost": 0,
                "paired": 2,
                "original": {"unique": 2},
                "candidate": {"unique": 2},
            }
            for kind, key in (("vertex", "hashes"), ("centroid", "sha256")):
                entry = {key: files.copy(), "pass": True}
                if kind == "vertex":
                    entry["coverage"] = coverage
                    entry["half_height"] = {
                        "vertex": {"n": 4, "worse": 0, "candidate": {"mae_vox": 1.0}}
                    }
                else:
                    entry.update(coverage)
                path = safe / (kind + ".json")
                path.write_text(json.dumps(entry))
            for k in ("vertex", "centroid"):
                files[k] = digest(safe / (k + ".json"))
            files["candidate"] = digest(base / "shift.npy")
            files["signed_depth"] = hashlib.sha256(bytes(32)).hexdigest()
            (base / "recheck.json").write_text(
                json.dumps(
                    {
                        "sha256": files,
                        "physical_and_embedding_checks": True,
                        "signed_depth_identical": True,
                    }
                )
            )
            for k, arr in (
                ("tri", self.t),
                ("uv", self.uv),
                ("index", self.i),
                ("chart", self.label),
            ):
                np.save(base / (k + ".npy"), arr)
            self.assertTrue(audit(source, safe, base, base)["pass"])
            np.save(base / "shift.npy", np.ones_like(xyz))
            with self.assertRaises(ValueError):
                audit(source, safe, base, base)


if __name__ == "__main__":
    unittest.main()
