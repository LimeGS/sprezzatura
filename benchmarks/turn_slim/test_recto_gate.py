"""Run python benchmarks/turn_slim/test_recto_gate.py with g++ in PATH."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fan_bound import grid
from recto_gate import audit, intersect, library, native_audit, validate_faces
from recto_whole_gate import audit_whole


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = library()

    def test_merge_and_loss(self):
        v = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], float)
        tri = np.array([[0, 1, 2], [1, 2, 3]])
        origins = np.array([[0.5, 0.5, 0], [1, 1, 1], [3, 3, 0], [0, 0, 13]], float)
        n = np.tile([0.0, 0.0, 1.0], (4, 1))
        depth, multiple = intersect(self.lib, origins, n, v, tri)
        np.testing.assert_allclose(depth, [0, -1, np.nan, np.nan])
        self.assertFalse(multiple.any())
        shifted = np.vstack((v, v + [0, 0, 1]))
        depth, multiple = intersect(
            self.lib, origins, n, shifted, np.vstack((tri, tri + 4))
        )
        self.assertTrue(np.isnan(depth[:2]).all())
        np.testing.assert_array_equal(multiple, [True, True, False, False])

    def test_reject_ambiguous_and_invalid(self):
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        faces = np.array([[0, 1, 2]])
        p = np.array([[0.0, 0.0, 0.0]])
        n = np.array([[1.0, 0.0, 0.0]])
        depth, multi = intersect(self.lib, p, n, vertices, faces)
        self.assertTrue(multi[0] and np.isnan(depth[0]))
        for bad in [faces + 1, faces - 1, np.array([[0, 1, 1]])]:
            with self.assertRaises(ValueError):
                intersect(self.lib, p, n, vertices, bad)
        with self.assertRaises(ValueError):
            intersect(self.lib, p, n * 2, vertices, faces)

    def test_bvh_matches_direct_solve(self):
        rng = np.random.default_rng(47)
        vertices = rng.normal(size=(240, 3))
        faces = np.arange(240).reshape(-1, 3)
        p = rng.normal(size=(120, 3)) * 2
        n = rng.normal(size=p.shape)
        n /= np.linalg.norm(n, axis=1)[:, None]
        got, multiple = intersect(self.lib, p, n, vertices, faces)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        for i, (o, d) in enumerate(zip(p, n, strict=True)):
            mat = np.stack([b - a, c - a, np.broadcast_to(-d, a.shape)], axis=-1)
            u, v, t = np.linalg.solve(mat, (o - a)[..., None])[..., 0].T
            hits = t[(u >= 0) & (v >= 0) & (u + v <= 1) & (abs(t) <= 12)]
            self.assertEqual(multiple[i], len(hits) > 1 and np.ptp(hits) > 1e-4)
            if len(hits) == 1:
                self.assertAlmostEqual(got[i], hits[0])
            else:
                self.assertTrue(np.isnan(got[i]))

    def test_faces(self):
        m = np.ones((3, 4), bool)
        _, tri = grid(np.zeros((*m.shape, 3)), m)
        validate_faces(m, tri)
        switched = tri.copy()
        switched[[0, 6]] = [[0, 1, 5], [0, 5, 4]]
        validate_faces(m, switched[::-1])
        overlapping = tri.copy()
        overlapping[0] = switched[0]
        for bad in [
            tri[:-1],
            overlapping,
            np.repeat(tri[:1], len(tri), axis=0),
            tri + 100,
            tri.astype(float),
        ]:
            with self.assertRaises(ValueError):
                validate_faces(m, bad)

    def test_whole_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "sheet"
            points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f8")
            points.tofile(base.with_suffix(".pos"))
            np.array([[0, 1, 2], [0, 2, 3]], dtype="<i4").tofile(
                base.with_suffix(".tri")
            )
            rows = np.tile([0.0, 0.0, 1.0, -3.0, -3.5, 0.0], (4, 1))
            rows.astype("<f8").tofile(base.with_suffix(".rays"))
            path = base.with_suffix(".npy")
            for step, passed in [(-1.0, True), (1.0, False), (-2.0, False)]:
                np.save(path, np.tile([step, 3.0, 7.0], (4, 1)))
                report, dump = audit_whole(base, path, self.lib)
                self.assertEqual(report["pass"], passed)
                self.assertEqual(report["needs_path_check"], 4 if step == -2 else 0)
                np.testing.assert_allclose(dump["candidate"], step)
            np.save(path, np.zeros((4, 2)))
            with self.assertRaises(ValueError):
                audit_whole(base, path, self.lib)

    def test_ct_and_coverage(self):
        with tempfile.TemporaryDirectory() as t:
            top = Path(t)
            src = top / "base"
            dst = top / "after"
            src.mkdir()
            dst.mkdir()
            m = np.ones((5, 5), bool)
            p = np.moveaxis(np.indices(m.shape, dtype=float), 0, 2)
            xyz = np.dstack((p + 1, 20.0 * m))
            np.save(src / "mask.npy", m)
            np.save(src / "xyz.npy", xyz)
            np.save(src / "normals.npy", np.tile([0.0, 0.0, -1.0], (*m.shape, 1)))
            w = np.indices((41, 7, 7))[0].astype(float)
            np.save(top / "wf.npy", w)
            geom = {"spacing_xyz": [1, 1, 1], "origin_xyz": [0, 0, 0]}
            recipe = {
                "grid": geom,
                "ct_grid": geom,
                "ct": "ct.npy",
                "field": "wf.npy",
                "sheet_lock": {"surface_side": "recto"},
            }
            (top / "base.json").write_text(json.dumps(recipe))
            np.save(
                top / "ct.npy",
                np.where((abs(w - 20) <= 2) | (abs(w - 13) <= 1), 130, 30).astype(
                    np.uint8
                ),
            )

            def check(delta):
                np.save(dst / "xyz.npy", xyz + delta)
                return audit(src, dst, self.lib)[0]

            self.assertTrue(check(0)["pass"])
            closer = check([0, 0, -1])
            self.assertTrue(closer["pass"])
            self.assertAlmostEqual(closer["paired"]["candidate"]["mae_vox"], 1.5)
            self.assertFalse(check([0, 0, 1])["pass"])
            lost = check([0, 0.2, 0])
            self.assertEqual(lost["coverage"]["lost"], 5)
            self.assertFalse(lost["pass"])
            gap = check([0, 0, -7])
            self.assertEqual(gap["crossings"]["vertex"], 25)
            self.assertFalse(gap["pass"])
            np.save(dst / "xyz.npy", xyz[1:] - [0, 0, 1])
            np.save(dst / "mask.npy", m[1:])
            result, dump = native_audit(src, dst, self.lib)
            self.assertEqual(result["coverage"]["lost"], 5)
            self.assertFalse(result["pass"])
            self.assertIsNone(result["vertex"])
            self.assertTrue(dump["lost"][0].all())
            np.save(dst / "mask.npy", m)
            np.save(top / "ct.npy", np.full(w.shape, 30, dtype=np.uint8))
            self.assertFalse(check(0)["pass"])
            np.save(dst / "mask.npy", ~m)
            with self.assertRaises(ValueError):
                check(0)


if __name__ == "__main__":
    unittest.main()
