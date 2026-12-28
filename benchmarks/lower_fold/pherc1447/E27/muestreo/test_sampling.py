"""Regression, off-grid and provenance checks on the delivered sampler."""

import json
import unittest
from pathlib import Path

import numpy as np

from build_band import receipts
from reference import KEYS, E, bilinear
from sampler import SeamSampler, interpolate, keys
from verify import truth


class TestSampling(unittest.TestCase):
    def test_alpha(self):
        image = np.array([[[25, 255], [220, 0]], [[75, 255], [180, 0]]], np.uint8)
        gray, a = bilinear(image, np.array([[0.5, 0.5], [1.0, 0.25]]))
        self.assertTrue(np.isnan(gray[1]))
        self.assertEqual(gray[0], 50.0)
        self.assertEqual(a[0], 0.5)

    def test_stencil(self):
        x = np.indices((2, 2, 2)).reshape(3, -1).T
        addr = keys(x)
        order = np.argsort(addr)
        values = (x[:, 0] * x[:, 1] * x[:, 2] * 8)[order]
        at = np.array([[0.25, 0.5, 0.75]])
        self.assertAlmostEqual(interpolate(at, addr[order], values)[0], 0.75)
        with self.assertRaises(ValueError):
            interpolate(at, addr[order][:-1], values[:-1])

    def test_controls(self):
        for tag in KEYS:
            with self.subTest(tag=tag):
                source = json.loads(Path(f"reference-{tag}.json").read_text())
                report = json.loads(Path(f"verification-full-{tag}.json").read_text())
                self.assertEqual(
                    source["endpoints_and_midpoint"], report["control"]["gap_native"]
                )
                self.assertGreater(report["control"]["gap_native"]["gap"]["p95"], 19)
                self.assertGreater(
                    report["interior"]["gap_native"]["missing_either"], 0
                )
                for key in ("control", "interior"):
                    self.assertEqual(report[key]["gap_query"]["missing_either"], 0)
                    self.assertEqual(report[key]["gap_query"]["gap"]["maximum"], 0.0)
                self.assertLess(
                    report["transition"]["query_error"]["p95"],
                    report["transition"]["png_error"]["p95"],
                )
                for key in ("control", "interior", "off_edge_0173", "off_edge_0583"):
                    self.assertLess(report[key]["query_error"]["maximum"], 1e-7)
                    self.assertEqual(report[key]["query_missing"], 0)
                adjacent = json.loads(Path(f"adjacent-full-{tag}.json").read_text())
                for key in (
                    "ordinary_near",
                    "chart_global",
                    "old_boundary",
                    "tile_edges",
                ):
                    self.assertEqual(adjacent[key]["query"]["missing_either"], 0)
                    self.assertEqual(adjacent[key]["query"]["gap"]["maximum"], 0.0)

    def test_cuts_and_interior(self):
        for tag in KEYS:
            with self.subTest(tag=tag):
                obj = SeamSampler.open(E / "ensemble" / tag, Path(f"full-{tag}.npz"))
                queries = []
                for kind in ("chart", "original"):
                    count = len(obj.patch[kind + "_halfedge_ids"])
                    mesh = obj.cut(
                        kind,
                        np.arange(count)[:, None, None],
                        np.arange(2)[None, :, None],
                        [0.0, 0.127, 0.515, 0.762, 1.0],
                    )
                    np.testing.assert_array_equal(
                        mesh["value"][:, 0], mesh["value"][:, 1]
                    )
                    np.testing.assert_array_equal(mesh["ct_fraction"], 1.0)
                    queries.append(mesh)
                q = obj.edge(
                    np.arange(len(obj.patch["face"]))[:, None], [0, 1], 0.7184, 0.027
                )
                queries.append(q)
                xyz = np.vstack([d["xyz_vox"].reshape(-1, 3) for d in queries])
                actual = np.concatenate([d["value"].ravel() for d in queries])
                np.testing.assert_allclose(
                    actual, truth(xyz, receipts(tag)), rtol=0, atol=1e-7
                )

    def test_outside(self):
        obj = SeamSampler.open(E / "ensemble/AB91", "full-AB91.npz")
        self.assertAlmostEqual(
            float(obj.edge(2251, 0, 0.5)["value"]),
            float(obj.edge(2251, 1, 0.5)["value"]),
        )
        with self.assertRaises(ValueError):
            obj.edge(2251, 0, 0.5, 1.1)
        with self.assertRaises(ValueError):
            obj.face(0, [0.5, 1.0, -0.5])
        with self.assertRaises(ValueError):
            obj.edge(-1, 0, 0.5)
        with self.assertRaises(ValueError):
            obj.uv(0, [99999.0, 99999.0])

    def test_repaired(self):
        with self.assertRaises(ValueError):
            SeamSampler.open(E / "ensemble/AB90-repair", "full-AB90.npz")
        src = SeamSampler.open(E / "ensemble/AB90", "full-AB90.npz")
        repaired = SeamSampler.open(E / "ensemble/AB90-repair", "full-AB90-repair.npz")
        for key in ("addresses", "intensity", "mark", "face", "corners"):
            np.testing.assert_array_equal(src.patch[key], repaired.patch[key])
        for key in ("tri", "uv_px", "twin_vertices"):
            np.testing.assert_array_equal(src.mesh[key], repaired.mesh[key])
        np.testing.assert_array_equal(src.image, repaired.image)
        f = src.mesh["tri"]
        selected = f[src.patch["mark"][f].any(1)]
        np.testing.assert_array_equal(
            src.mesh["xyz_vox"][selected], repaired.mesh["xyz_vox"][selected]
        )


if __name__ == "__main__":
    unittest.main()
