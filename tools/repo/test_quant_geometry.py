"""Regression checks for map gates, retry calibration and native file contracts."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import quant_geometry as geo


class MapTests(unittest.TestCase):
    def test_level_and_axis(self):
        ref = np.zeros((5, 4, 4, 4), "f")
        ref[2] = 1
        other = ref.copy()
        other[2] = -1
        row = geo.evaluate("winding", ref, other, 1)
        self.assertTrue(row["passed"])
        self.assertEqual(row["penalty"], 0)
        other[1, 1] = 1
        row = geo.evaluate("winding", ref, other, 1)
        self.assertFalse(row["passed"])
        self.assertEqual(row["metrics"]["level_change_fraction"], 0.5)
        self.assertEqual(row["metrics"]["wrapped_mae_turns"], 0)
        self.assertIn("max_discontinuity", row["violations"])
        other[2] = 0
        self.assertIn(
            "undefined_normals", geo.evaluate("winding", ref, other, 1)["violations"]
        )

    def test_full_support_and_edge(self):
        ref = np.zeros((5, 4, 4, 4), "f")
        ref[0] = -1
        ref[2] = 1
        other = ref.copy()
        other[1, 0] = 2
        row = geo.evaluate("winding", ref, other, 1)
        self.assertIsNone(row["metrics"]["band_dice"])
        self.assertEqual(row["metrics"]["full"]["reference_voxels"], 64)
        self.assertEqual(row["metrics"]["edge"]["reference_voxels"], 56)
        self.assertEqual(row["metrics"]["edge"]["half_turn_exceedances"], 16)
        self.assertIn("max_level_change[edge]", row["violations"])
        self.assertIn("max_gradient_mae[full]", row["violations"])
        self.assertEqual(geo.fit_policy([row])["metric"], "winding-margin-v1")
        other[0, 0] = -2
        self.assertIn(
            "min_dice[full]", geo.evaluate("winding", ref, other, 1)["violations"]
        )

    def test_full_risk(self):
        ref = np.zeros((5, 4, 4, 4), "f")
        self.assertEqual(geo.risk("winding", ref, 1), 0.0)
        ref[0, 0] = geo.SUPPORT_LOGIT
        ref[1, 3] = 0.49
        self.assertEqual(geo.risk("winding", ref, 1), 0.5)
        ref[0, 0] -= 0.01
        self.assertEqual(geo.risk("winding", ref, 1), 0.666667)
        with self.assertRaises(ValueError):
            geo.fit_policy(
                [
                    {"risk": 0.1, "risk_metric": m, "passed": True}
                    for m in ["old", "new"]
                ]
            )

    def test_matching_even_with_equal_count(self):
        ref = np.zeros((3, 10))
        ref[:, 0] = [0, 1, 2]
        ref[:, 3] = 1
        test = ref.copy()
        test[-1, 0] = 0.01
        match = geo._nodes(ref, test)
        self.assertEqual(match["count_change"], 0)
        self.assertEqual(match["matched_nodes"], 2)
        self.assertAlmostEqual(match["unmatched_fraction"], 1 / 3)

    def test_empty_and_undefined(self):
        a = np.zeros((5, 4, 4, 4), "f")
        a[0] = -2
        self.assertEqual(geo.risk("winding", a, 0), 1)
        self.assertTrue(geo.evaluate("winding", a, a, 0)["passed"])
        b = a.copy()
        b[0] = 1
        self.assertFalse(geo.evaluate("winding", a, b, 0)["passed"])
        with self.assertRaises(ValueError):
            geo.evaluate("winding", a, b, 0, limits={"typo": 1})
        with self.assertRaises(ValueError):
            geo.evaluate("winding", a, b, 2)
        b[0] = np.nan
        with self.assertRaises(ValueError):
            geo.evaluate("winding", a, b, 0)

    def test_ridge_alignment_and_counts(self):
        def payload(x):
            return struct.pack("=I10fI", 1, x, 0, 2, 1, 0, 0, 0, 0, 1, 0.2, 0)

        a = np.zeros((2, 20, 20, 20), "f")
        a[0] = 0.5
        self.assertEqual(geo.risk("qual", a, 8), 0.5)
        with patch.object(
            geo.subprocess,
            "check_output",
            side_effect=[payload(1), payload(1.5), b"0.85"],
        ):
            row = geo.evaluate("qual", a, a, 8, "worker")
        self.assertEqual(row["violations"], ["max_node_median[0]"])
        self.assertEqual(row["penalty"], 5)
        self.assertEqual(row["risk"], 0.85)
        self.assertEqual(geo.fit_policy([row])["metric"], "ridge-margin-v1")
        json.dumps(row, allow_nan=False)
        with patch.object(
            geo.subprocess, "check_output", side_effect=[payload(1), bytes(8), b"0.55"]
        ):
            row = geo.evaluate("qual", a, a, 8, "worker")
        self.assertEqual(row["violations"], ["max_node_change[0]", "max_unmatched[0]"])
        with (
            patch.object(geo.subprocess, "check_output", return_value=bytes(9)),
            self.assertRaises(ValueError),
        ):
            geo.evaluate("qual", a, a, 8, "worker")

    def test_policy_cutoff_and_misses(self):
        rows = [
            {"passed": p, "risk": s}
            for p, s in [(True, 0.1), (False, 0.4), (False, 0.8)]
        ]
        policy = geo.fit_policy(rows)
        self.assertTrue(geo.fallback(policy, 0.4))
        self.assertFalse(geo.fallback(policy, 0.399999))
        self.assertTrue(geo.fallback(geo.fit_policy([]), 0))
        self.assertTrue(geo.fallback(policy, float("nan")))
        self.assertIsNone(
            geo.fit_policy(rows[:1])["calibration"]["false_negative_rate"]
        )
        self.assertEqual(
            geo.fit_policy(rows, 0.5)["calibration"]["false_negative_rate"], 0.5
        )
        audit = geo.audit_policy(policy, [{"passed": False, "risk": 0.1}])
        self.assertEqual(audit["false_negatives"], 1)
        self.assertEqual(audit["fallback_count"], 0)


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a = Path(tmp.name) / "a.npz"
        self.b = Path(tmp.name) / "b.npz"

    def test_fibres(self):
        raw = b"SPZFIBR1" + struct.pack("<BI6f", 0, 2, 0, 0, 0, 3, 4, 0)
        self.a.write_bytes(raw)
        self.b.write_bytes(raw + raw[8:])
        family = geo.compare_products("fibres", self.a, self.b)["families"][0]
        self.assertEqual(family["reference_length"], 5)
        self.assertEqual(family["candidate_length"], 10)
        self.assertEqual(family["hausdorff_p95"], 0)
        self.b.write_bytes(raw[:-1])
        with self.assertRaises(ValueError):
            geo.compare_products("fibres", self.a, self.b)

    def test_trace_continuity(self):
        trace = np.array([[i, 0, 0] for i in range(4)], float)
        self.assertEqual(geo._broken_links([trace], [trace[::-1]]), 0)
        self.assertAlmostEqual(
            geo._broken_links([trace], [trace[:2], trace[2:]]), 1 / 3
        )
        self.assertEqual(geo._broken_links([trace], []), 1)
        self.assertIsNone(geo._broken_links([], [trace]))

    def test_mesh_and_flattening(self):
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        np.savez(self.a, vertices_xyz=xyz, faces=[[0, 1, 2]], uv=xyz[:, :2])
        np.savez(self.b, vertices_xyz=xyz + [0, 0, 2], faces=[[0, 2, 1]], uv=xyz[:, :2])
        mesh = geo.compare_products("mesh", self.a, self.b)
        self.assertEqual(mesh["reference_area"], 0.5)
        self.assertEqual(mesh["hausdorff_p95"], 2)
        self.assertTrue(mesh["topology_counts_equal"])
        self.assertEqual(mesh["reference_topology"]["euler"], 1)
        self.assertFalse(
            geo.compare_products("uv", self.a, self.b)["topology_counts_equal"]
        )

    def test_grid_and_field(self):
        xyz = np.zeros((1, 2, 3))
        np.savez(self.a, points_xyz=xyz, valid=[[1, 1]])
        np.savez(self.b, points_xyz=xyz + [0, 1, 0], valid=[[1, 0]])
        row = geo.compare_products("grid", self.a, self.b)
        self.assertEqual(row["coverage_dice"], 2 / 3)
        self.assertEqual(row["paired_p95"], 1)
        np.save(self.a, [[[0, 1, 0]]])
        np.save(self.b, [[[0, 2, np.nan]]])
        row = geo.compare_products("field", str(self.a) + ".npy", str(self.b) + ".npy")
        self.assertEqual(row["level_change_fraction"], 0.5)
        self.assertEqual(row["lost_voxels"], 1)
        self.assertEqual(row["half_turn_exceedances"], 1)
        np.save(self.a, [[[0.49999]]])
        np.save(self.b, [[[0.50001]]])
        row = geo.compare_products("field", str(self.a) + ".npy", str(self.b) + ".npy")
        self.assertEqual(row["level_changes"], 1)
        self.assertEqual(row["half_turn_exceedances"], 0)
        self.assertAlmostEqual(row["max_rounded_change_turns"], 0.00002)


if __name__ == "__main__":
    unittest.main()
