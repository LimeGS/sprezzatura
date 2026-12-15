"""Numerical portable replay checks for the locked science environment."""

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "components/cli/tools"))
from verify import _digest

from tools.qualification import golden_cpu as golden
from tools.qualification import portable_cpu as portable


class PortableCPU(unittest.TestCase):
    def setUp(self):
        self.pins = json.loads(golden.RECORDED.read_bytes())["golden"]["baseline"]
        self.results = self.pins.copy()
        self.measures = {
            name: {
                "sha256": digest,
                "with_reference_uv": digest,
                "max_abs": 0.0,
                "nonpositive_faces": 0,
            }
            for name, digest in self.pins.items()
            if name in portable.UV_PRODUCTS
        }

    def verdict(self):
        return portable.evaluate(self.results, self.pins, self.measures)

    def test_uv_boundary_and_strict_replay_are_independent(self):
        name = "legacy.parameterize"
        ref = np.asarray(portable.references()[name])
        self.assertEqual(_digest(ref), self.pins[name])
        faces = np.array([[0, 1, 13]])
        for value, verdict in (
            (1.557697970611116e-9, "PASS"),
            (1e-8, "PASS"),
            (math.nextafter(1e-8, math.inf), "FAIL"),
        ):
            uv = ref.copy()
            uv[0, 0] = value
            self.results[name] = _digest(uv)
            self.measures[name] = portable.measure(ref, uv, faces, _digest)
            self.assertEqual(self.verdict()["status"], verdict)
            self.assertNotIn(name, self.verdict()["identical"])
            sides = {
                side: self.results for side in ("baseline", "current", "candidate")
            }
            self.assertEqual(golden.compare(sides, {}, self.pins)["status"], "FAIL")

    def test_reject_invalid_coordinates_and_topology(self):
        uv = np.asarray(portable.references()["native_sheet.mean_value_map"])
        f = np.array([[0, 1, 13]])
        for bad in (uv[:-1], uv.astype("f4"), uv + np.nan, uv + np.inf):
            with self.assertRaises(ValueError):
                portable.measure(uv, bad, f, _digest)
        for bad in (f - 1, f + len(uv), f.astype(float)):
            with self.assertRaises(ValueError):
                portable.measure(uv, uv, bad, _digest)
        for bad in (f[:, ::-1], np.array([[0, 0, 13]])):
            item = portable.measure(uv, uv, bad, _digest)
            self.assertEqual(item["nonpositive_faces"], 1)
            self.measures["native_sheet.mean_value_map"] = item
            self.assertEqual(self.verdict()["status"], "FAIL")

    def test_changed_correspondence_cannot_hide_inside_uv_drift(self):
        name = "matrix.lscm.patches"
        uv = np.asarray(portable.references()[name])
        f = np.array([[0, 1, 2]])
        self.pins[name] = _digest(uv, f, np.arange(len(uv)))
        result = portable.measure(
            uv,
            uv + 1e-12,
            f,
            lambda coords: _digest(coords, f, np.arange(len(uv))[::-1]),
        )
        self.results[name] = result["sha256"]
        self.measures[name] = result
        self.assertNotEqual(result["with_reference_uv"], self.pins[name])
        self.assertEqual(self.verdict()["failed"], [name])

    def test_chart_offsets_and_source_ids_are_part_of_the_pinned_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.npz" for i in (0, 1)]
            uv = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            arrays = []
            for i, path in enumerate(paths):
                group = {
                    "face_ids": np.array([i]),
                    "faces": np.array([[0, 1, 2]]),
                    "uv": uv + i,
                    "vertex_ids": np.arange(3) + 3 * i,
                    "vertices": np.zeros((3, 3)),
                }
                arrays.extend(group.values())
                np.savez(path, **group)
            expected = np.concatenate([uv, uv + 1])
            actual = portable.charts(expected, paths, _digest)
            self.assertEqual(actual["sha256"], _digest(*arrays))
            self.assertEqual(actual["nonpositive_faces"], 0)
            np.savez(paths[1], **(group | {"uv": uv + 1 + 1e-12}))
            shifted = portable.charts(expected, paths, _digest)
            self.assertEqual(shifted["with_reference_uv"], actual["sha256"])
            self.assertGreater(shifted["max_abs"], 0)
            np.savez(paths[1], **(group | {"face_ids": np.array([0])}))
            altered = portable.charts(expected, paths, _digest)
            self.assertNotEqual(altered["with_reference_uv"], actual["sha256"])
            with self.assertRaises(ValueError):
                portable.charts(expected, paths[:1], _digest)

    def test_all_products_and_both_encodings_are_mandatory(self):
        self.assertEqual(self.verdict()["status"], "PASS")
        for name in self.results:
            with patch.dict(self.results, {name: hashlib.sha256(b"other").hexdigest()}):
                self.assertEqual(self.verdict()["failed"], [name])
        self.results.pop("field.solve.chunks")
        with self.assertRaises(ValueError):
            self.verdict()
        with (
            patch.object(portable, "REFERENCE_SHA256", "0" * 64),
            self.assertRaises(ValueError),
        ):
            portable.references()


if __name__ == "__main__":
    unittest.main()
