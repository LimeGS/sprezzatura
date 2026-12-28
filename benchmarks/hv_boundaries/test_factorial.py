"""Run with a compiled native CLI. No scroll downloads are needed."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from factorial import intersect


class Intersection(unittest.TestCase):
    def test_unique_shared_missing_multiple(self):
        p = np.array([[0, 0, 1], [1, 0, 1], [4, 0, 1]], float)
        n = np.tile([0, 0, 1.0], (len(p), 1))
        plane = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], float)
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        depth, stats = intersect(p, n, plane, faces)
        np.testing.assert_allclose(depth, [-1, -1, np.nan])
        self.assertEqual(stats, {"missing": 1, "multiple": 0})
        depth, stats = intersect(
            p, n, np.vstack([plane, plane + [0, 0, 2]]), np.vstack([faces, faces + 4])
        )
        self.assertTrue(np.isnan(depth).all())
        self.assertEqual(stats, {"missing": 1, "multiple": 2})


class Native(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cli = Path(
            os.environ.get("SPREZZATURA", "build/e6cli/sprezzatura")
        ).resolve()
        self.spec = {"method": "e6", "level": 0, "field_origin_vox": [0, 0, 0]}
        self.forest = np.c_[
            np.arange(48), np.tile([-2, 0, -1, -1, -2, 0, 2, 4], (48, 1))
        ]
        self.seed = np.array([[50, 50, 64], [70, 50, 64], [60, 70, 64]], float)
        self.w = np.broadcast_to(
            (np.arange(64.0)[:, None, None] - 32) / 10, (64, 64, 64)
        )
        for key, arr in {
            "nodes": np.c_[self.seed, np.tile([0, 0, 1], (3, 1)), self.seed],
            "faces": [[0, 1, 2]],
            "ct": np.zeros((128, 128, 128), np.uint8),
            "field": self.w,
            "forest": self.forest,
        }.items():
            np.save(self.path / key, arr)
            self.spec[key] = key + ".npy"

    def invoke(self, target, name, ok=True):
        (self.path / "spec.json").write_text(json.dumps(self.spec))
        res = subprocess.run(
            [self.cli, "correct-" + target, "--config", "spec.json", "--output", name],
            check=False,
            cwd=self.path,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode == 0, ok, res.stderr)
        return self.path / name

    def test_depth_and_center(self):
        result = self.invoke("mesh", "out")
        expected = self.seed - [0, 0, 2]
        np.testing.assert_allclose(np.load(result / "vertices.npy"), expected)
        self.invoke("mesh", "out", False)
        np.testing.assert_allclose(np.load(result / "vertices.npy"), expected)
        field = self.invoke("field", "adjust")
        corrected = np.load(field / "corrected.npy")
        self.assertLess(corrected[32, 25, 25], 0)
        self.assertAlmostEqual(corrected[0, 0, 0], self.w[0, 0, 0])
        self.assertLessEqual(np.max(abs(corrected - self.w)), 0.09000001)
        self.assertFalse(
            json.loads((field / "CORRECTION.json").read_text())["physical_acceptance"]
        )

    def test_gradient_protection(self):
        ramp = self.w * 0.001 + (self.w > 0) * 0.1
        np.save(self.path / "field.npy", ramp)
        self.spec["diagnostic_unguarded"] = True
        raw = self.invoke("field", "unprotected")
        del self.spec["diagnostic_unguarded"]
        safe = self.invoke("field", "protected")

        def conflicts(folder):
            a = np.stack(np.gradient(ramp), axis=3)
            b = np.stack(np.gradient(np.load(folder / "corrected.npy")), axis=3)
            return int(((a * b).sum(3) <= 0).sum())

        n = conflicts(raw)
        self.assertGreater(n, 0)
        report = json.loads((safe / "CORRECTION.json").read_text())
        self.assertEqual(report["gradient_conflicts_before"], n)
        self.assertEqual(conflicts(safe), 0)

    def test_invalid(self):
        self.spec["unexpected"] = True
        self.assertFalse(self.invoke("field", "bad", False).exists())
        del self.spec["unexpected"]
        self.spec["level"] = 1
        self.assertFalse(self.invoke("mesh", "wrong", False).exists())
        self.spec["level"] = 0
        self.forest[0, 1:5] = [0, 1, 0, 0]
        np.save(self.path / "forest.npy", self.forest)
        self.assertFalse(self.invoke("mesh", "cycle", False).exists())


if __name__ == "__main__":
    unittest.main()
