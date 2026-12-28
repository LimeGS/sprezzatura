"""Run the E21 native fits and atlas builder on exact and invalid grids."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from patch_audit import charts
from patch_select import solve
from patch_turn import Lattice, bridge, native


class TestTurn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        lib = Path(cls.tmp.name) / "fit.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("patch_fit.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        cls.fn = native(lib)

    def setUp(self):
        h, w = 6, 9
        y, x = np.indices((h, w))
        seed = 4.0 * np.column_stack((x.ravel(), y.ravel()))
        self.xyz = np.column_stack((seed, np.zeros(h * w)))
        self.seed = seed @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [23.0, 44.0]
        q = (y[:-1, :-1] * w + x[:-1, :-1]).ravel()[::-1]
        self.faces = (
            (q[:, None, None] + np.array([[w, 0, 1], [w, 1, w + 1]]))
            .reshape(-1, 3)
            .astype("i4")
        )
        self.grid = Lattice(self.xyz, self.faces, self.seed)

    def test_uncut(self):
        for full in (0, 1, 2, 3):
            idx, uv, t, chart = self.grid.assemble(self.fn, [self.grid.root], full)
            self.assertTrue(np.array_equal(self.faces, idx[t]))
            result = charts(self.xyz, self.faces, idx, uv, t, chart)
            self.assertLess(result["distortion"]["maximum"], 1e-7)
            self.assertEqual(result["seams"]["edges"], 0)
        nodes = self.grid.catalog(self.fn, 4, 2)
        self.assertEqual(solve(nodes)["selected"], [1])

    def test_cut(self):
        boxes = [(0, 0, 5, 4), (0, 4, 5, 8)]
        atlas = self.grid.assemble(self.fn, boxes)
        result = charts(self.xyz, self.faces, *atlas)
        self.assertEqual(result["charts"], 2)
        self.assertEqual(result["seams"]["length_vox"], 20.0)
        pairs = bridge(self.faces, atlas[-1])
        self.assertEqual(len(pairs), 5)
        for a, b in pairs:
            self.assertEqual(self.faces.ravel()[a], self.faces[b // 3, (b + 1) % 3])
        for subset in [boxes[:1], boxes + boxes]:
            with self.assertRaises(ValueError):
                self.grid.assemble(self.fn, subset)

    def test_malformed(self):
        for f in (self.faces[::-1], self.faces[:-1], self.faces[:, ::-1]):
            with self.assertRaises(ValueError):
                Lattice(self.xyz, f, self.seed)
        with self.assertRaises(ValueError):
            Lattice(self.xyz, self.faces, self.seed * 1.1)
        with self.assertRaises(ValueError):
            self.grid.fit(self.fn, (0, 0, 6, 8), False, True)
        with self.assertRaises(ValueError):
            Lattice(self.xyz * 0, self.faces, self.seed).assemble(
                self.fn, [self.grid.root]
            )
