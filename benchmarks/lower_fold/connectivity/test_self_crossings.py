"""Exercise a two-face crossing, rollback and vertex exclusions."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from self_crossings import compare, compile_kernel


class TestSelf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.lib = compile_kernel(Path(cls.tmp.name))

    def setUp(self):
        p = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.2, 0.2, -1.0],
                [0.2, 0.2, 1.0],
                [2.0, 0.2, 1.0],
            ]
        )
        self.start = p.copy()
        self.start[3, 2] = 0.5
        self.end = p.copy()
        self.t = np.array([[0, 1, 2], [3, 4, 5]], "i4")

    def result(self, q, p):
        a = {"p": q, "x": np.arange(len(q)), "y": np.zeros(len(q), "i4")}
        return compare(self.lib, a, p, self.t)

    def test_created_and_fixed(self):
        stats, data = self.result(self.start, self.end)
        self.assertEqual(
            (stats["before"], stats["after"], stats["new"], stats["fixed"]),
            (0, 1, 1, 0),
        )
        self.assertEqual(data["new_indices"].tolist(), [[0, 1]])
        self.assertEqual(data["new_faces"].tolist(), [self.t.tolist()])
        stats, _ = self.result(self.end, self.start)
        self.assertEqual((stats["new"], stats["fixed"]), (0, 1))

    def test_two_active_faces_count_once(self):
        self.end[0, 2] = 0.05
        stats, _ = self.result(self.start, self.end)
        self.assertEqual((stats["tested_faces"], stats["new"]), (2, 1))

    def test_shared_vertex_excluded(self):
        self.t[1, 2] = 0
        stats, _ = self.result(self.start, self.end)
        self.assertEqual(stats["new"], 0)

    def test_unchanged_pairs_are_outside_scope(self):
        stats, _ = self.result(self.end, self.end)
        self.assertEqual((stats["tested_faces"], stats["new"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
