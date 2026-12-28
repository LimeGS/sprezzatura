import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from patch_audit import charts
from patch_turn import strip_native as native
from patch_turn import strips as generate


def make(mask, rng=None):
    h, w = np.array(mask.shape) + 1
    quad = np.full((h, w), -1, "i4")
    sites = np.flatnonzero(np.pad(mask, ((0, 1), (0, 1))).ravel())
    if rng is not None:
        rng.shuffle(sites)
    quad.ravel()[sites] = np.arange(len(sites))
    faces = (sites[:, None] + [w, 0, 1, w, 1, w + 1]).astype("i4").reshape(-1, 3)
    points = np.zeros((h, w, 3))
    points[:, :, 1], points[:, :, 0] = np.mgrid[:h, :w]
    if rng is not None:
        points[:, :, 2] = rng.normal(0, 0.5, size=(h, w))
    return SimpleNamespace(
        w=w,
        h=h,
        points=points,
        ids=np.arange(w * h, dtype="i4").reshape(h, w),
        quad=quad,
        faces=faces,
    )


def minimum(mask):
    i = np.flatnonzero(mask.ravel())
    modes = np.zeros((2 ** len(i), *mask.shape), bool)
    modes.reshape(len(modes), -1)[:, i] = (
        np.arange(len(modes))[:, None] >> np.arange(len(i))
    ) & 1
    h = mask & ~modes
    v = mask & modes
    return int(
        (
            mask.sum()
            - (h[:, :, 1:] & h[:, :, :-1]).sum((1, 2))
            - (v[:, 1:] & v[:, :-1]).sum((1, 2))
        ).min()
    )


class Strips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        lib = Path(cls.tmp.name) / "strips.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("patch_strips.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        cls.fn = native(lib)

    def check(self, g, mode):
        index, uv, tri, chart, s = generate(g, self.fn, mode)
        r = charts(g.points.reshape(-1, 3), g.faces, index, uv, tri, chart)
        self.assertEqual(s[0], r["charts"])
        self.assertEqual(s[3], r["seams"]["edges"])
        self.assertAlmostEqual(s[4], r["seams"]["length_vox"])
        self.assertLess(s[5], 1.0e-10)
        self.assertTrue(r["pass"])
        return s

    def test_obstacles(self):
        rng = np.random.default_rng(587)
        for _ in range(100):
            mask = rng.random((3, 4)) < 0.7
            g = make(mask, rng)
            self.assertEqual(self.check(g, 2)[1], minimum(mask))

    def test_rectangle(self):
        mask = np.ones((4, 9), bool)
        for mode, count in enumerate([4, 9, 4]):
            self.assertEqual(self.check(make(mask), mode)[0], count)

    def test_self_overlap(self):
        mask = np.ones((1, 20), bool)
        g = make(mask)
        t = np.linspace(0, -3 * np.pi, g.w)
        g.points[:, :, 0] = np.array([3.0, 4.0])[:, None] * np.cos(t)
        g.points[:, :, 1] = np.array([3.0, 4.0])[:, None] * np.sin(t)
        self.assertEqual(self.check(g, 0)[0], 2)

    def test_bad_input(self):
        g = make(np.ones((2, 2), bool))
        g.quad[1, 1] = 0
        with self.assertRaises(ValueError):
            generate(g, self.fn, 2)
        g = make(np.ones((2, 2), bool))
        g.points[:] = 0.0
        with self.assertRaises(ValueError):
            generate(g, self.fn, 2)
