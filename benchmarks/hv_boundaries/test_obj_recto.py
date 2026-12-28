"""Exercise the native whole-OBJ command without external data."""

import itertools
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np


def volume(path, a):
    path.mkdir(parents=True)
    size = 16
    meta = {
        "zarr_format": 2,
        "shape": list(a.shape),
        "chunks": [size] * 3,
        "dtype": a.dtype.str,
        "compressor": None,
        "filters": None,
        "fill_value": 0,
        "order": "C",
    }
    (path / ".zarray").write_text(json.dumps(meta))
    for k in itertools.product(*(range(n // size) for n in a.shape)):
        slices = tuple(slice(i * size, (i + 1) * size) for i in k)
        (path / ".".join(map(str, k))).write_bytes(a[slices].tobytes())


class Whole(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.cli = Path(
            os.environ.get("SPREZZATURA", "build/e6cli/sprezzatura")
        ).resolve()
        ct = np.zeros((64, 64, 64), np.uint8)
        ct[29:36] = 150
        volume(self.path / "ct", ct)
        volume(
            self.path / "w",
            np.broadcast_to(
                np.arange(32, dtype="<f4")[:, None, None] / 10, (32, 32, 32)
            ),
        )
        self.p = np.array(
            [[17, 17, 32], [43, 17, 32], [43, 43, 32], [17, 43, 32], [5, 5, 5]]
        )
        self.tail = """# seams and negative indices
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vt 0.2 0.3
vn 0 0 1
usemtl sheet
g first
f -5/1/1 -4/2/1 -3/3/1
g second
f 1/5/1 3/3/1 4/4/1
"""
        self.obj = self.path / "source.obj"
        self.write(self.p)
        np.save(
            self.path / "model",
            np.c_[np.arange(48), np.tile([-2, 0, -1, -1, -2, 0, 2, 4], (48, 1))],
        )

    def write(self, p):
        self.obj.write_text(
            "".join("v " + " ".join(map(str, row)) + "\n" for row in p) + self.tail
        )

    def run_obj(self, out, *args, ok=True):
        cmd = [
            self.cli,
            "correct-mesh",
            "--mesh",
            "source.obj",
            "--ct",
            "ct",
            "--field",
            "w",
            "--method",
            "e6",
            "--forest",
            "model.npy",
            "--output",
            out,
            *args,
        ]
        res = subprocess.run(
            cmd, cwd=self.path, check=False, capture_output=True, text=True
        )
        self.assertEqual(res.returncode == 0, ok, res.stderr)
        if not ok:
            return
        report = json.loads(res.stdout)
        self.assertEqual(report["supported"], 4)
        text = (self.path / out).read_text()
        self.assertTrue(text.endswith(self.tail))
        return np.array(
            [
                list(map(float, s.split()[1:]))
                for s in text.splitlines()
                if s.startswith("v ")
            ]
        )

    def test_attributes_blocks_and_refusal(self):
        data = self.obj.read_bytes()
        x = self.run_obj("a.obj", "--block-size", "16")
        y = self.run_obj("b.obj", "--block-size", "128")
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x[:4], self.p[:4] - [0, 0, 2])
        np.testing.assert_array_equal(x[4], self.p[4])
        self.assertEqual(data, self.obj.read_bytes())
        self.run_obj("a.obj", ok=False)
        self.assertEqual(
            (self.path / "a.obj").read_bytes(), (self.path / "b.obj").read_bytes()
        )

    def test_polygon_units_and_direction(self):
        self.tail = "f 4 3 2 1\n"
        self.write(self.p * 8.64)
        v = self.run_obj("quad.obj", "--units", "um")
        np.testing.assert_allclose(v[:4], (self.p[:4] - [0, 0, 2]) * 8.64)
        self.run_obj("bad.obj", "--block-size", "0", ok=False)
        self.run_obj("mixed.obj", "--config", "invalid", ok=False)
        self.assertFalse((self.path / "bad.obj").exists())

    def test_reject_indices_and_empty_support(self):
        self.run_obj("wrong.obj", "--field-origin-vox", "1000,0,0", ok=False)
        self.tail = "f 0 1 2\n"
        self.write(self.p)
        self.run_obj("bad.obj", ok=False)
        self.assertFalse((self.path / "bad.obj").exists())
        self.assertFalse((self.path / "wrong.obj").exists())


if __name__ == "__main__":
    unittest.main()
