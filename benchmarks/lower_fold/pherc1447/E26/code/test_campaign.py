import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from campaign import KIT, LEVELS, PILOT, block, digest, offline, read, save, verify
from metrics import bending, compile_kernel, measure, retention, seam


class Campaign(unittest.TestCase):
    def test_plan(self):
        from fullrun import candidates

        index = KIT / "tools/field_wsm_fibres.zarr.chunk_minmax_v1.bin"
        raw = np.fromfile(
            index,
            dtype=[("lo", "<f4"), ("hi", "<f4"), ("flags", "<u4"), ("aux", "<u4")],
            offset=144,
        )
        field = SimpleNamespace(
            chunk=np.array([64, 256, 256]),
            shape=np.array([12148, 3931, 4171]),
            dims=(190, 16, 17),
        )
        expected = list(
            candidates(field, {"phase": 0}, LEVELS, 12, raw.reshape(field.dims), 1.016)
        )
        self.assertEqual(expected, offline(KIT / "tools"))
        self.assertEqual(sum(len(k) == 1 for c, k in expected), 174)
        self.assertEqual(sum(c in PILOT and len(k) == 2 for c, k in expected), 9)

    def test_geometry(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
        t = np.array([[0, 1, 2], [3, 2, 1]])
        self.assertEqual(retention((p, t), None)["within_2vox"], 0.0)
        self.assertIsNone(retention(None, (p, t)))
        self.assertEqual(bending(p, t), 0)
        self.assertEqual(retention((p, t), (p, t))["within_2vox"], 1)
        self.assertEqual(retention((p, t), (p + [0, 0, 3], t))["within_2vox"], 0)
        self.assertEqual(seam(p, p + 10, 2, 0)[0]["over2"], 4)

    def test_rays(self):
        from edge import rays

        _, _, x = np.indices((32, 32, 32))
        p = np.array([[16, 10, 10], [16, 20, 10], [16, 10, 20]], float)
        t = np.array([[0, 1, 2]], dtype="i8")
        result = rays(
            x.astype(float),
            np.where(x >= 16, 200, 10),
            np.zeros(3),
            np.zeros(3),
            (p, t),
            (p, t),
        )
        self.assertEqual(result["valid"], 1)
        self.assertEqual(*result["p95_vox"])

    def test_atlas(self):
        from atlas_preview import raster

        pts = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        g, m, _ = raster(pts, np.array([[0, 1, 2]]), np.array([0.0, 20.0, 40.0]))
        self.assertEqual(m.sum(), 6)
        self.assertEqual(g[1, 1], 30)
        self.assertFalse(m[2, 2])

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            d = {
                "coord": [0, 0, 0],
                "signature": "a",
                "levels": {"-90": {"status": "outside_range"}},
                "field_sources": {"a": "b"},
                "output_sha256": {},
            }
            save(p / "done.json", d)
            verify(p, [0, 0, 0], [-90], "a")
            for c, k, s in [
                ([0, 0, 1], [-90], "a"),
                ([0, 0, 0], LEVELS, "a"),
                ([0, 0, 0], [-90], "b"),
            ]:
                with self.assertRaises(ValueError):
                    verify(p, c, k, s)
            (p / "extra").touch()
            with self.assertRaises(ValueError):
                verify(p, [0, 0, 0], [-90], "a")

    def test_synthetic(self):
        from test_runner import write_fixture

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            axis, field, ct, _ = write_fixture(root)
            for group in ("AB", "CD"):
                out = root / group
                cmd = [
                    sys.executable,
                    str(KIT / "tools/fullrun.py"),
                    "run",
                    "--cli",
                    os.environ["SPZ_CLI"],
                    "--out",
                    str(out),
                    "--field",
                    str(field),
                    "--ct",
                    str(ct),
                    "--axis",
                    str(axis),
                    "--axis-units",
                    "um",
                    "--h",
                    "-1",
                    "--phase",
                    "0",
                    "--sheet-step",
                    "1.016",
                    "--retain-cli",
                ]
                if group == "AB":
                    cmd.append("--control")
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                for folder in out.glob("b_*"):
                    d = read(folder / "done.json")
                    c = d["coord"]
                    verify(folder, c, LEVELS, digest(out / "settings.json"))
                    target = root / "pilot" / block(c)
                    target.mkdir(parents=True, exist_ok=True)
                    (target / group).symlink_to(out)
                    save(target / "paired.json", {"blocks": 1})
            coords = [tuple(read(p / "done.json")["coord"]) for p in out.glob("b_*")]
            result = measure(root, coords, compile_kernel(root))
            self.assertTrue(any("90" in row for row in result.values()))
            self.assertTrue(any("91" in row for row in result.values()))


if __name__ == "__main__":
    unittest.main()
