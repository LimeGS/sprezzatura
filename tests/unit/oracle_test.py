"""Run with python -m unittest discover -s tests -p 'oracle*.py'."""

import json
import math
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tools.oracles import oracle as o
from tools.oracles.schwarz_oracle import sweep_error


class TestOracle(unittest.TestCase):
    def test_standalone_oracles(self):
        root = Path(__file__).resolve().parents[2]
        runner = ["bash", "tools/oracles/run.sh"]
        subprocess.run([*runner, "oracle_test"], cwd=root, check=True)
        output = subprocess.check_output([*runner, "oracle"], cwd=root)
        self.assertEqual(
            json.loads(output), [o.run_case(name, None, None) for name in o.CASES]
        )

    def setUp(self):
        self.p, self.ref, self.m = o.frozen("ramp")
        self.field = list(map(float, self.ref.field))

    def compare(self, field, **kw):
        params = {"shape": self.p.shape, "mask": self.m["mask"], "units": "turns"}
        return o.compare(self.p, self.ref, self.m, field, **(params | kw))

    def test_nonfinite_transfer(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            sweep_error([0, 0], [0, 1], [0, math.nan])

    def test_frozen_cases(self):
        for name in o.CASES:
            p, ref, m = o.frozen(name)
            r = o.compare(
                p,
                ref,
                m,
                list(map(float, ref.field)),
                shape=p.shape,
                mask=m["mask"],
                units=m["units"],
            )
            self.assertEqual(r["status"], "PASS")
            self.assertEqual(r["out_of_range"], 0)
        self.assertEqual(
            self.field,
            [
                1.25 + 0.5 * x - 1.5 * y + 3.75 * z
                for z in range(2)
                for y in range(2)
                for x in range(3)
            ],
        )

    def test_swap_axes_and_constant(self):
        for bad in (
            [
                self.field[(y * 2 + z) * 3 + x]
                for z in range(2)
                for y in range(2)
                for x in range(3)
            ],
            [1.25] * 12,
        ):
            bad[0] = 1.25
            self.assertEqual(self.compare(bad)["status"], "FAIL")

    def test_shape_units_support(self):
        for kw in (
            {"shape": (3, 2, 2)},
            {"units": "raw"},
            {"mask": [False] * 12},
            {"mask": [True] * 11 + [False]},
        ):
            with self.assertRaises(ValueError):
                self.compare(self.field, **kw)

    def test_anchor_and_finiteness(self):
        for bad in (math.nextafter(1.25, 2), math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.compare([bad, *self.field[1:]])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            o.exact(replace(self.p, anchors=((0, 1.25), (0, 2))))

    def test_missing_row_or_anchor(self):
        p, ref, m = o.frozen("coupled")
        for changed in (
            replace(p, pairs=p.pairs[:-1]),
            replace(p, anchors=p.anchors[:-1]),
        ):
            bad = list(map(float, o.exact(changed).field))
            bad[11] = -1.75  # retain the prescribed value, test the free equations
            r = o.compare(p, ref, m, bad, shape=p.shape, units="turns", mask=m["mask"])
            self.assertGreater(r["out_of_range"], 0)
            self.assertGreater(r["relative_residual"], o.RTOL)
            self.assertEqual(r["status"], "FAIL")

    def test_residual_independent_of_field_gate(self):
        self.field[4] += self.m["field_atol"] / 2
        result = self.compare(self.field)
        self.assertEqual(result["out_of_range"], 0)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["worst_zyx"], [0, 1, 1])

    def test_corrupt_chunk(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            payload = b"WFPCG1 test 0\n1\n0\n0\n"
            digest = o.sha(payload)
            (root / "CURRENT").write_text(digest)
            (root / digest).write_bytes(payload)
            self.assertEqual(
                o.decoded(root, "test", 1, iterations=0, budget=1, anchors=((0, 1.0),))[
                    1
                ],
                [1.0],
            )
            (root / digest).write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "corrupt"):
                o.decoded(root, "test", 1, iterations=0, budget=1, anchors=((0, 1.0),))

    def test_rehashed_bad_cursor_or_anchor(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for cursor, r, p in [
                ("", 0, 0),
                ("0", 0, 0),
                ("01", 0, 0),
                ("1 2", 0, 0),
                ("1", 1, 0),
                ("1", 0, 1),
            ]:
                payload = f"WFPCG1 test {cursor}\n1\n{r}\n{p}\n".encode()
                digest = o.sha(payload)
                (root / "CURRENT").write_text(digest)
                (root / digest).write_bytes(payload)
                with self.assertRaises(ValueError):
                    o.decoded(
                        root, "test", 1, iterations=1, budget=1, anchors=((0, 1.0),)
                    )
