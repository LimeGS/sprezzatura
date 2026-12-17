"""Paired forward protocol, timings, native geometry and exact precision checks."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import quant_bf16 as bench

NATIVE = """#!/usr/bin/env python3
import os, struct, sys
device, model, ck, side, mode = sys.argv[1:]
assert mode == "bf16"
n = int(side)**3
print(model, mode, "cpu reference bf16 channel-first", file=sys.stderr)
option = os.getenv("SPREZZATURA_NN_FIXTURE")
if model == "winding" and option != "legacy":
    scale = os.environ["SPREZZATURA_NN_SURFACE_INPUT"]
    print("surface_input", "scaled" if option == "wrong" else scale, file=sys.stderr)
i = 0
while cube := sys.stdin.buffer.read(n):
    assert len(cube) == n
    t = 1000 if i==0 else (4 if option else 8)*cube[0]
    print("forward_ms", float("nan") if option=="bad" else t, file=sys.stderr)
    shift = {"zero": -0., "shift": 0.25, "nan": float("nan")}.get(option, 0.)
    if model=="qual":
        assert option in (None, "fast")
        values = (1., 0.)
    else:
        values = (1., shift, 1., 0., 0.)
    for value in values:
        sys.stdout.buffer.write(struct.pack("=f",value)*n)
    i += 1
"""

RIDGE = """#!/usr/bin/env python3
import struct,sys
data=sys.stdin.buffer.read()
assert len(data)==2*64**3*4
if sys.argv[1]=="ridge":
    sys.stdout.buffer.write(struct.pack("=I10fI", 1,1,0,2,1,0,0,0,0,1,0.5,0))
else:
    assert sys.argv[1]=="ridge-risk"
    print("0.5")
"""


class PairedBF16(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.binary = self.root / "quant"
        self.output = self.root / "report.json"
        self.worker = self.root / "sprezzatura-nn"
        for path, src in ((self.binary, NATIVE), (self.worker, RIDGE)):
            path.write_text(src)
            path.chmod(0o700)

    def invoke(self, setting="fast", model="winding", rounds=1, warmup=1, extra=()):
        side = 64 if model == "qual" else 32
        cubes = []
        for value in (1, 2):
            path = self.root / f"{value}.raw"
            path.write_bytes(bytes([value]) * side**3)
            cubes.append(str(path))
        args = [
            "--baseline",
            str(self.binary),
            "--candidate",
            str(self.binary),
            "--model",
            model,
            "--checkpoint",
            str(self.binary),
            "--candidate-setting",
            f"SPREZZATURA_NN_FIXTURE={setting}",
            "--output",
            str(self.output),
            "--side",
            str(side),
            "--rounds",
            str(rounds),
            "--warmup",
            str(warmup),
            *extra,
            *cubes,
        ]
        with redirect_stdout(io.StringIO()):
            bench.main(args)
        return json.loads(self.output.read_bytes())

    def test_order_warmup_and_paired_medians(self):
        result = self.invoke(rounds=2)
        self.assertTrue(result["passed"])
        self.assertEqual(result["speedup"], 2.0)
        self.assertEqual(result["candidate"]["samples"], 4)
        self.assertEqual(result["candidate"]["median_ms"], 6.0)
        self.assertEqual(result["candidate"]["p95_ms"], 8.0)
        a, b = result["rounds"]
        self.assertEqual(a["order"], ["baseline", "candidate"])
        self.assertEqual(b["order"], ["candidate", "baseline"])
        self.assertEqual(a["baseline"]["warmup_ms"], [1000.0])
        self.assertEqual(b["candidate"]["forward_ms"], [4.0, 8.0])
        self.assertTrue(a["windows"][0]["warmup"])
        self.assertEqual(
            b["windows"][1]["geometry"]["metrics"]["full"]["level_changes"], 0
        )

    def test_surface_input_shared_between_builds(self):
        result = self.invoke(extra=("--surface-input", "raw"))
        self.assertEqual(result["surface_input"], "raw")
        for arm in ("baseline", "candidate"):
            self.assertEqual(
                result[arm]["settings"]["SPREZZATURA_NN_SURFACE_INPUT"], "raw"
            )

    def test_legacy_binary_is_scaled(self):
        with patch.dict(os.environ, SPREZZATURA_NN_SURFACE_INPUT="raw"):
            result = self.invoke("legacy")
        self.assertEqual(result["surface_input"], "scaled")

    def test_raw_needs_matching_binary(self):
        for option in ("legacy", "wrong"):
            with (
                self.subTest(option=option),
                self.assertRaisesRegex(ValueError, "surface input"),
            ):
                self.invoke(option, extra=("--surface-input", "raw"))
            self.assertFalse(self.output.exists())

    def test_no_unpaired_scale_or_raw_qual(self):
        with self.assertRaisesRegex(ValueError, "surface input"):
            self.invoke(
                extra=("--candidate-setting", "SPREZZATURA_NN_SURFACE_INPUT=raw")
            )
        with self.assertRaisesRegex(ValueError, "Winding"):
            self.invoke(model="qual", extra=("--surface-input", "raw"))

    def test_qual_native_coverage(self):
        row = self.invoke(model="qual")["rounds"][0]["windows"][1]
        self.assertEqual(row["geometry"]["metrics"]["ridge"][0]["matched_nodes"], 1)

    def test_signed_zero_fails_even_if_geometry_passes(self):
        with self.assertRaises(SystemExit) as exc:
            self.invoke("zero")
        self.assertEqual(exc.exception.code, 1)
        report = json.loads(self.output.read_bytes())
        self.assertFalse(report["passed"])
        row = report["rounds"][0]["windows"][1]
        self.assertEqual(row["different_values"], 32**3)
        self.assertEqual(row["max_abs"], 0.0)
        self.assertTrue(row["geometry"]["passed"])

    def test_phase_error(self):
        with self.assertRaises(SystemExit):
            self.invoke("shift")
        row = json.loads(self.output.read_bytes())["rounds"][0]["windows"][1]
        self.assertEqual(row["max_abs"], 0.25)
        self.assertFalse(row["geometry"]["passed"])

    def test_nonfinite_and_bad_protocol(self):
        with self.assertRaisesRegex(ValueError, "warmup"):
            self.invoke(warmup=0)
        with self.assertRaisesRegex(ValueError, "timings"):
            self.invoke("bad")
        with self.assertRaises(SystemExit):
            self.invoke("nan")
        row = json.loads(self.output.read_bytes())["rounds"][0]["windows"][1]
        self.assertFalse(row["finite"])
        self.assertIsNone(row["max_abs"])

    def test_unequal_rounds_fail_even_when_pair_matches(self):
        forward = bench.forward

        def changed(*args):
            out = forward(*args)
            if runner.call_count > 2:
                out["maps_sha256"] = "changed"
            return out

        with (
            patch.object(bench, "forward", side_effect=changed) as runner,
            self.assertRaises(SystemExit),
        ):
            self.invoke(rounds=2)
        report = json.loads(self.output.read_bytes())
        self.assertFalse(report["baseline"]["repeatable"])
        self.assertFalse(report["passed"])
