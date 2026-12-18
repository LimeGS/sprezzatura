"""Check the full driver with deterministic native-protocol fixtures."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import quant_pipeline as qp

FAKE = """#!/usr/bin/env python3
import hashlib, json, os, struct, sys
from pathlib import Path
_, device, model, file, side, mode, *extra = sys.argv
n = int(side)**3
payload = sys.stdin.buffer.read()
scale = os.environ["SPREZZATURA_NN_SURFACE_INPUT"]
print("surface_input", scale, file=sys.stderr)
if mode == "calibrate":
    assert set(payload)=={1}
    layers = {"backbone.blocks.0.mlp.fc2": {
        "params":256,"macs":256,"input_max":[1]*16,"weight_max":[1]*16,"shape":[16,16]}}
    Path(extra[0]).write_text(json.dumps(dict(model=model, device=device, side=int(side),
         backend="fake", windows=1, layers=layers, surface_input=scale,
         checkpoint_sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest())))
elif mode == "profile":
    profile = json.loads(Path(extra[0]).read_bytes())
    assert profile["status"] == "candidate"
    assert profile["surface_input"] == scale
assert payload and len(payload)==n
shift = float(mode=="profile" and payload[0]==4)
for value in (1., shift, 1., 0., 0.):
    sys.stdout.buffer.write(struct.pack("=f", value)*n)
print("forward_ms 1.5", file=sys.stderr)
print("window 1 accelerated_total 0", file=sys.stderr)
"""


class Pipeline(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.binary = self.root / "fake"
        self.binary.write_text(FAKE)
        self.binary.chmod(0o700)
        self.checkpoint = self.root / "ck"
        self.checkpoint.write_bytes(b"fixture")
        self.dataset = self.root / "manifest"
        self.output = self.root / "study"

    def prepare(self, last=3):
        rows = []
        for split, value in zip(
            ("calibration", "search", "validation"), (1, 2, last), strict=True
        ):
            ct = self.root / split
            ct.write_bytes(bytes([value]) * 32**3)
            rows.append(
                {
                    "split": split,
                    "path": ct.name,
                    "sha256": qp.digest(ct),
                    "source": "fixture",
                    "volume": "test",
                    "origin_zyx": [32 * value, 0, 0],
                }
            )
        qp.save(
            self.dataset, {"side": 32, "schema": "sprezzatura-ct-v1", "windows": rows}
        )

    def invoke(self, stage="run", *opts):
        argv = [
            "pipeline",
            stage,
            "--binary",
            str(self.binary),
            "--checkpoint",
            str(self.checkpoint),
            "--model",
            "winding",
            "--output",
            str(self.output),
            "--dataset",
            str(self.dataset),
            "--sensitivity-budget",
            "1",
            "--budget",
            "2",
            *opts,
        ]
        with patch.object(sys, "argv", argv):
            qp.main()

    def test_pass_and_binding(self):
        self.prepare()
        self.invoke("run", "--adaptive")
        path = self.output / "profile.json"
        self.assertEqual(qp.read(path)["status"], "validated")
        before = qp.digest(path)
        self.invoke("validate")
        self.assertEqual(qp.digest(path), before)
        self.checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.invoke("validate")

    def test_scale_is_explicit_and_pinned_across_resume(self):
        self.prepare()
        key = "SPREZZATURA_NN_SURFACE_INPUT"
        with patch.dict(os.environ, {key: "raw"}):
            self.invoke("calibrate")
        self.assertEqual(qp.read(self.output / "study.json")["settings"][key], "scaled")
        self.assertEqual(
            qp.read(self.output / "calibration.json")["surface_input"], "scaled"
        )
        args = ("--surface-input", "raw", "--distill")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.invoke("run", *args)
        self.output = self.root / "raw"
        with patch.dict(os.environ, {key: "scaled"}):
            self.invoke("run", *args)
        self.invoke("validate", *args)
        for name in (
            "study",
            "calibration",
            "search-baseline",
            "candidate",
            "validation-baseline",
            "validation",
            "profile",
        ):
            self.assertEqual(
                qp.read(self.output / f"{name}.json")["surface_input"], "raw", name
            )
        profile = qp.read(self.output / "profile.json")
        self.assertEqual(profile["settings"][key], "raw")
        self.assertEqual(profile["schema"], "sprezzatura-precision-v2")
        self.assertEqual(profile["output_adapter"]["surface_input"], "raw")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.invoke("validate", "--distill")

    def test_legacy_binary_is_scaled_only(self):
        self.prepare()
        self.binary.write_text(
            FAKE.replace('print("surface_input", scale, file=sys.stderr)', "").replace(
                " surface_input=scale,", ""
            )
        )
        self.invoke("run")
        self.assertEqual(
            qp.read(self.output / "profile.json")["surface_input"], "scaled"
        )
        self.output = self.root / "raw"
        with self.assertRaisesRegex(ValueError, "surface input"):
            self.invoke("calibrate", "--surface-input", "raw")
        self.assertFalse((self.output / "calibration.json").exists())

    def test_reject_unrelated_scale_metadata(self):
        self.prepare()
        args = ("--surface-input", "raw")
        self.invoke("run", *args)
        for name in ("calibration", "search-baseline", "validation-baseline"):
            path = self.output / f"{name}.json"
            data = qp.read(path)
            qp.save(path, dict(data, surface_input="scaled"))
            with self.assertRaisesRegex(ValueError, "surface input"):
                self.invoke("validate", *args)
            qp.save(path, data)
        score = next((self.output / "validation-scores").glob("*.json"))
        data = qp.read(score)
        qp.save(score, dict(data, surface_input="scaled"))
        with self.assertRaisesRegex(ValueError, "cached score surface input"):
            self.invoke("validate", *args)
        qp.save(score, data)
        path = self.output / "sensitivity.json"
        data = qp.read(path)
        del data[0]["result"]["surface_input"]
        qp.save(path, data)
        with self.assertRaisesRegex(ValueError, "surface input"):
            self.invoke("optimize", *args)

    def test_missing_scale_during_bf16_forward(self):
        self.prepare()
        self.binary.write_text(
            FAKE.replace(
                'print("surface_input",', 'if mode != "bf16": print("surface_input",'
            )
        )
        with self.assertRaisesRegex(ValueError, "native benchmark surface input"):
            self.invoke("optimize", "--surface-input", "raw")
        self.assertFalse((self.output / "search-baseline.json").exists())

    def test_raw_is_only_for_winding(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "Winding"):
            self.invoke("calibrate", "--model", "qual", "--surface-input", "raw")

    def test_unseen_failure_and_lock(self):
        self.prepare(4)
        self.invoke()
        self.assertEqual(qp.read(self.output / "profile.json")["status"], "rejected")
        with self.assertRaisesRegex(ValueError, "holdout locked"):
            self.invoke("optimize", "--adaptive")

    def test_bad_cache(self):
        self.prepare()
        self.invoke("optimize")
        for file in (self.output / "search-scores").glob("*.json"):
            qp.save(file, dict(qp.read(file), profile_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "corrupt score cache"):
            self.invoke("validate")

    def test_no_false_accepts(self):
        raw = {
            "passed": False,
            "windows": [{"passed": False, "risk": 0.7}, {"passed": True, "risk": 0.2}],
        }
        self.assertFalse(qp.acceptable(raw, {"threshold": 0.8}, 0.5))
        self.assertTrue(qp.acceptable(raw, {"threshold": 0.7}, 0.5))
        self.assertFalse(qp.acceptable(raw, {"threshold": None}, 1))

    def test_dual_pass(self):
        x = np.ones((5, 8, 8, 8))
        y = np.zeros_like(x)
        z = qp.protected_maps(x, y, 2, True)
        self.assertTrue(np.all(z[1] == 1))
        self.assertEqual(np.count_nonzero(z == 0), 4 * 4**3)
        self.assertFalse(y.any())
        self.prepare()
        with self.assertRaisesRegex(ValueError, "two full forwards"):
            self.invoke("run", "--protect-phase")
        with self.assertRaisesRegex(ValueError, "original overlap"):
            self.invoke("run", "--adaptive", "--overlap-power", "2")

    def test_unscored_adapter_rejected(self):
        self.prepare()
        self.invoke("optimize")
        path = self.output / "candidate.json"
        qp.save(path, dict(qp.read(path), output_adapter={"unexpected": True}))
        with self.assertRaisesRegex(ValueError, "changed candidate"):
            self.invoke("validate")
        self.assertFalse((self.output / "holdout.json").exists())

    def test_distill_only_calibration(self):
        self.prepare()
        with patch.object(qp, "offline", wraps=qp.offline) as native:
            self.invoke(
                "run", "--distill", "--reference-border", "8", "--objective", "quality"
            )
            fits = [
                call.args for call in native.call_args_list if call.args[0] == "distill"
            ]
            self.assertTrue(fits)
            for _, profile, teacher, student in fits:
                self.assertEqual(teacher, self.output / "calibration.bin")
                self.assertEqual(student, profile.parent / "student.bin")
        data = qp.read(self.output / "profile.json")
        self.assertEqual(data["output_adapter"]["windows"], 1)
        self.assertTrue(
            qp.read(self.output / "validation.json")["timing"][
                "reference_pass_required"
            ]
        )
        (self.output / "calibration.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "changed teacher"):
            self.invoke(
                "validate",
                "--distill",
                "--reference-border",
                "8",
                "--objective",
                "quality",
            )

    def test_reconstruction_rejection(self):
        self.prepare()
        plan = self.root / "plan"
        rows = qp.read(self.dataset)["windows"]
        qp.save(plan, {rows[-1]["sha256"]: {"tile_sign": 1}})
        with patch.object(
            qp.quant_replay,
            "score_maps",
            return_value={"passed": False, "penalty": 3, "violations": ["area"]},
        ) as score:
            self.invoke(
                "run",
                "--coordinator",
                str(self.binary),
                "--reconstruction-plan",
                str(plan),
            )
        score.assert_called_once()
        self.assertEqual(score.call_args.args[2].name, "validation")
        self.assertEqual(score.call_args.args[5].name, "0")
        report = qp.read(self.output / "validation.json")
        self.assertEqual(report["status"], "rejected")
        self.assertIn("reconstruction: area", report["windows"][0]["violations"])

    def prepare_cost(self, packed=False, slow=False):
        self.prepare()
        fixture = FAKE.replace('"macs":256,', '"macs":32768,"cost_ms":0.6,')
        fixture = fixture.replace(
            "    Path(extra[0])",
            '    layers["decoder.block_192.first"] = next(iter(layers.values()))\n'
            "    Path(extra[0])",
        )
        if packed:
            fixture = (
                fixture.split("assert payload")[0]
                + """
assert len(payload) == (n if mode=="calibrate" else 2*n)
for i in range(len(payload)//n):
    for value in (1., 0., 1., 0., 0.):
        sys.stdout.buffer.write(struct.pack("=f", value)*n)
    latency = 1.5 if mode!="profile" else 1.0
    print("forward_ms", latency if i else 99, file=sys.stderr)
    print("accelerated_total", (i+1)*int(mode=="profile"), file=sys.stderr)
"""
            )
            if slow:
                fixture = fixture.replace(
                    "else 1.0", "else (2.0 if payload[0]==3 else 1.0)"
                )
        self.binary.write_text(fixture)

    def test_cost_study_and_cached_baseline(self):
        self.prepare_cost()
        args = ("--objective", "speed-quality", "--formats", "fp8")
        self.invoke("run", *args)
        frontier = qp.read(self.output / "frontier.json")
        self.assertEqual(frontier["surface_input"], "scaled")
        self.assertEqual(frontier["speed_source"], "modeled")
        self.assertEqual(frontier["frontier"][0]["layers"], 2)
        self.assertIsNone(frontier["lowest_error_at_speed"]["1.8"])
        report = qp.read(self.output / "validation.json")
        self.assertTrue(report["accepted"])
        self.assertAlmostEqual(report["speed"]["modeled_speedup"], 1.5 / 0.9)
        self.assertNotIn("measured_speedup", report["speed"])
        self.invoke("validate", *args)
        self.assertEqual(report, qp.read(self.output / "validation.json"))
        baseline = self.output / "search-baseline.json"
        before = qp.read(baseline)
        baseline.unlink()
        with self.assertRaisesRegex(ValueError, "missing BF16 reference"):
            self.invoke("optimize", *args)
        qp.save(baseline, dict(before, forward_ms=[17.0]))
        with self.assertRaisesRegex(ValueError, "corrupt score cache"):
            self.invoke("optimize", *args)
        qp.save(baseline, before)
        (self.output / "search-bf16.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed BF16 reference"):
            self.invoke("optimize", *args)

    def test_partial_dispatch_and_validation_latency_regression(self):
        self.prepare_cost(packed=True, slow=True)
        self.invoke(
            "run",
            "--objective",
            "speed-quality",
            "--formats",
            "fp8",
            "--device",
            "cuda:0",
            "--accelerate",
        )
        trials = qp.read(self.output / "search.json")
        self.assertTrue(trials[1]["result"]["unsupported"])
        self.assertNotIn("measured_speedup", trials[1]["cost"])
        frontier = qp.read(self.output / "frontier.json")
        self.assertEqual(frontier["speed_source"], "packed")
        self.assertEqual([p["trial"] for p in frontier["frontier"]], [0])
        self.assertTrue(qp.read(self.output / "candidate.json")["search_passed"])
        report = qp.read(self.output / "validation.json")
        self.assertEqual(report["speed"]["measured_speedup"], 0.75)
        self.assertTrue(report["raw_passed"])
        self.assertFalse(report["accepted"])

    def test_median_excludes_initialization(self):
        self.assertEqual(qp.forward_median({"forward_ms": [42]}), 42)
        self.assertEqual(qp.forward_median({"forward_ms": [120, 2, 4]}), 3)
