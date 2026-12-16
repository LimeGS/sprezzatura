"""Check the full driver with deterministic native-protocol fixtures."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import quant_pipeline as qp

FAKE = """#!/usr/bin/env python3
import hashlib, json, struct, sys
from pathlib import Path
_, device, model, file, side, mode, *extra = sys.argv
n = int(side)**3
payload = sys.stdin.buffer.read()
if mode == "calibrate":
    assert set(payload)=={1}
    layers = {"backbone.blocks.0.mlp.fc2": {
        "params":256,"macs":256,"input_max":[1]*16,"weight_max":[1]*16,"shape":[16,16]}}
    Path(extra[0]).write_text(json.dumps(dict(model=model, device=device, side=int(side),
         backend="fake", windows=1, layers=layers,
         checkpoint_sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest())))
elif mode == "profile":
    assert json.loads(Path(extra[0]).read_bytes())["status"] == "candidate"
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
        with patch.object(qp.quant_distill, "fit", wraps=qp.quant_distill.fit) as fit:
            self.invoke(
                "run", "--distill", "--reference-border", "8", "--objective", "quality"
            )
            self.assertTrue(fit.called)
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
        report = qp.read(self.output / "validation.json")
        self.assertEqual(report["status"], "rejected")
        self.assertIn("reconstruction: area", report["windows"][0]["violations"])
