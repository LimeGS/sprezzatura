import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import paired


class TestPaired(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lock = self.root / "lock"
        self.folder = self.root / "run"
        source = self.root / "input"
        source.write_bytes(b"123")
        self.spec = {
            "case": "copy",
            "phase": "P01",
            "input": str(source),
            "seed": 123,
            "pairs": 2,
            "warmups": 0,
            "threads": 1,
            "timeout_s": 3,
        }
        for role, body in {
            "reference": "dst.write_bytes(src.read_bytes())",
            "candidate": "dst.write_text(str(int(src.read_text())))",
            "verifier": """
import hashlib, json
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps(dict(status="PASS" if src.read_bytes()==dst.read_bytes() else "FAIL",
    backend="cpu",implementation_sha256=digest(Path(Path("binary.txt").read_text())),input_sha256=digest(src),output_sha256=digest(dst),metrics={"size":dst.stat().st_size})))
""",
        }.items():
            adapter = self.root / role
            adapter.write_text(
                f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\nsrc,dst=map(Path,sys.argv[1:])\n"
                + (
                    'Path("binary.txt").write_text(__file__)\n'
                    if role != "verifier"
                    else ""
                )
                + body
                + "\n"
            )
            adapter.chmod(0o755)
            self.spec[role] = {
                "entry": str(adapter),
                "implementation": str(adapter),
                "revision": paired.digest(adapter),
                "dependencies": [],
            }

    def test_run_and_report(self):
        paired.freeze(self.spec, self.lock)
        with self.assertRaises(FileExistsError):
            paired.freeze(self.spec, self.lock)
        result = paired.run(self.lock, self.folder)
        self.assertEqual(result["valid_pairs"], 2)
        self.assertEqual(result["status"], "INCONCLUSIVE")
        self.assertEqual(paired.report(self.folder), result)
        self.assertEqual(len((self.folder / "samples.csv").read_text().splitlines()), 5)
        with self.assertRaises(FileExistsError):
            paired.run(self.lock, self.folder)
        with (
            patch.object(paired, "__file__", str(self.lock)),
            self.assertRaisesRegex(ValueError, "harness drift"),
        ):
            paired.report(self.folder)
        host = self.folder / "host.json"
        original = host.read_bytes()
        host.chmod(0o644)
        host.write_text("{}")
        with self.assertRaisesRegex(ValueError, "host drift"):
            paired.report(self.folder)
        host.write_bytes(original)
        records = self.folder / "samples.json"
        data = json.loads(records.read_text())
        data["samples"][0]["run"]["elapsed_ns"] += 1
        records.chmod(0o644)
        records.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "sample drift"):
            paired.report(self.folder)

    def test_reject_drift_and_self_comparison(self):
        paired.freeze(self.spec, self.lock)
        Path(self.spec["input"]).write_text("different")
        with self.assertRaisesRegex(ValueError, "drift"):
            paired.run(self.lock, self.folder)
        self.assertFalse(self.folder.exists())
        self.spec["candidate"]["implementation"] = self.spec["reference"][
            "implementation"
        ]
        with self.assertRaisesRegex(ValueError, "identical implementation"):
            paired.identity(self.spec)
        self.spec["candidate"] = self.spec["reference"]
        with self.assertRaisesRegex(ValueError, "identical"):
            paired.identity(self.spec)

    def test_reject_misreported_implementation(self):
        self.spec["candidate"]["implementation"] = self.spec["input"]
        paired.freeze(self.spec, self.lock)
        result = paired.run(self.lock, self.folder)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(len(result["failures"]), 2)

    def test_reject_failed_quality(self):
        Path(self.spec["input"]).write_text("00123")
        paired.freeze(self.spec, self.lock)
        result = paired.run(self.lock, self.folder)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(len(result["failures"]), 2)
        self.assertEqual(result["valid_pairs"], 0)
        self.assertEqual(len(paired.load(self.folder / "samples.json")["samples"]), 4)

    def test_statistics_and_warmup_failure(self):
        self.spec.update(pairs=10, warmups=2)
        rows = []
        for stage, pair, role in paired.schedule(self.spec):
            elapsed = 10 if role == "reference" else 5
            rows.append(
                {
                    "stage": stage,
                    "pair": pair,
                    "role": role,
                    "status": "PASS",
                    "run": {"elapsed_ns": elapsed - 1},
                    "check": {"elapsed_ns": 1},
                    "artifacts": "case",
                }
            )
        self.assertEqual(sum(row["role"] == "reference" for row in rows[::2]), 6)
        stats = paired.summarize(self.spec, rows)
        self.assertEqual(stats["status"], "PASS")
        self.assertEqual(stats["metrics"]["s"]["ci95"], [2, 2])
        self.assertEqual(stats["metrics"]["reduction_pct"]["median"], 50)
        self.assertFalse(stats["promoted"])
        for row in rows:
            if row["role"] == "candidate":
                row["run"]["elapsed_ns"] = 14
        regression = paired.summarize(self.spec, rows)
        self.assertFalse(regression["non_regression"])
        self.assertEqual(regression["metrics"]["reduction_pct"]["median"], -50)
        rows[0]["status"] = "FAIL"
        self.assertEqual(paired.summarize(self.spec, rows)["status"], "FAIL")
        with self.assertRaisesRegex(ValueError, "incomplete schedule"):
            paired.summarize(self.spec, rows[:-1])
