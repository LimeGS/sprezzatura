import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.qualification.evidence import rows


class Evidence(unittest.TestCase):
    def test_corruption_and_false_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = json.dumps(
                {
                    "dirty": False,
                    "results": [{"check": "native", "status": "PASS", "exit": 1}],
                }
            ).encode()
            (root / "result.json").write_bytes(data)
            (root / "SHA256").write_text(
                hashlib.sha256(data).hexdigest() + "  result.json\n"
            )
            with self.assertRaisesRegex(ValueError, "contradictory"):
                list(rows(root))
            (root / "result.json").write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "drift"):
                list(rows(root))

    def test_missing_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for results in (
                [],
                [
                    {
                        "check": "oracle",
                        "status": "PASS",
                        "exit": 0,
                        "command": [
                            "python",
                            "tools/oracles/oracle.py",
                            "--native",
                            "exe",
                            "--case",
                            "ramp",
                        ],
                        "output": json.dumps(
                            [
                                {
                                    "status": "PASS",
                                    "case": "ramp",
                                    "checks": {},
                                    "input_sha256": "1" * 64,
                                    "manifest_sha256": "2" * 64,
                                    "max_native_vs_core": None,
                                }
                            ]
                        ),
                        "errors": "",
                        "duration": 1,
                    }
                ],
            ):
                data = json.dumps(
                    {
                        "dirty": False,
                        "status": "PASS",
                        "results": results,
                        "reference": "exact only",
                        "candidate": "1" * 40,
                        "platform": {},
                        "verifier": "2" * 64,
                    }
                ).encode()
                (root / "result.json").write_bytes(data)
                (root / "SHA256").write_text(
                    hashlib.sha256(data).hexdigest() + "  result.json\n"
                )
                with self.subTest(results=results), self.assertRaises(ValueError):
                    list(rows(root))

    def test_wrong_core_commit(self):
        from tools.oracles import oracle
        from tools.qualification.evidence import validate_cases

        problem, ref, manifest = oracle.frozen("ramp")
        field = list(map(float, ref.field))
        case = {
            "case": "ramp",
            "status": "PASS",
            "frozen": "PASS",
            "input_sha256": manifest["prepared_sha256"],
            "manifest_sha256": oracle.sha((oracle.FIXTURES / "ramp.json").read_bytes()),
            "max_native_vs_core": None,
            "worst_native_vs_core_zyx": None,
            "checks": {
                "core": {
                    "receipt": {
                        "field": field,
                        "relative_residual": 0,
                        "converged": True,
                        "commit": "0" * 40,
                        "dtype": "float64",
                        "preconditioner": "jacobi",
                        "reason": "converged",
                    },
                    "metrics": oracle.compare(
                        problem,
                        ref,
                        manifest,
                        field,
                        shape=problem.shape,
                        mask=manifest["mask"],
                        units="turns",
                    ),
                }
            },
        }
        with self.assertRaisesRegex(ValueError, "core identity"):
            validate_cases(
                "reference",
                [
                    "python",
                    "tools/oracles/oracle.py",
                    "--core",
                    "core",
                    "--case",
                    "ramp",
                ],
                [case],
            )
