"""Installed SDK integration. Run in an isolated venv with native and SDK scripts on PATH."""

import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import sprezzatura as sp


class SDK(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.problem = self.root / "problem with spaces.rows"
        self.workspace = self.root / "native run"
        shutil.copyfile(fixtures / "coupled.rows", self.problem)
        self.session = sp.Session(self.problem, self.workspace, backend="cpu")

    def test_minimal(self):
        for package in ("torch", "scipy", "numpy", "numba", "fastapi"):
            self.assertIsNone(importlib.util.find_spec(package))
        self.assertEqual(self.session.plan.nodes, 12)
        self.assertFalse(self.workspace.exists())
        with self.assertRaisesRegex(ValueError, "cpu"):
            sp.inspect(self.problem, backend="cuda")
        with self.assertRaisesRegex(sp.EngineError, "install"):
            sp.inspect(self.problem, backend="cpu", executable=self.root / "absent")

    def test_resume_and_cli(self):
        partial = self.session.solve(1)
        self.assertFalse(partial.converged)
        self.assertEqual(self.session.verify(), partial)
        proc = subprocess.run(
            ["sprezzatura", "verify", self.problem, self.workspace],
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(json.loads(proc.stdout)["converged"])
        resumed = json.loads(
            subprocess.check_output(
                ["sprezzatura", "resume", self.problem, self.workspace, "99"]
            )
        )
        self.assertTrue(resumed["converged"])
        self.assertEqual(resumed["binary_sha256"], self.session.binary_sha256)
        checked = self.session.verify()
        self.assertEqual(tuple(resumed["field"]), checked.field)
        self.assertEqual(checked, self.session.resume(0))
        direct = json.loads(
            subprocess.check_output(
                [
                    "sprezzatura-native",
                    "solve",
                    self.problem,
                    self.root / "direct",
                    "100",
                ]
            )
        )
        self.assertEqual(tuple(direct["field"]), checked.field)
        self.assertEqual(direct["iterations"], checked.iterations)
        self.assertEqual(
            (self.root / "direct" / "CURRENT").read_bytes(),
            (self.workspace / "CURRENT").read_bytes(),
        )

    def test_schwarz_persistence(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        self.assertEqual(session.plan.blocks, 3)
        partial = session.solve(2)
        self.assertFalse(partial.converged)
        self.assertEqual(session.verify(), partial)
        pointer = (self.workspace / "CURRENT").read_bytes()
        with self.assertRaises(sp.EngineError):
            self.session.resume(1)
        with self.assertRaises(sp.EngineError):
            sp.Session(
                self.problem, self.workspace, backend="cpu", block_size=5
            ).resume(1)
        self.assertEqual(pointer, (self.workspace / "CURRENT").read_bytes())
        resumed = json.loads(
            subprocess.check_output(
                [
                    "sprezzatura",
                    "--block-size",
                    "4",
                    "resume",
                    self.problem,
                    self.workspace,
                    "126",
                ]
            )
        )
        verified = session.verify()
        self.assertTrue(verified.converged)
        self.assertEqual(verified.method, "multiplicative-schwarz")
        self.assertEqual(verified.field, tuple(resumed["field"]))
        self.assertEqual(verified.iterations, resumed["iterations"])
        direct = sp.Session(
            self.problem, self.root / "continuous", backend="cpu", block_size=4
        )
        self.assertEqual(direct.solve(128), verified)
        self.assertEqual(
            (self.root / "continuous" / "CURRENT").read_bytes(),
            (self.workspace / "CURRENT").read_bytes(),
        )

    def test_convergence_receipt_boundary(self):
        solved = self.session.solve(100)
        self.assertTrue(solved.converged)
        edge = math.nextafter(solved.rtol, math.inf)
        for relative in (1.0, math.nextafter(edge, math.inf), edge, solved.rtol):
            with self.subTest(relative=relative):
                data = asdict(solved) | {"relative_residual": relative}
                response = subprocess.CompletedProcess([], 0, stdout=json.dumps(data))
                with patch("subprocess.run", return_value=response):
                    if relative > edge:
                        with self.assertRaisesRegex(sp.EngineError, "receipt"):
                            self.session.verify()
                    else:
                        self.assertTrue(self.session.verify().converged)

    def test_wrong_problem(self):
        self.session.solve(1)
        before = (self.workspace / "CURRENT").read_bytes()
        shutil.copyfile(fixtures / "ramp.rows", self.problem)
        with self.assertRaisesRegex(sp.EngineError, "changed"):
            self.session.resume(1)
        with self.assertRaises(sp.EngineError):
            sp.Session(self.problem, self.workspace, backend="cpu").resume(1)
        self.assertEqual((self.workspace / "CURRENT").read_bytes(), before)

    def test_invalid_requests(self):
        for invalid in (-1, True, 0.5, 1_000_001):
            with self.assertRaises(ValueError):
                self.session.solve(invalid)
        self.assertFalse(self.workspace.exists())
        self.problem.write_bytes(b"truncated")
        with self.assertRaises(sp.EngineError):
            sp.inspect(self.problem, backend="cpu")


if __name__ == "__main__":
    fixtures = Path(sys.argv.pop(1)).resolve()
    unittest.main()
