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

    def test_observation_conversion(self):
        manifest = json.loads((fixtures / "coupled.json").read_bytes())
        data = [list(manifest["gradient_xyz_turns_per_um"]) for _ in range(12)]
        inputs = {
            "gradients_xyz": data,
            "weights": [
                1 + x + 2 * y + z for z in range(2) for y in range(2) for x in range(3)
            ],
            "shape_zyx": (2, 2, 3),
            "spacing_xyz_um": (2, 3, 5),
            "anchors": manifest["anchors"],
            "pairs": [(i, j, 2.5) for i, j in manifest["pairs"]],
        }
        problem = sp.FieldProblem.from_observations(**inputs)
        data[0][0] = 5000
        path = problem.write(self.root / "converted.rows")
        self.assertEqual(sp.inspect(path, backend="cpu"), self.session.plan)
        with self.assertRaises(FileExistsError):
            problem.write(path)
        for change in (
            {"anchors": []},
            {"anchors": [(0, 10**500)]},
            {"anchors": [(0, 0), (0, 1)]},
            {"weights": [0] * 12},
            {"pairs": [(0, 12, 1)]},
            {"spacing_xyz_um": (1, 2, float("nan"))},
        ):
            with self.assertRaises(ValueError):
                sp.FieldProblem.from_observations(**(inputs | change))
        edge = sp.FieldProblem.from_observations(
            [(1, 0, 0), (3, 0, 0)],
            [2, 4],
            shape_zyx=(1, 1, 2),
            spacing_xyz_um=(3, 1, 1),
            anchors=[(0, 2)],
        )
        run = sp.Session(
            edge.write(self.root / "edge.rows"), self.workspace, backend="cpu"
        )
        self.assertEqual(run.solve(1).field, (2, 8))

    def test_reject_underflow_before_publication(self):
        path = self.root / "invalid.rows"
        for gradient, spacing in [(1e-200, 1e-200), (1e-200, 1e-110), (5e-324, 1)]:
            with (
                self.subTest(gradient=gradient, spacing=spacing),
                self.assertRaises(ValueError),
            ):
                sp.FieldProblem.from_observations(
                    [(gradient, 0, 0)] * 2,
                    [1, 1],
                    shape_zyx=(1, 1, 2),
                    spacing_xyz_um=(spacing, 1, 1),
                    anchors=[(0, 0)],
                ).write(path)
            self.assertFalse(path.exists())

    def test_preserve_cancellation_boundary(self):
        x = sys.float_info.min

        def edge(y):
            return sp.FieldProblem.from_observations(
                [(x, 0, 0), (y, 0, 0)],
                [1, 1],
                shape_zyx=(1, 1, 2),
                spacing_xyz_um=(2**54, 1, 1),
                anchors=[(0, 0)],
            ).prepared()

        with self.assertRaises(ValueError):
            edge(-math.nextafter(x, math.inf))
        self.assertIn(b"1 0 2 0 -1 1 1", edge(-x))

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
