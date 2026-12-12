"""Installed SDK integration. Run in an isolated venv with native and SDK scripts on PATH."""

import hashlib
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

    def test_amg_plan_and_resume(self):
        chain = self.root / "chain.rows"
        n = 128
        chain.write_text(
            f"WFROWS1 1 1 {n} 1 {n - 1}\n0 1\n"
            + "".join(f"{1 + i % 3} 0.25 2 {i} -1 {i + 1} 1\n" for i in range(n - 1))
        )
        run = sp.Session(chain, self.workspace, backend="cpu", amg=True)
        self.assertIsInstance(run.plan, sp.AMGPlan)
        self.assertGreater(run.plan.amg_levels, 1)
        paused = run.solve(0)
        self.assertFalse(paused.converged)
        self.assertEqual(run.verify(), paused)
        with self.assertRaises(sp.EngineError):
            sp.Session(chain, self.workspace, backend="cpu").resume(1)
        result = json.loads(
            subprocess.check_output(
                ["sprezzatura", "--amg", "resume-to", chain, self.workspace, "150"]
            )
        )
        self.assertEqual(result["method"], "amg-pcg")
        self.assertEqual(result["amg_levels"], run.plan.amg_levels)
        self.assertTrue(result["converged"])
        snap = run.snapshot()
        self.assertIsInstance(snap, sp.AMGSnapshot)
        self.assertEqual(list(snap.field), result["field"])
        self.assertLess(
            max(abs(x - (1 + i / 4)) for i, x in enumerate(snap.field)), 1e-8
        )

    def test_unsupported_amg_never_falls_back(self):
        for flags in (["--amg", "--amg"], ["--amg", "--workers", "1"]):
            proc = subprocess.run(
                ["sprezzatura", *flags, "plan", self.problem],
                check=False,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 2)
        with self.assertRaisesRegex(ValueError, "hierarchy depth"):
            sp.AMGPlan(
                **(
                    asdict(self.session.plan)
                    | {"method": "amg-pcg", "nodes": 1, "rows": 1, "amg_levels": 12}
                )
            )
        for kw in ({"spill_rows": True}, {"block_size": 4}):
            with self.assertRaises(sp.EngineError):
                sp.inspect(self.problem, backend="cpu", amg=True, **kw)
        with (
            patch("sprezzatura._call", return_value=asdict(self.session.plan)),
            self.assertRaises(sp.EngineError),
        ):
            sp.inspect(self.problem, backend="cpu", amg=True)
        for level in [None, 0, True, 13]:
            with self.assertRaises(ValueError):
                sp.AMGPlan(
                    **(
                        asdict(self.session.plan)
                        | {"method": "amg-pcg", "amg_levels": level}
                    )
                )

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
                    "--workers",
                    "3",
                    "--spill-rows",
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

    def test_oversized_sparse_row_and_hash_boundary(self):
        n = 1100
        path = self.root / "wide.rows"
        row = "1 1 1100 " + " ".join(f"{i} 1" for i in range(n))
        path.write_text(f"WFROWS1 1 1 {n} 0 2\n{row}\n{row}\n")
        spilled = sp.Session(path, self.workspace, backend="cpu", spill_rows=True)
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(spilled.plan.problem_sha256, expected)
        self.assertEqual(spilled.plan, sp.inspect(path, backend="cpu"))
        self.assertEqual(
            spilled.solve(1).field,
            sp.Session(path, self.root / "resident", backend="cpu").solve(1).field,
        )

    def test_snapshot_and_absolute_budget(self):
        for width in (None, 4):
            run = self.root / f"locked-{width}"
            session = sp.Session(self.problem, run, backend="cpu", block_size=width)
            session.solve(1)
            snap = session.snapshot()
            self.assertEqual(snap.iterations, 1)
            self.assertEqual(snap.generation_sha256, (run / "CURRENT").read_text())
            self.assertEqual(snap.field, session.verify().field)
            with self.assertRaises(sp.EngineError):
                session.extend_budget(0)
            self.assertEqual(session.snapshot(), snap)
            advanced = session.extend_budget(2)
            self.assertEqual(advanced.iterations, 2)
            self.assertEqual(session.extend_budget(2), advanced)

    def test_coarse_cli(self):
        prefix = ["sprezzatura", "--block-size", "4"]
        command = ["inspect", self.problem]
        factor = ["--coarse-factor", "2"]
        legacy = json.loads(subprocess.check_output(prefix + command))
        self.assertNotIn("coarse_factor", legacy)
        current = json.loads(subprocess.check_output(prefix + factor + command))
        self.assertEqual(current, legacy | {"coarse_factor": 2})
        repeated = subprocess.run(
            prefix + factor + factor + command, check=False, capture_output=True
        )
        self.assertEqual(repeated.returncode, 2)
        self.assertIn(b"duplicate --coarse-factor", repeated.stderr)

    def test_coarse_resume(self):
        def session(factor, **kwargs):
            return sp.Session(
                self.problem,
                self.workspace,
                backend="cpu",
                block_size=4,
                coarse_factor=factor,
                **kwargs,
            )

        first = session(2).solve(1)
        self.assertEqual(first.coarse_factor, 2)
        self.assertLess(first.energy, self.session_energy())
        pointer = (self.workspace / "CURRENT").read_text()
        self.assertTrue(
            (self.workspace / pointer).read_bytes().startswith(b"WFSCHWARZ2 4 2 ")
        )
        for factor in (None, 3):
            with self.assertRaises(sp.EngineError):
                session(factor).resume(1)
            self.assertEqual((self.workspace / "CURRENT").read_text(), pointer)
        resumed = session(2, workers=3, spill_rows=True).extend_budget(100)
        self.assertTrue(resumed.converged)
        self.assertEqual(session(2).snapshot().coarse_factor, 2)
        other = sp.Session(
            self.problem,
            self.root / "whole",
            backend="cpu",
            block_size=4,
            coarse_factor=2,
        )
        self.assertEqual(resumed, other.solve(100))
        with self.assertRaises(sp.EngineError):
            sp.inspect(self.problem, backend="cpu", coarse_factor=2)
        for factor in (True, 1, 0, 65537, 2.0):
            with self.assertRaises(sp.EngineError):
                session(factor)

    def session_energy(self):
        return (
            sp.Session(self.problem, self.root / "zero", backend="cpu", block_size=4)
            .solve(0)
            .energy
        )

    def test_reject_inconsistent_schwarz_vectors(self):
        session = sp.Session(self.problem, self.workspace, backend="cpu", block_size=4)
        session.solve(1)
        pointer = self.workspace / "CURRENT"
        original = (self.workspace / pointer.read_text()).read_bytes()
        for index in (2, 3):
            lines = original.splitlines(keepends=True)
            lines[index] = b"0 " * 12 + b"\n"
            modified = b"".join(lines)
            digest = hashlib.sha256(modified).hexdigest()
            (self.workspace / digest).write_bytes(modified)
            pointer.write_text(digest)
            with self.assertRaisesRegex(sp.EngineError, "mismatch"):
                session.snapshot()
            with self.assertRaisesRegex(sp.EngineError, "mismatch"):
                session.resume(1)
            self.assertEqual(pointer.read_text(), digest)

    def test_stop_at_committed_sweep(self):
        n = 2048
        source = self.root / "chain.rows"
        source.write_text(
            f"WFROWS1 1 1 {n} 1 {n - 1}\n0 0\n"
            + "".join(f"1 1 2 {i} -1 {i + 1} 1\n" for i in range(n - 1))
        )
        with subprocess.Popen(
            [
                "sprezzatura-native",
                "--block-size",
                "1",
                "--events",
                "solve",
                source,
                self.workspace,
                "256",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        ) as child:
            first = child.stderr.readline()
            child.terminate()
            output, tail = child.communicate()
            events = [json.loads(line) for line in (first + tail).splitlines()]
            report = json.loads(output)
            self.assertEqual(child.returncode, 143)
        session = sp.Session(source, self.workspace, backend="cpu", block_size=1)
        snap = session.snapshot()
        self.assertFalse(snap.converged)
        self.assertEqual(snap.iterations, len(events))
        self.assertEqual(list(snap.field), report["field"])
        for k, event in enumerate(events, 1):
            self.assertEqual(event["event"], "SweepCommitted")
            self.assertEqual(event["iterations"], k)
            self.assertEqual(event["problem_sha256"], snap.problem_sha256)
            path = self.workspace / event["generation_sha256"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
        self.assertEqual(events[-1]["generation_sha256"], snap.generation_sha256)
        resumed = session.extend_budget(snap.iterations + 1)
        whole = sp.Session(source, self.root / "whole", backend="cpu", block_size=1)
        self.assertEqual(resumed, whole.solve(snap.iterations + 1))

    def test_execution_options(self):
        for kwargs in (
            {"workers": True},
            {"workers": 0},
            {"workers": 33},
            {"workers": 2},
            {"spill_rows": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(sp.EngineError):
                sp.inspect(self.problem, backend="cpu", **kwargs)
        spilled = sp.Session(
            self.problem, self.workspace, backend="cpu", spill_rows=True
        )
        self.assertEqual(spilled.plan, self.session.plan)
        self.assertEqual(spilled.solve(1), self.session.verify())
        self.assertEqual(self.session.resume(99), spilled.verify())

    def test_guarded_sweeps(self):
        # The first three blocks share fixed node 0 only. The last row
        # connects blocks 1, 3 and 4. Node 2 has an independent constraint.
        rows = self.root / "remote.rows"
        rows.write_text(
            "WFROWS1 1 1 5 1 5\n0 2\n"
            "1 1 2 0 -1 1 1\n1 2 2 0 -1 2 1\n"
            "1 3 2 0 -1 3 1\n1 4 2 0 -1 4 1\n"
            "1 2 3 1 1 3 -2 4 1\n"
        )
        schedule = subprocess.check_output(
            [
                "sprezzatura-native",
                "--block-size",
                "1",
                "--workers",
                "4",
                "--spill-rows",
                "schedule",
                rows,
            ]
        )
        self.assertEqual(json.loads(schedule), {"blocks": 5, "batch_ends": [3, 4, 5]})
        seq = sp.Session(rows, self.root / "serial", backend="cpu", block_size=1)
        par = sp.Session(
            rows,
            self.workspace,
            backend="cpu",
            block_size=1,
            workers=4,
            spill_rows=True,
        )
        self.assertEqual(seq.solve(1), par.solve(1))
        for _ in range(4):
            self.assertEqual(seq.resume(1), par.resume(1))
            self.assertEqual(
                (self.root / "serial/CURRENT").read_bytes(),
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
