"""Exercise the installed ctypes binding against the persistent CLI."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sprezzatura import EngineError, FieldProblem, Session
from sprezzatura.solver import solve_rows

LIBRARY = Path(os.environ["WF_SOLVER_LIBRARY"]).resolve(strict=True)
ROOT = Path(__file__).resolve().parents[2]


class Binding(unittest.TestCase):
    def test_installed_diagnostic(self):
        check = subprocess.check_output(["sprezzatura", "doctor", "--library", LIBRARY])
        self.assertEqual(json.loads(check)["shared_solver"], "PASS")

    def test_matches_persistent_solver(self):
        for options in [
            {},
            {"amg": True},
            {"block_size": 5, "workers": 2},
            {"block_size": 4, "coarse_factor": 2},
        ]:
            for steps in [0, 3, 100]:
                with (
                    self.subTest(steps=steps, options=options),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    source = ROOT / "tests/fixtures/oracle/ramp.rows"
                    session = Session(
                        source, Path(tmp) / "run", backend="cpu", **options
                    )
                    expected = session.solve(steps)
                    actual = solve_rows(
                        source.read_bytes(), steps, library=LIBRARY, **options
                    )
                    self.assertEqual(expected, actual)

    def test_concurrent_calls(self):
        def run(anchor):
            problem = FieldProblem(
                (1, 1, 2), (1, 1, 1), ((2, 0, 0),) * 2, (1, 1), ((0, anchor),)
            )
            result = solve_rows(problem, 4, library=LIBRARY)
            self.assertTrue(result.converged)
            self.assertEqual(result.field, (anchor, anchor + 2))

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, range(32)))

    def test_errors(self):
        data = b"WFROWS1 1 1 1 1 0\n0 1\n"
        for invalid in [
            b"",
            data + b"\x00extra",
            b"WFROWS1 1 1 9999999 0 0",
            b"truncated",
        ]:
            with self.assertRaises(EngineError):
                solve_rows(invalid, 0, library=LIBRARY)
        for options in [
            {"block_size": True},
            {"workers": 2},
            {"coarse_factor": 2},
            {"amg": True, "block_size": 1},
            {"workers": 2**64},
        ]:
            with self.assertRaises(ValueError):
                solve_rows(data, 1, library=LIBRARY, **options)
        for value in (-1, True, 2**64):
            with self.assertRaises(ValueError):
                solve_rows(data, value, library=LIBRARY)
        with self.assertRaises(EngineError):
            solve_rows(data, 1, library=LIBRARY.parent / "missing")

    def test_notebook(self):
        notebook = json.loads((ROOT / "notebooks/prepared_cpu.ipynb").read_bytes())
        code = "\n".join(
            "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
        )
        code += """
import sys
assert result.field == (1.0, 1.5, 2.0)
assert not {"numpy", "torch"}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, "-I", "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
