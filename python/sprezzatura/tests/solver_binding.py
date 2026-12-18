"""Exercise the installed ctypes binding against the persistent CLI."""

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sprezzatura import EngineError, FieldProblem, Session
from sprezzatura.solver import solve_rows

LIBRARY = Path(os.environ["WF_SOLVER_LIBRARY"]).resolve(strict=True)
ROOT = Path(__file__).resolve().parents[3]


class Binding(unittest.TestCase):
    def test_coarse_without_scientific_packages(self):
        from sprezzatura.coarse import INDEX_CODE, CoarseSpace

        # The coarse matrix is [[4, -1], [-1, 3]]. Restore independent
        # storage, discard the original buffers and solve the same system.
        source = CoarseSpace((1, 1, 3), 2)
        offsets = array(INDEX_CODE, [0, 2, 4])
        columns = array(INDEX_CODE, [0, 1, 0, 1])
        values = array("d", [4, -1, -1, 3])
        source.import_csr(offsets, columns, values)
        saved = source.export_csr()
        self.assertEqual(tuple(saved), (offsets, columns, values))
        values[0] = 100
        self.assertEqual(source.export_csr(), saved)
        del source
        restored = CoarseSpace((1, 1, 3), 2)
        restored.import_csr(*(memoryview(x).toreadonly() for x in saved))
        saved.data[0] = 100
        restored.setup(10, 0.0)
        solution, step = restored.solve_buffer(array("d", [2, 5]), False)
        self.assertEqual(step, 1)
        self.assertAlmostEqual(solution[0], 1)
        self.assertAlmostEqual(solution[1], 2)
        self.assertEqual(
            restored.solve_buffer((ctypes.c_double * 2)(2, 5), False), (solution, step)
        )
        empty = CoarseSpace((1, 1, 3), 2)
        blank = array(INDEX_CODE, [0, 0, 0]), array(INDEX_CODE), array("d")
        empty.import_csr(*blank)
        self.assertEqual(empty.export_csr(), blank)
        self.assertFalse({"numpy", "scipy", "torch"}.intersection(sys.modules))

    def test_coarse_buffer_rejections(self):
        from sprezzatura.coarse import INDEX_CODE, CoarseSpace

        offsets = array(INDEX_CODE, [0, 1, 2])
        indices = array(INDEX_CODE, [0, 1])
        data = array("d", [1, 1])
        for invalid in (
            (offsets[:-1], indices, data),
            (offsets, indices, data[:-1]),
            (offsets, indices, array("f", [1, 1])),
            (offsets, indices, memoryview(array("d", range(4)))[::2]),
            (offsets, indices, memoryview(bytearray(17))[1:].cast("d")),
            (offsets, array(INDEX_CODE, [1, 2]), data),
            (offsets, indices, array("d", [float("nan"), 1])),
            (array(INDEX_CODE, [0, 2, 2]), array(INDEX_CODE, [0, 0]), data),
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises((ValueError, EngineError)),
            ):
                CoarseSpace((1, 1, 3), 2).import_csr(*invalid)
        space = CoarseSpace((1, 1, 3), 2)
        space.import_csr(offsets, indices, data)
        space.setup(10, 0.0)
        for rhs in (data[:-1], array("f", [1, 1]), array("d", [1, float("inf")])):
            with self.assertRaises((ValueError, EngineError)):
                space.solve_buffer(rhs, False)
        with self.assertRaises(ValueError):
            CoarseSpace((1, 1, 3), True)
        for flag in (0.8, 2**32, -1):
            with self.assertRaises((ValueError, TypeError)):
                space.solve_buffer(data, flag)

    def test_installed_diagnostic(self):
        check = subprocess.check_output(
            ["sprezzatura-sdk", "doctor", "--library", LIBRARY]
        )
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
        path = ROOT / "python/sprezzatura/examples/prepared_cpu.ipynb"
        notebook = json.loads(path.read_bytes())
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
