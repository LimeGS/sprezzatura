"""CPU-only regression tests for the direct cuDSS comparison and its oracle."""

import ctypes as ct
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ci import bench_slim_direct as bench
from tools.ci import check_cudss_direct as probe
from tools.ci import direct_slim as native


class TimingBounds(unittest.TestCase):
    def test_disjoint_times(self):
        row = dict.fromkeys(native.TIMINGS, 0.0)
        row.update(seconds=10, setup_s=3, iteration_s=6, factor_s=5, compile_s=1)
        stats = bench.bounds([row])
        bounds = stats["ceiling_if_only_this_phase_changes"]
        self.assertEqual(stats["target_s"], 1)
        self.assertEqual(bounds["factor_s"], 2)
        self.assertEqual(bounds["iteration_s"], 2.5)
        self.assertEqual(bounds["setup_s"], 10 / 7)
        for mutation in (
            {"iteration_s": 8},
            {"compile_s": 4},
            {"search_s": 2},
            {"host_setup_s": -1},
            {"seconds": float("nan")},
        ):
            with self.assertRaises(ValueError):
                bench.bounds([row | mutation])
        with self.assertRaises(ValueError):
            bench.bounds([])

    def test_paired_residuals(self):
        rows = [
            dict.fromkeys(native.TIMINGS, 0.0)
            | {"seconds": total, "setup_s": setup, "iteration_s": 1}
            for total, setup in ((10, 9), (11, 1), (14, 6))
        ]
        bounds = bench.bounds(rows)["ceiling_if_only_this_phase_changes"]
        self.assertEqual(bounds["setup_s"], 11 / 8)


class ProbeCriteria(unittest.TestCase):
    def setUp(self):
        matrix, rhs = probe.dense()
        rows, cols = self.geometry[4:6]
        x = np.linalg.solve(matrix, rhs)
        uv = x.reshape(4, 2)
        energy = probe.baseline.mesh_energy(probe.XYZ, probe.FACES, uv)
        self.output = [
            matrix[rows, cols],
            rhs,
            x,
            x.copy(),
            np.array(
                [
                    probe.baseline.mesh_energy(probe.XYZ, [face], uv) * weight / 2
                    for face, weight in zip(probe.FACES, self.geometry[1], strict=True)
                ]
            ),
        ]
        self.reference = {
            "uv": uv - uv.min(axis=0),
            "nnz": 32,
            "iterations": 1,
            "backtracks": 0,
            "energies": [11.915153640744286, energy],
        }

    def test_asymmetric_chart(self):
        result = probe.validate(self.geometry, self.output, self.reference)
        self.assertAlmostEqual(result["initial_energy"], 11.915153640744286, places=10)
        self.assertAlmostEqual(result["final_energy"], 8.07089892927445, places=9)
        self.assertEqual(result["inverted"], 0)
        self.assertLess(result["backward_error"], 1e-12)

    def test_all_index_arrays_checked(self):
        for index in range(2, 9):
            changed = [arr.copy() for arr in self.geometry]
            changed[index][0] += 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                probe.check_geometry(changed)

    def test_all_numerical_outputs_checked(self):
        for index, expected in enumerate(
            ("assembly", "assembly", "backward error", "clipped step", "objective")
        ):
            changed = [arr.copy() for arr in self.output]
            changed[index][0] += 0.1
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, expected),
            ):
                probe.validate(self.geometry, changed, self.reference)

    def test_reference_quality_checked(self):
        for change in (
            {"uv": self.reference["uv"] + 1e-5},
            {"iterations": 2},
            {"backtracks": 1},
            {"energies": [0.0, 8.0]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.validate(self.geometry, self.output, self.reference | change)


_INT = ct.POINTER(ct.c_int32)
_DOUBLE = ct.POINTER(ct.c_double)


@ct.CFUNCTYPE(None, ct.c_int, ct.c_int, _INT, _INT, _DOUBLE, _DOUBLE, _DOUBLE, _INT)
def solve_sparse(n, nnz, ptr, cols, values, rhs, solution, completed):
    """The CPU tests link this independent sparse solver in place of cuDSS."""

    def view(pointer, size):
        return np.ctypeslib.as_array(pointer, shape=(size,))

    upper = sp.csr_matrix(
        (view(values, nnz), view(cols, nnz), view(ptr, n + 1)), shape=(n, n)
    )
    matrix = upper + sp.triu(upper, 1).T
    answer = spsolve(matrix, view(rhs, n), use_umfpack=False)
    if np.isfinite(answer).all():
        view(solution, n)[:] = answer
        completed[0] = 1


def setUpModule():
    """Observe C++ geometry before the CPU oracle solves its first system."""
    tmp = tempfile.TemporaryDirectory(prefix="slim-host-")
    unittest.addModuleCleanup(tmp.cleanup)
    binary = Path(tmp.name) / "host.so"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            *native.FLAGS,
            f"-I{native.SOURCE}",
            str(native.SOURCE / "solver.cpp"),
            str(native.ROOT / "tests/integration/cudss_host.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    solve = native.bind(binary)
    lib = ct.CDLL(str(binary))
    hook = lib.wf_slim_set_test_solver
    hook.argtypes = [type(solve_sparse)]
    hook.restype = None
    hook(solve_sparse)
    buffers = []

    @ct.CFUNCTYPE(None, ct.c_void_p, ct.c_size_t)
    def observe(data, count):
        pointer = ct.cast(data, _DOUBLE if len(buffers) < 2 else _INT)
        buffers.append(np.ctypeslib.as_array(pointer, shape=(count,)).copy())

    inspect = lib.wf_slim_set_test_inspector
    inspect.argtypes = [type(observe)]
    inspect.restype = None
    inspect(observe)
    try:
        native.direct(
            solve, probe.XYZ, probe.FACES, probe.SEED, iterations=1, tolerance=0
        )
    finally:
        inspect(type(observe)())
    buffers[0] = buffers[0].reshape(-1, 6)
    probe.check_geometry(buffers)
    ProbeCriteria.geometry = HostComparison.geometry = tuple(buffers)
    HostComparison.solve = solve


class HostComparison(unittest.TestCase):
    def run_host(self, mesh, steps=200, tol=1e-6, **kwargs):
        return native.direct(
            self.solve, *mesh, iterations=steps, tolerance=tol, **kwargs
        )

    def test_first_step_and_iterative_dense_oracle(self):
        mesh = (probe.XYZ, probe.FACES, probe.SEED)
        first = self.run_host(mesh, steps=1, tol=0, trace_nnz=32)
        test = probe.validate(self.geometry, first["trace"], first)
        self.assertLess(test["backward_error"], 1e-12)
        self.assertAlmostEqual(test["final_energy"], 8.07089892927445, places=10)
        result = self.run_host(mesh)
        probe.same_result(result, self.run_host(mesh))
        self.assertEqual(result["iterations"], 9)
        self.assertEqual(result["accepted"], 9)
        # This case takes full, unclipped steps. Rebuild every normal equation
        # via the independent local SVD and solve with NumPy's dense LAPACK path.
        uv = probe.SEED
        history = [probe.baseline.mesh_energy(*mesh)]
        for _ in range(9):
            matrix, rhs = probe.dense(uv)
            uv = np.linalg.solve(matrix, rhs).reshape(4, 2)
            history.append(probe.baseline.mesh_energy(*mesh[:2], uv))
        reference = {
            "uv": uv - uv.min(axis=0),
            "energies": np.array(history),
            "iterations": 9,
            "converged": True,
            "backtracks": 0,
            "nnz": 32,
        }
        report = probe.compare(
            "two-triangles-converged", mesh, result, reference, 200, 1e-6
        )
        self.assertLess(report["max_uv_difference"], 1e-9)
        self.assertLess(report["max_relative_energy_difference"], 1e-10)

    def test_grids_and_line_search(self):
        for name, mesh, steps, tolerance in probe.fixtures():
            xyz, faces, seed = mesh
            with self.subTest(case=name):
                self.assertEqual(len(np.unique(faces)), len(xyz))
                self.assertGreater(probe.baseline.mesh_energy(xyz, faces, seed), 8)
                if name == "rolled-sheet":
                    self.assertEqual((len(xyz), len(faces)), (9409, 18432))
                result = self.run_host(mesh, steps, tolerance)
                metrics = probe.quality(mesh, result, steps, tolerance)
                # Each incident vertex contributes three upper-diagonal entries
                # and each distinct undirected edge contributes one 2x2 block.
                edges = {
                    tuple(sorted((i, j)))
                    for f in faces
                    for i, j in zip(f, f[[1, 2, 0]], strict=True)
                }
                incident = len(np.unique(faces))
                expected = 2 * len(xyz) + incident + 4 * len(edges)
                self.assertEqual(result["nnz"], expected)
                self.assertEqual(result["analyses"], 1)
                self.assertEqual(result["factorizations"], result["iterations"])
                self.assertEqual(result["converged"], bool(tolerance))
                self.assertEqual(result["clipped"], int(name == "flip-bound"))
                self.assertEqual(result["backtracks"], int(name == "backtrack"))
                self.assertGreater(metrics["min_signed_area"], 0)
                if name == "cylinder":
                    self.assertAlmostEqual(metrics["final_energy"], 8.0, places=4)
                if name == "rolled-sheet":
                    self.assertAlmostEqual(
                        metrics["final_energy"], 8.00051277984696, places=8
                    )

    def test_permuted_vertex_and_face_order(self):
        rng = np.random.default_rng(421)
        xyz, faces, seed = probe.sheet(19, 23, warped=True, perforated=True)
        order = rng.permutation(len(xyz))
        mapped = np.argsort(order)[faces[rng.permutation(len(faces))]]
        for k in range(3):
            mapped[k::3] = np.roll(mapped[k::3], k, axis=1)
        mesh = (xyz[order], mapped.astype(np.int32), seed[order])
        result = self.run_host(mesh, 2, 0)
        self.assertGreater(probe.quality(mesh, result, 2, 0)["min_signed_area"], 0)

    def test_rejected_trials_keep_last_accepted_chart(self):
        mesh = (probe.XYZ, probe.FACES, probe.SEED)
        result = self.run_host(mesh, steps=80, tol=0)
        probe.quality(mesh, result, 80, 0)
        self.assertGreaterEqual(result["backtracks"], 12)
        self.assertLess(result["accepted"], 80)
        self.assertEqual(result["iterations"], 80)
        self.assertFalse(result["converged"])
        self.assertEqual(result["energies"][-1], result["energies"][-2])

    def test_abi_and_bounds(self):
        xyz, faces, seed = probe.XYZ, probe.FACES, probe.SEED
        uv, history = np.zeros_like(seed), np.zeros(3)
        query = native.Chart(
            ct.sizeof(native.Chart),
            2,
            1e-6,
            1.0,
            xyz.ctypes.data,
            faces.ctypes.data,
            seed.ctypes.data,
            xyz.size,
            faces.size,
            seed.size,
        )
        out = native.Output(
            struct_size=ct.sizeof(native.Output),
            uv=uv.ctypes.data,
            history=history.ctypes.data,
            uv_capacity=uv.size,
            history_capacity=3,
        )
        error = ct.create_string_buffer(32)
        for obj, attr, value in (
            (query, "struct_size", 0),
            (out, "struct_size", 0),
            (query, "xyz_count", 0),
            (query, "face_index_count", 3 * (2**31 - 1)),
            (query, "seed_count", 7),
            (query, "faces", None),
            (query, "tolerance", float("nan")),
            (query, "max_iterations", 0),
            (out, "history_capacity", 2),
            (out, "uv_capacity", 7),
            (out, "trace_capacity", 1),
            (out, "uv", None),
            (out, "uv", xyz.ctypes.data),
            (out, "uv", uv.ctypes.data + 1),
            (out, "history", uv.ctypes.data),
        ):
            old = getattr(obj, attr)
            with self.subTest(field=attr):
                setattr(obj, attr, value)
                self.assertNotEqual(
                    self.solve(ct.byref(query), ct.byref(out), error, len(error)), 0
                )
                self.assertTrue(error.value)
                np.testing.assert_array_equal(uv, 0)
                setattr(obj, attr, old)
        with self.assertRaisesRegex(RuntimeError, "short diagnostic"):
            self.run_host((xyz, faces, seed), 1, trace_nnz=31)
        with self.assertRaisesRegex(RuntimeError, "time limit"):
            self.run_host((xyz, faces, seed), timeout_s=1e-30)

    def test_mesh_rejection(self):
        xyz, faces, seed = probe.XYZ, probe.FACES, probe.SEED
        for mesh in (
            (xyz, faces + 1, seed),
            (xyz, faces - 1, seed),
            (xyz, faces, seed[:, ::-1].copy()),
            (xyz, faces, np.zeros_like(seed)),
            (xyz, faces, np.full_like(seed, np.nan)),
            (np.zeros_like(xyz), faces, seed),
            (np.full_like(xyz, np.inf), faces, seed),
        ):
            with self.subTest(mesh=mesh), self.assertRaises(RuntimeError):
                self.run_host(mesh)
        for bad in (faces.astype(np.int64), faces[:, ::-1], faces.ravel()):
            with self.assertRaises(ValueError):
                self.run_host((xyz, bad, seed))

    def test_telemetry_and_quality_mutations(self):
        mesh = (probe.XYZ, probe.FACES, probe.SEED)
        result = self.run_host(mesh)
        wrong = result["energies"].copy()
        wrong[1] += 1e-4
        for mutation in (
            {"analyses": 2},
            {"factorizations": 1},
            {"accepted": 3},
            {"iterations": 10},
            {"energies": wrong},
            {"converged": False},
            {"uv": probe.SEED},
            {"nnz": 31},
            {"backtracks": 2},
        ):
            changed = result | mutation
            with self.subTest(fields=mutation.keys()), self.assertRaises(ValueError):
                probe.compare(
                    "two-triangles-converged", mesh, changed, result, 200, 1e-6
                )
            with self.assertRaises(ValueError):
                probe.same_result(result, changed)
        # Hand-counted 4-vertex probe buffers and its diagnostic readback.
        recorded = self.run_host(mesh, 1, 0, trace_nnz=32)
        recorded.update(
            upload_bytes=868, array_bytes=1476, download_bytes=552, compile_s=1e-12
        )
        probe.counters(4, 2, recorded)
        # A rejected first trial downloads one scalar plus eight coordinates
        # and two face energies before the successful second attempt.
        probe.counters(4, 2, recorded | {"backtracks": 1, "download_bytes": 640})
        for key in (
            "upload_bytes",
            "array_bytes",
            "download_bytes",
            "iteration_s",
            "compile_s",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.counters(4, 2, recorded | {key: 0})

    def test_hash_locked_obj_seed(self):
        raw = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 3 4\nvt 5 4\nvt 3 5\nf 1/1 2/2 3/3\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.obj"
            path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            mesh = probe.frozen(path, digest)
            result = self.run_host(mesh)
            self.assertAlmostEqual(
                probe.quality(mesh, result, 200, 1e-6)["final_energy"], 8, places=6
            )
            path.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                probe.frozen(path, digest)


if __name__ == "__main__":
    unittest.main()
