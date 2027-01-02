"""Comprehensive coverage for sprezzatura numerical, grid, volume, sampling & field modules.

Runs deterministically under stdlib + numpy + built native libs (no scipy or torch).
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

try:
    import numpy as np
except ImportError as _exc:
    raise unittest.SkipTest("numpy is not installed") from _exc

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python/sprezzatura/src"))

from sprezzatura import (
    AMGReport,
    EngineError,
    FieldProblem,
    SchwarzReport,
    VerificationReport,
    _engine,
    _native,
    blocks,
    checkpoint,
    consensus,
    diagnostics,
    field,
    global_residual,
    grid,
    plan,
    problem,
    sampling,
    solver,
    workflow,
)
from sprezzatura._volume import Volume
from sprezzatura.restrict import StencilConstraints


def _find_artifact(env_name: str, filename: str) -> Path:
    configured = os.environ.get(env_name)
    if configured:
        return Path(configured)
    for rel in ("build/live_curl", "build/release", "build/cpp", "build/pilot"):
        cand = ROOT / rel / filename
        if cand.is_file():
            return cand
    return ROOT / "build/live_curl" / filename


SOLVER_LIB = _find_artifact("WF_SOLVER_LIBRARY", "libwf_solver.so")
SPREZZ_LIB = _find_artifact("SPREZZATURA_LIBRARY", "libsprezzatura.so")


class _SimpleCSR:
    """Minimal CSR matrix compatible with ConsensusOperator and field._bind_rows (no scipy)."""

    format = "csr"

    def __init__(self, shape, indptr, indices, data):
        self.shape = tuple(shape)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.data = np.asarray(data, dtype=np.float64)


class _SimpleConstraints:
    def __init__(
        self, shape, indptr, indices, data, weights, targets, groups, *, gauge=False
    ):
        self.matrix = _SimpleCSR(shape, indptr, indices, data)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.targets = np.asarray(targets, dtype=np.float64)
        self.groups = np.asarray(groups, dtype=np.int64)
        self._gauge = gauge

    def constant_gauge(self, _dtype=None):
        return self._gauge


def _make_small_problem() -> FieldProblem:
    shape = (2, 2, 2)
    n = math.prod(shape)
    grads = tuple((1.0, 0.0, 0.0) for _ in range(n))
    weights = tuple(1.0 for _ in range(n))
    return FieldProblem.from_observations(
        grads,
        weights,
        shape_zyx=shape,
        spacing_xyz_um=(1.0, 1.0, 1.0),
        anchors=[(0, 0.0)],
        pairs=[(0, 7, 0.25)],
    )


def _write_local_zarr(
    root: Path,
    arr: np.ndarray,
    *,
    chunks: tuple[int, int, int] = (4, 4, 4),
    scale: list[float] | None = None,
    translation: list[float] | None = None,
    separator: str = ".",
) -> Path:
    level_dir = root / "0"
    level_dir.mkdir(parents=True, exist_ok=True)
    transforms = [{"type": "scale", "scale": scale or [2.0, 2.0, 2.0]}]
    if translation is not None:
        transforms.append({"type": "translation", "translation": translation})
    (root / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "axes": [
                            {"name": "z", "unit": "micrometer"},
                            {"name": "y", "unit": "micrometer"},
                            {"name": "x", "unit": "micrometer"},
                        ],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": transforms}
                        ],
                    }
                ]
            }
        )
    )
    (level_dir / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": list(arr.shape),
                "chunks": list(chunks),
                "dtype": arr.dtype.str,
                "dimension_separator": separator,
                "compressor": None,
                "fill_value": 0.0,
                "order": "C",
                "filters": None,
            }
        )
    )
    nz, ny, nx = arr.shape
    cz, cy, cx = chunks
    for iz in range((nz + cz - 1) // cz):
        for iy in range((ny + cy - 1) // cy):
            for ix in range((nx + cx - 1) // cx):
                chunk = np.zeros(chunks, dtype=arr.dtype)
                sub = arr[
                    iz * cz : min((iz + 1) * cz, nz),
                    iy * cy : min((iy + 1) * cy, ny),
                    ix * cx : min((ix + 1) * cx, nx),
                ]
                chunk[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                chunk_path = level_dir / separator.join(map(str, (iz, iy, ix)))
                chunk_path.parent.mkdir(parents=True, exist_ok=True)
                chunk_path.write_bytes(chunk.tobytes())
    return root


class NativeAndDiagnosticsTests(unittest.TestCase):
    def test_native_number_conversions_and_errors(self) -> None:
        self.assertEqual(_native.number(5), 5.0)
        self.assertEqual(_native.number(np.int32(7)), 7.0)
        self.assertEqual(_native.number(np.float32(1.5)), 1.5)
        for bad in (True, "1.0", b"1", np.bool_(True), np.complex128(1 + 2j)):
            with self.assertRaises(TypeError):
                _native.number(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            _native.number((1 << 60) + 1)
        if np.dtype(np.longdouble).itemsize > 8:
            ld = np.longdouble(1.0) + np.longdouble(1e-18)
            if ld != float(ld):
                with self.assertRaises(ValueError):
                    _native.number(ld)

    def test_diagnostics_inventory_all_branches(self) -> None:
        if SPREZZ_LIB.is_file():
            with patch.dict(os.environ, {"SPREZZATURA_LIBRARY": str(SPREZZ_LIB)}):
                inv = diagnostics.inventory(["all"])
            self.assertIn("prepared", inv)
            self.assertIn("native_library", inv["prepared"])
            self.assertEqual(inv["prepared"]["status"], "DETECTED")
            self.assertNotIn("solver", inv)

        inv_skip = diagnostics.inventory(["solver", "studio", "cuda", "ct"])
        self.assertNotIn("solver", inv_skip)
        self.assertIn("studio", inv_skip)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPREZZATURA_LIBRARY", None)
            inv_missing = diagnostics.inventory(["prepared"])
        self.assertEqual(inv_missing["prepared"]["status"], "MISSING")
        self.assertIn("SPREZZATURA_LIBRARY", inv_missing["prepared"]["install"])

        with (
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
        ):
            inv_mac = diagnostics.inventory(["cuda"])
        self.assertEqual(inv_mac["cuda"]["status"], "UNSUPPORTED")

        from importlib import metadata as imp_meta

        with patch.object(imp_meta, "version", return_value="1.0.0"):
            inv_ok = diagnostics.inventory(["studio", "cuda", "ct"])
        self.assertEqual(inv_ok["studio"]["status"], "DETECTED")
        self.assertEqual(inv_ok["ct"]["status"], "DETECTED")

        with patch.object(
            imp_meta, "version", side_effect=imp_meta.PackageNotFoundError("x")
        ):
            inv_none = diagnostics.inventory(["studio", "cuda", "ct"])
        self.assertIn("Studio", inv_none["studio"]["install"])
        self.assertIn("CUDA", inv_none["cuda"]["install"])
        self.assertIn("scientific", inv_none["ct"]["install"])


class ProblemAndSolverTests(unittest.TestCase):
    def test_problem_scalars_mean_budget_and_validation(self) -> None:
        with self.assertRaises(TypeError):
            problem._scalar(True)
        with self.assertRaises(ValueError):
            problem._scalar(10**400)
        with self.assertRaises(ValueError):
            problem._scalar(math.inf)
        with self.assertRaises(ValueError):
            problem._scalar(sys.float_info.min / 4.0)

        # Overflow-safe mean path: a + b overflows to inf
        big = sys.float_info.max * 0.75
        self.assertTrue(math.isfinite(problem._mean(big, big)))
        # Subnormal cancellation: a != -b but (a + b) * 0.5 == 0 or subnormal
        with self.assertRaises(ValueError):
            problem._mean(sys.float_info.min, -sys.float_info.min * 0.5)

        with self.assertRaises(ValueError):
            problem._index(-1, 4)
        with self.assertRaises(ValueError):
            problem._index(True, 4)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            problem._grid_budget((2, 2), False)
        with self.assertRaises(ValueError):
            problem._grid_budget((2, 2, 0), False)
        with self.assertRaises(ValueError):
            problem._grid_budget((64, 64, 64), False)
        # 64*32*32 = 65536 nodes <= 65536, edges = 3*65536 - 1024 - 2048 - 2048 > 131072
        with self.assertRaises(ValueError):
            problem._grid_budget((64, 32, 32), False)

        prob = _make_small_problem()
        raw = prob.prepared()
        self.assertTrue(raw.startswith(b"WFROWS1 2 2 2 1 "))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p.wfrows"
            prob.write(p)
            self.assertEqual(p.read_bytes(), raw)
            with self.assertRaises(FileExistsError):
                prob.write(p)

        # Validation error branches in FieldProblem
        g8 = tuple((0.0, 0.0, 0.0) for _ in range(8))
        w8 = tuple(1.0 for _ in range(8))
        with self.assertRaises(ValueError):
            FieldProblem((2, 2, 2), (1, 1, 1), g8[:7], w8, ((0, 0.0),))
        with self.assertRaises(ValueError):
            FieldProblem((2, 2, 2), (1, 0, 1), g8, w8, ((0, 0.0),))
        with self.assertRaises(ValueError):
            FieldProblem(
                (2, 2, 2),
                (1, 1, 1),
                tuple((0.0, 0.0) for _ in range(8)),
                w8,
                ((0, 0.0),),
            )  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FieldProblem((2, 2, 2), (1, 1, 1), g8, (0.0,) + w8[1:], ((0, 0.0),))
        with self.assertRaises(ValueError):
            FieldProblem((2, 2, 2), (1, 1, 1), g8, w8, ())
        with self.assertRaises(ValueError):
            FieldProblem((2, 2, 2), (1, 1, 1), g8, w8, ((0, 0.0), (0, 1.0)))
        with self.assertRaises(ValueError):
            FieldProblem(
                (2, 2, 2), (1, 1, 1), g8, w8, ((0, 0.0),), pairs=((0, 0, 1.0),)
            )
        with self.assertRaises(ValueError):
            FieldProblem(
                (2, 2, 2), (1, 1, 1), g8, w8, ((0, 0.0),), pairs=((0, 1, 0.0),)
            )

        # Exceed prepared row limit in both from_observations and __post_init__
        with (
            patch.object(problem, "_grid_budget", return_value=(12, 0)),
            self.assertRaises(ValueError),
        ):
            FieldProblem.from_observations(
                g8,
                w8,
                shape_zyx=(2, 2, 2),
                spacing_xyz_um=(1, 1, 1),
                anchors=[(0, 0.0)],
                pairs=[(0, 1, 1.0)],
            )
        with (
            patch.object(problem, "_grid_budget", return_value=(12, 0)),
            self.assertRaises(ValueError),
        ):
            FieldProblem(
                (2, 2, 2), (1, 1, 1), g8, w8, ((0, 0.0),), pairs=((0, 1, 1.0),)
            )

        # edge_rows unrepresentable target: mean != 0 and mean * spacing == 0
        with self.assertRaises(ValueError):
            list(
                problem.edge_rows(
                    (1, 1, 2),
                    ((sys.float_info.min, 0.0, 0.0), (sys.float_info.min, 0.0, 0.0)),
                    (1.0, 1.0),
                    (1e-20, 1.0, 1.0),
                )
            )

    def test_edge_rows_numpy_python_parity(self) -> None:
        shape = (3, 4, 5)
        n = math.prod(shape)
        big = sys.float_info.max * 0.75
        grads = tuple(
            (
                big if i in (0, 1) else (i % 7) * 0.125 - 0.375,
                -1.0
                if i == 2
                else (1.0 if i == 2 + shape[2] else ((i // 7) % 5) * 0.25),
                ((i // 35) % 3) * 0.5 - 0.25,
            )
            for i in range(n)
        )
        weights = tuple(
            big if i in (0, 1) else 1.0 + (i % 11) * 0.125 for i in range(n)
        )
        spacing = (1.0, 2.0, 2.5)
        prob = FieldProblem(
            shape_zyx=shape,
            spacing_xyz_um=spacing,
            gradients_xyz=grads,
            weights=weights,
            anchors=((0, 0.0), (n - 1, 3.25)),
            pairs=((0, n - 1, 0.5),),
        )

        # Full FieldProblem.prepared() byte-identical between NumPy and pure Python
        raw_np = prob.prepared()
        with patch.object(problem, "_numpy", return_value=None):
            raw_py = prob.prepared()
        self.assertEqual(raw_np, raw_py)

        # Full edge_rows() parity (tuples and NumPy arrays)
        lines_np = list(problem.edge_rows(shape, grads, weights, spacing))
        lines_arr = list(
            problem.edge_rows(
                shape,
                np.asarray(grads, dtype=np.float64),
                np.asarray(weights, dtype=np.float64),
                spacing,
            )
        )
        with patch.object(problem, "_numpy", return_value=None):
            lines_py = list(problem.edge_rows(shape, grads, weights, spacing))
        self.assertEqual(lines_np, lines_py)
        self.assertEqual(lines_arr, lines_py)

        # Partial halo crops: first > 0, count < len(gradients), storage_shape != shape
        g_grid = np.asarray(grads, dtype=np.float64).reshape(*shape, 3)
        w_grid = np.asarray(weights, dtype=np.float64).reshape(shape)
        # Interior z=1, y=0..2, x=0..5 -> first = 1*4*5 = 20, count = 1*2*5 = 10
        # Positive halo extends z to 3, y to 3, x to 5 -> storage_shape = (2, 3, 5)
        g_crop = g_grid[1:3, 0:3, 0:5].reshape(-1, 3)
        w_crop = w_grid[1:3, 0:3, 0:5].ravel()
        halo_kwargs = {
            "first": 20,
            "count": 10,
            "storage_shape": (2, 3, 5),
        }
        halo_np = list(problem.edge_rows(shape, g_crop, w_crop, spacing, **halo_kwargs))
        with patch.object(problem, "_numpy", return_value=None):
            halo_py = list(
                problem.edge_rows(shape, g_crop, w_crop, spacing, **halo_kwargs)
            )
        self.assertEqual(halo_np, halo_py)
        self.assertTrue(len(halo_np) > 0)

        # Empty count and 1x1x1 grid parity
        self.assertEqual(
            list(problem.edge_rows(shape, g_crop, w_crop, spacing, count=0)), []
        )
        self.assertEqual(
            list(problem.edge_rows((1, 1, 1), ((1.0, 2.0, 3.0),), (1.0,), spacing)), []
        )

        # Error parity: cancellation to zero, subnormal, non-finite, target underflow
        error_cases = [
            # Cancellation to zero (a != -b, (a + b) * 0.5 == 0)
            (
                (1, 1, 2),
                ((5e-324, 0.0, 0.0), (0.0, 0.0, 0.0)),
                (1.0, 1.0),
                (1.0, 1.0, 1.0),
                "unrepresentable observation mean",
            ),
            # Subnormal observation mean
            (
                (1, 1, 2),
                ((sys.float_info.min, 0.0, 0.0), (-sys.float_info.min * 0.5, 0.0, 0.0)),
                (1.0, 1.0),
                (1.0, 1.0, 1.0),
                "subnormal observation",
            ),
            # Subnormal target
            (
                (1, 1, 2),
                ((sys.float_info.min, 0.0, 0.0), (sys.float_info.min, 0.0, 0.0)),
                (1.0, 1.0),
                (0.5, 1.0, 1.0),
                "subnormal observation",
            ),
            # Target underflow to zero
            (
                (1, 1, 2),
                ((sys.float_info.min, 0.0, 0.0), (sys.float_info.min, 0.0, 0.0)),
                (1.0, 1.0),
                (1e-20, 1.0, 1.0),
                "unrepresentable observation",
            ),
            # Non-finite target overflow
            (
                (1, 1, 2),
                ((sys.float_info.max, 0.0, 0.0), (sys.float_info.max, 0.0, 0.0)),
                (1.0, 1.0),
                (2.0, 1.0, 1.0),
                "expected a finite scalar",
            ),
            # Non-finite NaN gradient
            (
                (1, 1, 2),
                ((math.nan, 0.0, 0.0), (1.0, 0.0, 0.0)),
                (1.0, 1.0),
                (1.0, 1.0, 1.0),
                "expected a finite scalar",
            ),
        ]
        for s_case, g_case, w_case, sp_case, pattern in error_cases:
            with self.assertRaisesRegex(ValueError, pattern):
                list(problem.edge_rows(s_case, g_case, w_case, sp_case))
            with (
                patch.object(problem, "_numpy", return_value=None),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                list(problem.edge_rows(s_case, g_case, w_case, sp_case))

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_solve_rows_all_methods_and_errors(self) -> None:
        prob = _make_small_problem()
        raw = prob.prepared()

        rep = solver.solve_rows(prob, 50, library=SOLVER_LIB)
        self.assertIsInstance(rep, VerificationReport)
        self.assertTrue(rep.converged)
        self.assertEqual(rep.method, "jacobi-pcg")

        rep0 = solver.solve_rows(raw, 0, library=SOLVER_LIB)
        self.assertFalse(rep0.converged)
        self.assertEqual(rep0.reason, "maxiter")

        srep = solver.solve_rows(
            prob, 50, library=SOLVER_LIB, block_size=4, workers=2, coarse_factor=2
        )
        self.assertIsInstance(srep, SchwarzReport)
        self.assertEqual(srep.block_size, 4)
        self.assertEqual(srep.coarse_factor, 2)

        arep = solver.solve_rows(prob, 50, library=SOLVER_LIB, amg=True)
        self.assertIsInstance(arep, AMGReport)
        self.assertEqual(arep.method, "amg-pcg")

        # Parameter validation errors
        with self.assertRaises(TypeError):
            solver.solve_rows("not-bytes", 10, library=SOLVER_LIB)  # type: ignore[arg-type]
        for kwargs in (
            {"iterations": -1},
            {"iterations": True},
            {"iterations": 10, "workers": 0},
            {"iterations": 10, "amg": 1},
            {"iterations": 10, "coarse_factor": 2},
            {"iterations": 10, "workers": 2},
            {"iterations": 10, "block_size": 4, "amg": True},
            {"iterations": 10, "block_size": 0},
            {"iterations": 10, "block_size": 4, "coarse_factor": 1},
        ):
            iters = kwargs.pop("iterations")
            with self.assertRaises(ValueError):
                solver.solve_rows(prob, iters, library=SOLVER_LIB, **kwargs)  # type: ignore[arg-type]

        with self.assertRaises(EngineError):
            solver.solve_rows(prob, 10, library=ROOT / "nonexistent.so")
        with self.assertRaises(EngineError):
            solver.solve_rows(b"BADHEADER\n", 10, library=SOLVER_LIB)

        # Incompatible native solver response
        def _bad_solve(_p, _n, _it, _bs, _w, _cf, _amg, _f, _flen, rep_p):
            rep_p._obj.nodes = 999999
            return 0

        fake_cdll = SimpleNamespace(wf_solve_rows_v1=_bad_solve)
        with (
            patch.object(ct, "CDLL", return_value=fake_cdll),
            self.assertRaisesRegex(EngineError, "incompatible native solver"),
        ):
            solver.solve_rows(raw, 10, library=SOLVER_LIB)


class GridAndConsensusTests(unittest.TestCase):
    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_grid_operator_and_physical_grid(self) -> None:
        shape = (2, 2, 3)
        n = math.prod(shape)
        weights = [1.0 + 0.1 * i for i in range(n)]
        op = grid.GridOperator(
            shape, weights, pairs=[(0, n - 1)], pair_weight=0.5, library=SOLVER_LIB
        )
        ew = op.edge_weights
        self.assertEqual(len(ew), op._edges)
        f = [float(i) for i in range(n)]
        grad = op.gradient(f)
        self.assertEqual(len(grad), op._edges)
        adj = op.adjoint(grad)
        self.assertEqual(len(adj), n)
        mv = op.matvec(f)
        self.assertEqual(len(mv), n)
        diag = op.diagonal()
        self.assertEqual(len(diag), n)
        rhs = op.rhs([(1.0, 0.0, 0.0)] * n, (1.0, 2.0, 3.0))
        self.assertEqual(len(rhs), n)

        # GridOperator validation errors
        with self.assertRaises(ValueError):
            grid.GridOperator((2, 2), [1.0] * 4, library=SOLVER_LIB)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            grid.GridOperator((1 << 30, 1 << 30, 1 << 30), [], library=SOLVER_LIB)
        with self.assertRaises(ValueError):
            grid.GridOperator(shape, weights, pairs=[(0, n)], library=SOLVER_LIB)
        with self.assertRaises(ValueError):
            op.gradient([1.0])
        with self.assertRaises(ValueError):
            op.rhs([(1.0, 0.0)] * n, (1.0, 1.0, 1.0))  # type: ignore[list-item]
        with self.assertRaises(EngineError):
            grid.GridOperator(shape, weights, library=ROOT / "missing_grid.so")

        # Mutating sequence length check in _buffer
        class _ShrinkingSeq:
            def __len__(self):
                return 2

            def __iter__(self):
                yield 1.0

        with self.assertRaises(ValueError):
            grid._buffer(_ShrinkingSeq(), 2)  # type: ignore[arg-type]

        # Native error path in _call
        with self.assertRaises(EngineError):
            grid.GridOperator(shape, [-1.0] * n, library=SOLVER_LIB)

        # PhysicalGrid with and without support
        support = [True] * n
        support[0] = False
        pg = grid.PhysicalGrid(
            shape, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), library=SOLVER_LIB
        )
        st = pg.point_stencil((0.5, 0.5, 0.5))
        self.assertIsNotNone(st)
        self.assertEqual(len(st), 8)
        self.assertIsNone(pg.point_stencil((-1.0, 0.5, 0.5)))
        self.assertIsNotNone(pg.constraint_stencil((0.5, 0.5, 0.5)))
        self.assertEqual(pg.sample(f, ()), ())
        vals = pg.sample(f, [(0.5, 0.5, 0.5), (99.0, 0.0, 0.0)])
        self.assertIsNotNone(vals[0])
        self.assertIsNone(vals[1])
        self.assertAlmostEqual(pg.interpolate(f, (0.0, 0.0, 0.0)), 0.0)

        pg_sup = grid.PhysicalGrid(
            shape, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), support=support, library=SOLVER_LIB
        )
        self.assertIsNone(pg_sup.constraint_stencil((0.5, 0.5, 0.5)))

        # PhysicalGrid validation errors
        with self.assertRaises(ValueError):
            grid.PhysicalGrid((1, 2, 2), (0, 0, 0), (1, 1, 1), library=SOLVER_LIB)
        with self.assertRaises(ValueError):
            grid.PhysicalGrid(shape, (0, 0, 0), (0, 1, 1), library=SOLVER_LIB)
        with self.assertRaises(ValueError):
            grid.PhysicalGrid(shape, (math.nan, 0, 0), (1, 1, 1), library=SOLVER_LIB)
        with self.assertRaises(ValueError):
            grid.PhysicalGrid(
                shape, (0, 0, 0), (1, 1, 1), support=[True], library=SOLVER_LIB
            )
        with self.assertRaises(ValueError):
            grid.PhysicalGrid(
                shape, (0, 0, 0), (1, 1, 1), support=[1] * n, library=SOLVER_LIB
            )  # type: ignore[list-item]

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_consensus_operator_all_methods_and_errors(self) -> None:
        # 4 nodes, 3 rows (row 0 ungrouped, rows 1-2 in group 0)
        indptr = [0, 2, 4, 6]
        indices = [0, 1, 1, 2, 2, 3]
        data = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
        weights = [1.0, 2.0, 3.0]
        targets = [0.5, 1.0, 1.5]
        groups = [-1, 0, 0]

        op = consensus.ConsensusOperator(
            4, indptr, indices, data, weights, targets, groups, library=SOLVER_LIB
        )
        self.assertEqual(op.shape, (3, 4))
        x = [0.0, 1.0, 2.0, 3.0]
        self.assertEqual(len(op.apply(x)), 3)
        self.assertEqual(len(op.adjoint([1.0, 2.0, 3.0])), 4)
        self.assertEqual(len(op.center_weight([1.0, 2.0, 3.0])), 3)
        self.assertEqual(len(op.matvec(x)), 4)
        self.assertEqual(len(op.rhs()), 4)
        self.assertEqual(len(op.diagonal()), 4)
        self.assertEqual(len(op.residual(x)), 3)
        self.assertEqual(len(op.residual(x, center_weights=[1.0, 1.0, 1.0])), 3)
        self.assertGreaterEqual(op.energy(x), 0.0)

        # Restrict to local nodes [0, 1] with previous exterior values
        loc = op.restrict([0, 1], x)
        self.assertEqual(loc.shape, (3, 2))
        self.assertEqual(len(loc.apply([0.0, 1.0])), 3)

        # Default groups=None and from_constraints
        op_nogrp = consensus.ConsensusOperator(
            4, indptr, indices, data, weights, targets, None, library=SOLVER_LIB
        )
        self.assertEqual(op_nogrp.shape, (3, 4))

        cs = _SimpleConstraints((3, 4), indptr, indices, data, weights, targets, groups)
        op_fc = consensus.ConsensusOperator.from_constraints(cs, library=SOLVER_LIB)
        self.assertEqual(op_fc.shape, (3, 4))

        # Validation & error paths
        with self.assertRaises(TypeError):
            consensus._integer(True)
        with self.assertRaises(TypeError):
            consensus._integer(np.bool_(False))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            consensus._integer(-1)
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4, [0, 2], indices, data, weights, targets, groups, library=SOLVER_LIB
            )
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4, indptr, indices, data, weights, targets, [0], library=SOLVER_LIB
            )
        bad_cs = SimpleNamespace(
            matrix=SimpleNamespace(format="csc", shape=(3, 4)), weights=weights
        )
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator.from_constraints(bad_cs, library=SOLVER_LIB)
        with self.assertRaises(EngineError):
            consensus.ConsensusOperator(
                4,
                indptr,
                indices,
                data,
                weights,
                targets,
                groups,
                library=ROOT / "bad.so",
            )
        # Native creation failure (negative weight)
        with self.assertRaises(EngineError):
            consensus.ConsensusOperator(
                4,
                indptr,
                indices,
                data,
                [-1.0, 1.0, 1.0],
                targets,
                groups,
                library=SOLVER_LIB,
            )
        # Native eval failure (wrong field length)
        with self.assertRaises(EngineError):
            op.apply([1.0])
        # Native custom residual failure (wrong center_weights length)
        with self.assertRaises(EngineError):
            op.residual(x, center_weights=[1.0])
        # Missing wf_consensus_residual_v1 symbol
        op_mock = object.__new__(consensus.ConsensusOperator)
        op_mock._lib = SimpleNamespace()
        op_mock._handle = ct.c_void_p(1)
        op_mock._rows = 3
        with self.assertRaisesRegex(EngineError, "custom consensus centering"):
            op_mock.residual(x, center_weights=[1.0, 1.0, 1.0])

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_consensus_operator_vectorized_buffers_and_out(self) -> None:
        from array import array

        indptr = np.array([0, 2, 4, 6], dtype=np.int64)
        indices = np.array([0, 1, 1, 2, 2, 3], dtype=np.int32)
        data = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        weights = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        targets = np.array([0.5, 1.0, 1.5], dtype=np.float64)
        groups = np.array([-1, 0, 0], dtype=np.int64)

        op_ref = consensus.ConsensusOperator(
            4,
            indptr.tolist(),
            indices.tolist(),
            data.tolist(),
            weights.tolist(),
            targets.tolist(),
            groups.tolist(),
            library=SOLVER_LIB,
        )
        op_np = consensus.ConsensusOperator(
            4, indptr, indices, data, weights, targets, groups, library=SOLVER_LIB
        )
        op_arr = consensus.ConsensusOperator(
            4,
            array("Q", indptr.tolist()),
            array("i", indices.tolist()),
            array("d", data.tolist()),
            array("f", weights.tolist()),
            array("d", targets.tolist()),
            array("q", groups.tolist()),
            library=SOLVER_LIB,
        )
        # Non-contiguous slices and read-only NumPy inputs
        ro_data = np.empty(12, dtype=np.float64)
        ro_data[::2] = data
        ro_view = ro_data[::2]
        ro_view.flags.writeable = False
        op_ro = consensus.ConsensusOperator(
            4,
            indptr,
            np.array([0, 99, 1, 99, 1, 99, 2, 99, 2, 99, 3, 99], dtype=np.int64)[::2],
            ro_view,
            weights,
            targets,
            None,
            library=SOLVER_LIB,
        )
        self.assertEqual(op_ro.shape, (3, 4))

        x_np = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        x_ro = x_np.copy()
        x_ro.flags.writeable = False
        x_arr = array("d", x_np.tolist())
        y_np = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        cw_np = np.array([1.0, 1.0, 1.0], dtype=np.float64)

        for op in (op_np, op_arr):
            self.assertEqual(op.apply(x_ro), op_ref.apply(x_np))
            self.assertEqual(op.adjoint(y_np), op_ref.adjoint(y_np))
            self.assertEqual(op.center_weight(y_np), op_ref.center_weight(y_np))
            self.assertEqual(op.matvec(x_arr), op_ref.matvec(x_np))
            self.assertEqual(op.rhs(), op_ref.rhs())
            self.assertEqual(op.diagonal(), op_ref.diagonal())
            self.assertEqual(op.residual(x_np), op_ref.residual(x_np))
            self.assertEqual(
                op.residual(x_np, center_weights=cw_np),
                op_ref.residual(x_np, center_weights=cw_np),
            )
            e = op.energy(x_np)
            self.assertIsInstance(e, float)
            self.assertEqual(e, op_ref.energy(x_np))

        # NumPy and array('d') out buffers for every evaluation method
        for make_out in (
            lambda n: np.full(n, -99.0, dtype=np.float64),
            lambda n: array("d", [-99.0] * n),
        ):
            out3 = make_out(3)
            res = op_np.apply(x_np, out=out3)
            self.assertIs(res, out3)
            self.assertEqual(tuple(res), op_ref.apply(x_np))

            out4 = make_out(4)
            res = op_np.adjoint(y_np, out=out4)
            self.assertIs(res, out4)
            self.assertEqual(tuple(res), op_ref.adjoint(y_np))

            out3 = make_out(3)
            res = op_np.center_weight(y_np, out=out3)
            self.assertIs(res, out3)
            self.assertEqual(tuple(res), op_ref.center_weight(y_np))

            out4 = make_out(4)
            res = op_np.matvec(x_np, out=out4)
            self.assertIs(res, out4)
            self.assertEqual(tuple(res), op_ref.matvec(x_np))

            out4 = make_out(4)
            res = op_np.rhs(out=out4)
            self.assertIs(res, out4)
            self.assertEqual(tuple(res), op_ref.rhs())

            out4 = make_out(4)
            res = op_np.diagonal(out=out4)
            self.assertIs(res, out4)
            self.assertEqual(tuple(res), op_ref.diagonal())

            out3 = make_out(3)
            res = op_np.residual(x_np, out=out3)
            self.assertIs(res, out3)
            self.assertEqual(tuple(res), op_ref.residual(x_np))

            out3 = make_out(3)
            res = op_np.residual(x_np, center_weights=cw_np, out=out3)
            self.assertIs(res, out3)
            self.assertEqual(tuple(res), op_ref.residual(x_np, center_weights=cw_np))

        # Restrict with NumPy arrays and array.array
        loc_np = op_np.restrict(np.array([0, 1], dtype=np.uint64), x_np)
        self.assertEqual(loc_np.shape, (3, 2))
        self.assertEqual(
            loc_np.apply(np.array([0.0, 1.0])),
            op_ref.restrict([0, 1], x_np).apply([0.0, 1.0]),
        )

        # Pure-Python fallback (when NumPy is unavailable)
        with patch.object(consensus, "_numpy", return_value=None):
            op_py = consensus.ConsensusOperator(
                4,
                array("Q", indptr.tolist()),
                array("i", indices.tolist()),
                array("d", data.tolist()),
                array("f", weights.tolist()),
                targets.tolist(),
                None,
                library=SOLVER_LIB,
            )
            out4 = array("d", [0.0] * 4)
            self.assertIs(op_py.matvec(x_arr, out=out4), out4)
            self.assertEqual(tuple(out4), op_ro.matvec(x_np))
            op_py_grp = consensus.ConsensusOperator(
                4,
                indptr.tolist(),
                indices.tolist(),
                data.tolist(),
                weights.tolist(),
                targets.tolist(),
                array("q", groups.tolist()),
                library=SOLVER_LIB,
            )
            self.assertEqual(op_py_grp.energy(x_arr), op_ref.energy(x_np))

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_consensus_operator_vectorized_validation_errors(self) -> None:
        from array import array

        indptr = np.array([0, 2, 4, 6], dtype=np.int64)
        indices = np.array([0, 1, 1, 2, 2, 3], dtype=np.int64)
        data = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        weights = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        targets = np.array([0.5, 1.0, 1.5], dtype=np.float64)
        groups = np.array([-1, 0, 0], dtype=np.int64)
        op = consensus.ConsensusOperator(
            4, indptr, indices, data, weights, targets, groups, library=SOLVER_LIB
        )
        x = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)

        # Booleans and complex numbers rejected for floats and indices
        with self.assertRaises(TypeError):
            op.apply(np.array([True, False, True, False]))
        with self.assertRaises(TypeError):
            op.apply(np.array([1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j]))
        with self.assertRaises(TypeError):
            consensus.ConsensusOperator(
                4,
                np.array([True, False, True, False]),
                indices,
                data,
                weights,
                targets,
                groups,
                library=SOLVER_LIB,
            )
        with self.assertRaises(TypeError):
            consensus.ConsensusOperator(
                4,
                indptr,
                np.array([0.0, 1.0, 1.0, 2.0, 2.0, 3.0]),
                data,
                weights,
                targets,
                groups,
                library=SOLVER_LIB,
            )
        with self.assertRaises(TypeError):
            consensus.ConsensusOperator(
                4,
                indptr,
                indices,
                data,
                weights,
                targets,
                np.array([True, False, True]),
                library=SOLVER_LIB,
            )
        with self.assertRaises(TypeError):
            consensus.ConsensusOperator(
                4,
                indptr,
                indices,
                array("u", "abcdef"),
                weights,
                targets,
                groups,
                library=SOLVER_LIB,
            )
        with self.assertRaises(TypeError):
            consensus.ConsensusOperator(
                4,
                indptr,
                array("d", [0.0, 1.0, 1.0, 2.0, 2.0, 3.0]),
                data,
                weights,
                targets,
                groups,
                library=SOLVER_LIB,
            )

        # Precision-losing integers in float64
        for bad_int in (
            np.array([0, 1, 2, (1 << 53) + 1], dtype=np.int64),
            np.array([0, 1, 2, (1 << 63) - 1], dtype=np.int64),
            np.array([0, 1, 2, (1 << 53) + 1], dtype=np.uint64),
            np.array([0, 1, 2, (1 << 64) - 1], dtype=np.uint64),
            array("q", [0, 1, 2, (1 << 53) + 1]),
        ):
            with self.assertRaises(ValueError):
                op.apply(bad_int)
        # Exact power-of-two large integer is accepted
        self.assertEqual(len(op.apply(np.array([0, 1, 2, 1 << 54], dtype=np.int64))), 3)

        # Out-of-range indices and groups (negative and > sys.maxsize)
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4,
                indptr,
                np.array([0, -1, 1, 2, 2, 3], dtype=np.int64),
                data,
                weights,
                targets,
                groups,
                library=SOLVER_LIB,
            )
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4,
                indptr,
                np.array([0, 1, 1, 2, 2, sys.maxsize + 1], dtype=np.uint64),
                data,
                weights,
                targets,
                groups,
                library=SOLVER_LIB,
            )
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4,
                indptr,
                array("Q", [0, 1, 1, 2, 2, sys.maxsize + 1]),
                data,
                weights,
                targets,
                groups,
                library=SOLVER_LIB,
            )
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4,
                indptr,
                indices,
                data,
                weights,
                targets,
                np.array([-2, 0, 0], dtype=np.int64),
                library=SOLVER_LIB,
            )
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4,
                indptr,
                indices,
                data,
                weights,
                targets,
                np.array([0, 0, sys.maxsize + 1], dtype=np.uint64),
                library=SOLVER_LIB,
            )
        with self.assertRaises(ValueError):
            consensus.ConsensusOperator(
                4,
                indptr,
                indices,
                data,
                weights,
                targets,
                np.array([0, 0], dtype=np.int64),
                library=SOLVER_LIB,
            )

        # 2D input array rejected
        with self.assertRaises(ValueError):
            op.apply(np.zeros((2, 2), dtype=np.float64))

        # Invalid out buffers: wrong type, wrong dtype, wrong length, 2D, non-contiguous, read-only, aliased
        with self.assertRaises(TypeError):
            op.matvec(x, out=[0.0, 0.0, 0.0, 0.0])
        with self.assertRaises(TypeError):
            op.matvec(x, out=np.zeros(4, dtype=np.float32))
        with self.assertRaises(TypeError):
            op.matvec(x, out=array("f", [0.0] * 4))
        with self.assertRaises(TypeError):
            op.matvec(x, out=np.zeros(4, dtype=">f8"))
        with self.assertRaises(ValueError):
            op.matvec(x, out=np.zeros(3, dtype=np.float64))
        with self.assertRaises(ValueError):
            op.matvec(x, out=array("d", [0.0] * 3))
        with self.assertRaises(ValueError):
            op.matvec(x, out=np.zeros((2, 2), dtype=np.float64))
        with self.assertRaises(ValueError):
            op.matvec(x, out=np.zeros(8, dtype=np.float64)[::2])
        ro_out = np.zeros(4, dtype=np.float64)
        ro_out.flags.writeable = False
        with self.assertRaises(ValueError):
            op.matvec(x, out=ro_out)
        # Aliased out buffers (same array, overlapping slice, array('d'), and custom center_weights)
        with self.assertRaises(ValueError):
            op.matvec(x, out=x)
        shared = np.arange(6, dtype=np.float64)
        with self.assertRaises(ValueError):
            op.apply(shared[:4], out=shared[2:5])
        x_arr = array("d", [0.0, 1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            op.matvec(x_arr, out=x_arr)
        cw = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        with self.assertRaises(ValueError):
            op.residual(x, center_weights=cw, out=cw)


class BlocksPlanGlobalCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(os.environ, {"WF_SOLVER_LIBRARY": str(SOLVER_LIB)})
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_blocks_gather_prepare_exterior_and_advance(self) -> None:
        out = np.zeros(3, dtype=np.float64)
        vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
        local = np.array([1, 3, 0], dtype=np.int64)
        order = np.array([2, 0, 1], dtype=np.int64)
        blocks.gather_fixed(out, None, vals, local, order)
        np.testing.assert_array_equal(out, [40.0, 10.0, 20.0])

        # Sparse gather_fixed
        out2 = np.full(2, np.nan, dtype=np.float64)
        idx = np.array([0, 2], dtype=np.int64)
        svals = np.array([5.0, 9.0], dtype=np.float64)
        blocks.gather_fixed(
            out2, idx, svals, np.array([2, 0], np.int64), np.array([0, 1], np.int64)
        )
        np.testing.assert_array_equal(out2, [9.0, 5.0])

        # Invalid buffer error in _pointer
        ro = out.copy()
        ro.flags.writeable = False
        with self.assertRaises(ValueError):
            blocks._pointer(ro, 3, writable=True)
        with self.assertRaises(ValueError):
            blocks._pointer(np.zeros(3, dtype=np.float32), 3)

        # Blocks.prepare & Blocks.exterior with coarse prolongation
        visit = np.array([[[0, 1]]], dtype=np.int64)
        blk = blocks.Blocks((2, 2, 4), 2, visit, zero_gauge=True)

        class _Space:
            def prolong_box(self, lo, hi, correction):
                return np.full(tuple(hi - lo), float(correction[0]), dtype=np.float64)

            def prolong_nodes(self, zyx, correction):
                return np.full(len(zyx), float(correction[0]), dtype=np.float64)

        cur = np.zeros((2, 2, 2), dtype=np.float64)
        decl = np.full((2, 2, 2), np.nan, dtype=np.float64)
        decl[0, 0, 1] = 3.0
        fixed = blk.prepare(
            np.array([0, 0, 0], np.int64),
            np.array([2, 2, 2], np.int64),
            cur,
            decl,
            stamp=1,
            space=_Space(),
            correction=np.array([0.5]),
        )
        self.assertEqual(fixed[0, 0, 0], 0.0)
        self.assertEqual(fixed[0, 0, 1], 3.0)
        # Without correction
        fixed2 = blk.prepare(
            np.array([0, 0, 0], np.int64),
            np.array([2, 2, 2], np.int64),
            cur.copy(),
            None,
            stamp=0,
            space=_Space(),
            correction=None,
        )
        self.assertEqual(fixed2[0, 0, 0], 0.0)

        # Exterior with stamp triggering prolong_nodes + wf_apply_exterior_v1
        # Chunk (0,0,1) (node 2) has visit=1 >= stamp=1, so coarse correction applies.
        ext_vals = np.array([1.0, 2.0], dtype=np.float64)
        ext_out = blk.exterior(
            np.array([1, 2], np.int64),
            ext_vals,
            np.array([np.nan, np.nan], dtype=np.float64),
            stamp=1,
            space=_Space(),
            correction=np.array([0.25]),
        )
        self.assertAlmostEqual(ext_out[1], 2.25)

        # Exterior with stamp=None (no prolongation)
        ext_none = blk.exterior(
            np.array([0, 2], np.int64),
            np.array([1.0, 2.0], dtype=np.float64),
            None,
            stamp=None,
            space=_Space(),
            correction=None,
        )
        self.assertEqual(ext_none.shape, (2,))

        # Native error propagation in blocks._call
        with self.assertRaises(EngineError):
            blk.prepare(
                np.array([5, 0, 0], np.int64),
                np.array([6, 1, 1], np.int64),
                np.zeros((1, 1, 1), dtype=np.float64),
                None,
                stamp=0,
                space=_Space(),
                correction=None,
            )

        # advance()
        prog = blocks.advance(
            {
                "sweep": 1,
                "next_block": 0,
                "nonconverged_solves": 0,
                "sweep_max_update": 0.0,
            },
            sweep=1,
            block=0,
            blocks=2,
            first_exact=1,
            anchors_checked=True,
            stats={"damped": 0, "minimum": 1.0},
            solved={
                "solver": {"converged": False, "reason": "maxiter"},
                "change": 0.5,
                "step": 0.5,
            },
            policy="continue",
        )
        self.assertEqual(prog.next_block, 1)
        self.assertEqual(prog.nonconverged, 1)

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_plan_schedule_and_error_paths(self) -> None:
        keys = np.array([[0, 0, i] for i in range(6)], np.int64)
        p = plan.Plan(keys, (1, 1, 12), 2, 1, False, 8)
        self.assertEqual(p.bounds(keys[0]).shape, (4, 3))
        p.validate_cursor(2, 1, 0)
        self.assertEqual(p.coupled(None), 3)

        stencil = StencilConstraints([[0, 4]], [[1, -1]], (1, 1, 12))
        self.assertEqual(p.coupled(stencil), 1)

        # Run with policy returning False (completes) and hazard
        pol_calls = []
        done = p.run(
            2,
            1,
            0,
            2,
            1,
            stop=lambda: False,
            policy=lambda: (pol_calls.append(1), False)[1],
            begin=lambda s, i: True,
            prepare=lambda s, i, st, reads: (
                (
                    reads.append(np.array([0], np.int64))
                    if reads is not None and i == 1
                    else None
                )
                or True
            ),
            refresh=lambda i: None,
            submit=lambda i: None,
            collect=lambda i: None,
            commit=lambda s, i: None,
        )
        self.assertTrue(done)
        self.assertTrue(pol_calls)

        # Controlled stop returns False
        stopped = p.run(
            1,
            1,
            0,
            1,
            0,
            stop=lambda: True,
            policy=None,
            begin=lambda s, i: None,
            prepare=lambda s, i, st, reads: False,
            refresh=lambda i: None,
            submit=lambda i: None,
            collect=lambda i: None,
            commit=lambda s, i: None,
        )
        self.assertFalse(stopped)

        # Callback exception re-raised
        with self.assertRaisesRegex(RuntimeError, "boom"):
            p.run(
                1,
                1,
                0,
                1,
                0,
                stop=lambda: False,
                policy=None,
                begin=lambda s, i: (_ for _ in ()).throw(RuntimeError("boom")),
                prepare=lambda s, i, st, reads: True,
                refresh=lambda i: None,
                submit=lambda i: None,
                collect=lambda i: None,
                commit=lambda s, i: None,
            )

        # Validation error branches
        with self.assertRaises(ValueError):
            plan.Plan(np.zeros((0, 3), np.int64), (1, 1, 4), 2, 1, False, 0)
        with self.assertRaises(ValueError):
            plan.Plan(keys, (1, 1), 2, 1, False, 0)
        with self.assertRaises(ValueError):
            plan.Plan(keys, (1, 1, 12), 2, 1, False, 4)
        with self.assertRaises(ValueError):
            plan._int64(-1)
        with self.assertRaises(ValueError):
            plan._buffer(np.zeros(3, np.float32), np.float64)
        with self.assertRaises(ValueError):
            p.bounds(np.array([0, 0], np.int64))
        bad_stencil = SimpleNamespace(
            _nodes=np.zeros((2, 2), np.int64),
            _coeff=np.zeros((1, 2), np.float64),
            _groups=np.zeros(2, np.int64),
            _weights=np.zeros(2, np.float64),
        )
        with self.assertRaises(ValueError):
            p.coupled(bad_stencil)
        with self.assertRaises(ValueError):
            p.run(
                1,
                1,
                0,
                1,
                300,
                stop=lambda: False,
                policy=None,
                begin=lambda s, i: True,
                prepare=lambda s, i, st, r: True,
                refresh=lambda i: None,
                submit=lambda i: None,
                collect=lambda i: None,
                commit=lambda s, i: None,
            )
        # Missing symbol in _bind
        plan._bind.cache_clear()
        try:
            with self.assertRaises(EngineError):
                plan._bind(object())  # type: ignore[arg-type]
        finally:
            plan._bind.cache_clear()

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_global_residual_verify_and_errors(self) -> None:
        shape = (2, 2, 6)
        phi = np.broadcast_to(np.arange(6.0), shape).copy()
        target = np.zeros((*shape, 3), np.float32)
        target[..., 0] = 1.0
        weights = np.ones(shape, np.float32)
        observed = np.ones(shape, bool)

        def read_arr(arr):
            return lambda lo, hi: arr[
                tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
            ]

        def obs(lo, hi):
            return (
                read_arr(target)(lo, hi),
                read_arr(weights)(lo, hi),
                read_arr(observed)(lo, hi),
                {"a": "0" * 64},
            )

        def anchors(lo, hi):
            out = np.full(tuple(hi - lo), np.nan)
            if np.all(lo == 0):
                out[0, 0, 0] = 0.0
            return out

        rows = StencilConstraints([[0, 5]], [[1, -1]], shape, targets=[-5.0])
        regions: list = []
        res = global_residual.verify(
            shape,
            3,
            np.ones(3),
            read_arr(phi),
            obs,
            anchors,
            rows.restrict,
            1e-6,
            None,
            0.25,
            regions,
        )
        self.assertEqual(res["status"], "VERIFIED")
        self.assertTrue(regions)

        # Custom .native provider and failing regions telemetry
        class _NativeProv:
            def native(self, lo, hi, nodes):
                from sprezzatura.restrict import restrict

                return restrict(rows, lo, hi, nodes)

        class _BadList(list):
            def append(self, _item):
                raise RuntimeError("telemetry full")

        bad_regions = _BadList()
        res2 = global_residual.verify(
            shape,
            3,
            np.ones(3),
            read_arr(phi),
            obs,
            anchors,
            _NativeProv(),
            1e-6,
            None,
            None,
            bad_regions,
        )
        self.assertEqual(res2["status"], "VERIFIED")
        self.assertEqual(len(bad_regions), 0)

        # Early stop
        paused = global_residual.verify(
            shape,
            3,
            np.ones(3),
            read_arr(phi),
            obs,
            anchors,
            None,
            1e-6,
            lambda: True,
            None,
            None,
        )
        self.assertEqual(paused["status"], "PAUSED")

        # _observations validation including fake torch-like objects
        class _FakeTensor:
            def __init__(self, arr, torch_dtype):
                self._arr = arr
                self.dtype = torch_dtype

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        good_t = (
            _FakeTensor(target, "torch.float32"),
            _FakeTensor(weights, "torch.float32"),
            _FakeTensor(observed, "torch.bool"),
            {"k": "a" * 64},
        )
        self.assertEqual(len(global_residual._observations(good_t, shape)), 3)

        with self.assertRaises(ValueError):
            global_residual._observations((target, weights), shape)
        with self.assertRaises(ValueError):
            global_residual._observations(
                (_FakeTensor(target, "torch.float64"), weights, observed, {}), shape
            )
        with self.assertRaises(ValueError):
            global_residual._observations(
                (target, np.zeros_like(weights), observed, {}), shape
            )
        with self.assertRaises(ValueError):
            global_residual._observations(
                (target, weights, observed, {"k": "not-sha"}), shape
            )
        with self.assertRaises(ValueError):
            global_residual.verify(
                (1, 2, 2),
                2,
                np.ones(3),
                read_arr(phi),
                obs,
                anchors,
                None,
                1e-6,
                None,
                None,
                None,
            )
        bad_phi = phi.copy()
        bad_phi[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            global_residual.verify(
                shape,
                3,
                np.ones(3),
                read_arr(bad_phi),
                obs,
                anchors,
                None,
                1e-6,
                None,
                None,
                None,
            )

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_checkpoint_writer_codec_and_error_paths(self) -> None:
        class _BudgetErr(Exception):
            pass

        eng_digest = _engine.identity(probe=True)["engine_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            w = checkpoint.Writer(root, False, _BudgetErr, engine_digest=eng_digest)
            try:
                w.check()
                w.admit(1024, 1 << 30, 0)
                with self.assertRaises(_BudgetErr):
                    w.admit(-1, None, 0)

                vals = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
                exact = np.zeros((2, 2, 2), dtype=np.bool_)
                exact[0, 0, 0] = True
                delta, offset, max_err = w.encode(vals, exact)
                self.assertGreaterEqual(max_err, 0.0)
                prev = w.preview(vals, exact)
                self.assertEqual(prev.shape, (2, 2, 2))
                packed = w.pack(np.ones((2, 2, 2), dtype=np.bool_))
                encoded = (delta, offset, packed)
                w.validate(encoded)

                # Save as valid NPZ and decode_chunk
                buf = io.BytesIO()
                np.savez(buf, delta=delta, offset=np.float64(offset), observed=packed)
                raw_npz = buf.getvalue()
                decoded = checkpoint.decode_chunk(raw_npz, (2, 2, 2))
                self.assertEqual(decoded[0].shape, (2, 2, 2))

                # box() for values and observed
                out_f = np.empty((2, 2, 2), dtype=np.float64)
                w.box(decoded, (0, 0, 0), np.array([0, 0, 0], np.int64), out_f, False)
                out_b = np.empty((2, 2, 2), dtype=np.bool_)
                w.box(decoded, (0, 0, 0), np.array([0, 0, 0], np.int64), out_b, True)
                self.assertTrue(out_b.all())

                # gather()
                g_out = np.empty(2, dtype=np.float64)
                w.gather(
                    decoded,
                    np.array([0, 7], np.int64),
                    np.array([1, 0], np.int64),
                    g_out,
                )
                self.assertAlmostEqual(g_out[1], 0.0, places=5)

                # write, read, correction, publish, retire
                w.write("0-0-0.g1.npz", raw_npz)
                sha = hashlib.sha256(raw_npz).hexdigest()
                got = w.read("0-0-0.g1.npz", sha, len(raw_npz))
                self.assertEqual(got, raw_npz)
                corr_name = w.correction(b"coarse-data")
                self.assertTrue(corr_name.startswith("COARSE_CORRECTION."))
                w.publish(b'{"gen":1}', ("0-0-0.g2.npz", raw_npz))
                w.publish(b'{"gen":2}', None)
                w.retire("0-0-0.g1.npz", sha, len(raw_npz))

                # Invalid read size & host library change
                with self.assertRaises(ValueError):
                    w.read("x", size=-1)
                with (
                    patch.object(checkpoint, "library", return_value=SimpleNamespace()),
                    self.assertRaisesRegex(RuntimeError, "changed during writer lease"),
                ):
                    w.write("bad.bin", b"x")
            finally:
                w.close()

            # Reopen resume=True and exercise __del__
            w2 = checkpoint.Writer(root, True, _BudgetErr)
            w2.check()
            w2.__del__()

        # Error helpers
        with self.assertRaises(ValueError):
            checkpoint._name("")
        with self.assertRaises(ValueError):
            checkpoint._array(np.zeros(4, np.float32), np.float64)
        with self.assertRaises(ValueError):
            checkpoint._chunk((np.zeros((2, 2)), 0.0, np.zeros(1, np.uint8)))
        with self.assertRaises(ValueError):
            checkpoint._inputs(np.zeros((2, 2)), np.zeros((2, 2), dtype=np.int32))  # type: ignore[arg-type]
        with self.assertRaises(OSError):
            checkpoint._check(-2, b"enoent", _BudgetErr)
        with self.assertRaises(ValueError):
            checkpoint._check(1, b"bad val", _BudgetErr)
        with self.assertRaises(_BudgetErr):
            checkpoint._check(2, b"budget", _BudgetErr)
        with self.assertRaises(RuntimeError):
            checkpoint._check(9, b"fatal", _BudgetErr)

        # _chunk_arrays error paths
        with self.assertRaises(ValueError):
            checkpoint._chunk_arrays(b"not-a-zip", (2, 2, 2))
        with self.assertRaises(ValueError):
            checkpoint._chunk_arrays(b"x", (0, 2, 2))
        bad_zip = io.BytesIO()
        with ZipFile(bad_zip, "w", compression=ZIP_STORED) as zf:
            zf.writestr("only.npy", b"123")
        with self.assertRaises(ValueError):
            checkpoint._chunk_arrays(bad_zip.getvalue(), (2, 2, 2))

        wrong_dtype_zip = io.BytesIO()
        np.savez(
            wrong_dtype_zip,
            delta=np.zeros((2, 2, 2), dtype=np.int32),
            offset=np.float64(0.0),
            observed=np.zeros(1, dtype=np.uint8),
        )
        with self.assertRaises(ValueError):
            checkpoint._chunk_arrays(wrong_dtype_zip.getvalue(), (2, 2, 2))

        with self.assertRaises(ValueError):
            checkpoint.Writer(Path("bad\x00path"), False, _BudgetErr)


class VolumeAndSamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {
                "SPREZZATURA_LIBRARY": str(SPREZZ_LIB),
                "WF_SOLVER_LIBRARY": str(SOLVER_LIB),
            },
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()

    @unittest.skipUnless(SPREZZ_LIB.is_file(), "libsprezzatura.so not built")
    def test_volume_local_remote_s3_and_errors(self) -> None:
        arr = np.arange(64, dtype="<f4").reshape(4, 4, 4)
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_local_zarr(
                Path(tmp) / "local.zarr",
                arr,
                chunks=(2, 2, 2),
                scale=[2.0, 2.0, 2.0],
                translation=[1.0, 2.0, 3.0],
                separator="/",
            )
            vol = Volume(str(root), 0, Path(tmp) / "cache", False)
            self.assertEqual(vol.shape, (4, 4, 4))
            self.assertEqual(vol.origin_xyz, [3.0, 2.0, 1.0])
            crop = vol.read([0, 0, 0], [3, 3, 3])
            np.testing.assert_allclose(crop, arr[:3, :3, :3])
            vol.confirm()

            # Invalid crop bounds
            with self.assertRaises(ValueError):
                vol.read([0, 0, 0], [5, 2, 2])

            # Mocked native decoder errors (-3 MemoryError, -1 ValueError)
            orig_decode = vol._decode
            vol._decode = lambda *_a: -3
            with self.assertRaises(MemoryError):
                vol.read([0, 0, 0], [2, 2, 2])
            vol._decode = lambda *_a: -1
            with self.assertRaises(ValueError):
                vol.read([0, 0, 0], [2, 2, 2])
            vol._decode = orig_decode

            # confirm() detects metadata, chunk, and decoder identity changes
            saved_attrs = (root / ".zattrs").read_bytes()
            (root / ".zattrs").write_bytes(saved_attrs + b" ")
            with self.assertRaisesRegex(ValueError, "source metadata changed"):
                vol.confirm()
            (root / ".zattrs").write_bytes(saved_attrs)

            chunk_file = root / "0" / "0" / "0" / "0"
            saved_chunk = chunk_file.read_bytes()
            chunk_file.write_bytes(b"\x00" * len(saved_chunk))
            with self.assertRaisesRegex(ValueError, "source chunk changed"):
                vol.confirm()
            chunk_file.write_bytes(saved_chunk)

            with (
                patch.object(workflow, "identity", return_value="f" * 64),
                self.assertRaisesRegex(ValueError, "native reader changed"),
            ):
                vol.confirm()

            # Remote HTTP & S3 fetch via mocked urlopen
            local_map = {
                ".zattrs": (root / ".zattrs").read_bytes(),
                "0/.zarray": (root / "0" / ".zarray").read_bytes(),
                "0/0/0/0": chunk_file.read_bytes(),
            }

            class _Resp:
                def __init__(self, data: bytes):
                    self._bio = io.BytesIO(data)

                def read(self, n=-1):
                    return self._bio.read(n)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            def fake_urlopen(url, timeout=30):
                for suffix, payload in local_map.items():
                    if url.endswith("/" + suffix):
                        return _Resp(payload)
                raise FileNotFoundError(url)

            cache_dir = Path(tmp) / "remote_cache"
            with patch("sprezzatura._volume.urlopen", side_effect=fake_urlopen):
                rvol = Volume("s3://test-bucket/vol.zarr", 0, cache_dir, False)
                self.assertTrue(
                    rvol.source.startswith("https://test-bucket.s3.amazonaws.com")
                )
                rcrop = rvol.read([0, 0, 0], [2, 2, 2])
                self.assertEqual(rcrop.shape, (2, 2, 2))
                rvol.confirm()

            # Offline read from populated cache succeeds; missing chunk fails
            rvol_off = Volume("s3://test-bucket/vol.zarr", 0, cache_dir, True)
            self.assertEqual(rvol_off.read([0, 0, 0], [2, 2, 2]).shape, (2, 2, 2))
            with self.assertRaises(FileNotFoundError):
                rvol_off.read([2, 2, 2], [4, 4, 4])

            # Tampered cached file detected
            cached_zattrs = rvol_off.root / ".zattrs"
            cached_zattrs.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "cached CT object changed"):
                Volume("s3://test-bucket/vol.zarr", 0, cache_dir, True)

            # Remote metadata changed on refresh & oversized object
            cache2 = Path(tmp) / "remote_cache2"
            with patch("sprezzatura._volume.urlopen", side_effect=fake_urlopen):
                r2 = Volume("https://example.org/v.zarr", 0, cache2, False)
                local_map[".zattrs"] = local_map[".zattrs"] + b" "
                with self.assertRaisesRegex(ValueError, "Remote CT metadata changed"):
                    r2.confirm()
                local_map[".zattrs"] = b"x" * ((1 << 20) + 10)
                with self.assertRaisesRegex(ValueError, "Zarr object too large"):
                    Volume("https://example.org/v2.zarr", 0, cache2, False)

            # Invalid S3 bucket & invalid OME metadata branches
            with self.assertRaises(ValueError):
                Volume("s3://BAD_BUCKET!/vol", 0, cache2, True)
            bad = Path(tmp) / "bad.zarr"
            bad.mkdir()
            (bad / ".zattrs").write_text(json.dumps({"multiscales": []}))
            with self.assertRaises(ValueError):
                Volume(str(bad), 0, cache2, False)
            (bad / ".zattrs").write_text(
                json.dumps(
                    {
                        "multiscales": [
                            {
                                "axes": [{"name": "x", "unit": "m"}],
                                "datasets": [
                                    {"path": "0", "coordinateTransformations": []}
                                ],
                            }
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                Volume(str(bad), 0, cache2, False)
            (bad / ".zattrs").write_text(
                json.dumps(
                    {
                        "multiscales": [
                            {
                                "axes": [
                                    {"name": "z", "unit": "micrometer"},
                                    {"name": "y", "unit": "micrometer"},
                                    {"name": "x", "unit": "micrometer"},
                                ],
                                "datasets": [
                                    {
                                        "path": "../escape",
                                        "coordinateTransformations": [
                                            {"type": "scale", "scale": [1, 1, 1]}
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                Volume(str(bad), 0, cache2, False)

            # Unsupported transform, wrong axis len, wrong zarr_format
            (bad / ".zattrs").write_text(
                json.dumps(
                    {
                        "multiscales": [
                            {
                                "axes": [
                                    {"name": "z", "unit": "micrometer"},
                                    {"name": "y", "unit": "micrometer"},
                                    {"name": "x", "unit": "micrometer"},
                                ],
                                "datasets": [
                                    {
                                        "path": "0",
                                        "coordinateTransformations": [
                                            {"type": "identity"}
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                Volume(str(bad), 0, cache2, False)
            (bad / ".zattrs").write_text(
                json.dumps(
                    {
                        "multiscales": [
                            {
                                "axes": [
                                    {"name": "z", "unit": "micrometer"},
                                    {"name": "y", "unit": "micrometer"},
                                    {"name": "x", "unit": "micrometer"},
                                ],
                                "datasets": [
                                    {
                                        "path": "0",
                                        "coordinateTransformations": [
                                            {"type": "scale", "scale": [1, 1]}
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                Volume(str(bad), 0, cache2, False)
            (bad / ".zattrs").write_text(
                json.dumps(
                    {
                        "multiscales": [
                            {
                                "axes": [
                                    {"name": "z", "unit": "micrometer"},
                                    {"name": "y", "unit": "micrometer"},
                                    {"name": "x", "unit": "micrometer"},
                                ],
                                "datasets": [
                                    {
                                        "path": "0",
                                        "coordinateTransformations": [
                                            {"type": "scale", "scale": [1, 1, 1]}
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
            (bad / "0").mkdir()
            (bad / "0" / ".zarray").write_text(
                json.dumps(
                    {
                        "zarr_format": 3,
                        "shape": [2, 2, 2],
                        "chunks": [2, 2, 2],
                        "dtype": "<f4",
                    }
                )
            )
            with self.assertRaises(ValueError):
                Volume(str(bad), 0, cache2, False)

            # _shape and path escape checks
            with self.assertRaises(ValueError):
                from sprezzatura._volume import _shape

                _shape([1, 2])
            with self.assertRaises(ValueError):
                vol._get("../outside")

    @unittest.skipUnless(SPREZZ_LIB.is_file(), "libsprezzatura.so not built")
    def test_sampling_ct_npy_zarr_grid_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fake_lib_path = t / "libwf_ct.so"
            fake_lib_path.write_bytes(b"fake-ct-lib")

            class _CallableAttr:
                def __init__(self, impl):
                    self._impl = impl
                    self.argtypes = None
                    self.restype = None

                def __call__(self, *args):
                    return self._impl(*args)

            class _FakeCTLib:
                def __init__(self):
                    self.dense_rc = 0
                    self.crop_rc = 0
                    self.cover_all = True
                    self.invoke_reader = True
                    self.wf_ct_stack_v1 = _CallableAttr(self._dense)
                    self.wf_ct_crop_stack_v1 = _CallableAttr(self._crop)

                def _dense(
                    self,
                    _ct_ptr,
                    _dtype_idx,
                    _shape_ptr,
                    _sup_ptr,
                    _origin_ptr,
                    _spacing_ptr,
                    _pts_ptr,
                    _nrm_ptr,
                    n_pts,
                    _off_ptr,
                    n_off,
                    stack_ptr,
                    mask_ptr,
                ):
                    if self.dense_rc:
                        return self.dense_rc
                    total = int(n_pts) * int(n_off)
                    st = np.ctypeslib.as_array(
                        ct.cast(stack_ptr, ct.POINTER(ct.c_float)), shape=(total,)
                    )
                    mk = np.ctypeslib.as_array(
                        ct.cast(mask_ptr, ct.POINTER(ct.c_bool)), shape=(total,)
                    )
                    st[:] = 42.0 if self.cover_all else np.nan
                    mk[:] = self.cover_all
                    return 0

                def _crop(
                    self,
                    reader_cb,
                    ctx,
                    _shape_ptr,
                    _chunks_ptr,
                    _origin_ptr,
                    _spacing_ptr,
                    _pts_ptr,
                    _nrm_ptr,
                    n_pts,
                    _off_ptr,
                    n_off,
                    stack_ptr,
                    mask_ptr,
                ):
                    if self.invoke_reader:
                        lo = (ct.c_size_t * 3)(0, 0, 0)
                        hi = (ct.c_size_t * 3)(2, 2, 2)
                        buf = (ct.c_double * 8)()
                        rc = reader_cb(ctx, lo, hi, ct.cast(buf, ct.c_void_p))
                        if rc:
                            return rc
                    if self.crop_rc:
                        return self.crop_rc
                    total = int(n_pts) * int(n_off)
                    st = np.ctypeslib.as_array(
                        ct.cast(stack_ptr, ct.POINTER(ct.c_float)), shape=(total,)
                    )
                    mk = np.ctypeslib.as_array(
                        ct.cast(mask_ptr, ct.POINTER(ct.c_bool)), shape=(total,)
                    )
                    st[:] = 7.0 if self.cover_all else np.nan
                    mk[:] = self.cover_all
                    return 0

            fake_ct = _FakeCTLib()
            ct_vol = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
            sup_vol = np.ones((4, 4, 4), dtype=bool)
            meta = {
                "shape_zyx": [4, 4, 4],
                "frame": "scroll-1",
                "voxel_um": 2.0,
                "origin_xyz": [0.0, 0.0, 0.0],
                "spacing_xyz": [1.0, 1.0, 1.0],
            }
            pts = np.zeros((2, 2, 3), dtype=np.float64)
            pts[0, 0] = [0.0, 0.0, 0.0]
            pts[0, 1] = [1.0, 0.0, 0.0]
            pts[1, 0] = [0.0, 1.0, 0.0]
            pts[1, 1] = [1.0, 1.0, 0.0]
            nrms = np.zeros((2, 2, 3), dtype=np.float64)
            nrms[..., 2] = 1.0
            offsets = [0.0, 0.5]

            orig_cdll = ct.CDLL

            def _cdll_dispatch(path, *a, **kw):
                if Path(path).resolve() == fake_lib_path.resolve():
                    return fake_ct
                return orig_cdll(path, *a, **kw)

            with patch.object(ct, "CDLL", side_effect=_cdll_dispatch):
                st, mk, rec = sampling.sample_ct_stack(
                    ct_vol,
                    {**meta, "support": sup_vol},
                    pts,
                    nrms,
                    offsets,
                    frame="scroll-1",
                    voxel_um=2.0,
                    library=fake_lib_path,
                )
                self.assertEqual(st.shape, (2, 2, 2))
                self.assertTrue(mk.all())
                self.assertEqual(rec["status"], "SAMPLED")

                fake_ct.cover_all = False
                _, _, rec_no = sampling.sample_ct_stack(
                    ct_vol,
                    meta,
                    pts,
                    nrms,
                    offsets,
                    frame="scroll-1",
                    voxel_um=2.0,
                    library=fake_lib_path,
                )
                self.assertEqual(rec_no["status"], "NO_COVERAGE")
                fake_ct.cover_all = True

                # sample_npy with support
                ct_path = t / "ct.npy"
                sup_path = t / "sup.npy"
                np.save(ct_path, ct_vol)
                np.save(sup_path, sup_vol)
                st2, _, _ = sampling.sample_npy(
                    ct_path,
                    meta,
                    pts,
                    nrms,
                    offsets,
                    frame="scroll-1",
                    voxel_um=2.0,
                    library=fake_lib_path,
                    support=sup_path,
                )
                self.assertEqual(st2.shape, (2, 2, 2))

                # _map_npy rejects NPZ
                npz_path = t / "bad.npz"
                np.savez(npz_path, a=ct_vol)
                with self.assertRaises(TypeError):
                    sampling._map_npy(npz_path)

                # Validation errors in sample_ct_stack & _request
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        np.zeros((4, 4), np.float32),
                        meta,
                        pts,
                        nrms,
                        offsets,
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        ct_vol,
                        {**meta, "support": np.ones((2, 2, 2), bool)},
                        pts,
                        nrms,
                        offsets,
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        ct_vol,
                        {**meta, "shape_zyx": [2, 2, 2]},
                        pts,
                        nrms,
                        offsets,
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        ct_vol,
                        meta,
                        pts,
                        nrms,
                        offsets,
                        frame="wrong",
                        voxel_um=2.0,
                        library=fake_lib_path,
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        ct_vol,
                        meta,
                        pts,
                        nrms,
                        offsets,
                        frame="scroll-1",
                        voxel_um=9.0,
                        library=fake_lib_path,
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        ct_vol,
                        {**meta, "spacing_xyz": [0.0, 1.0, 1.0]},
                        pts,
                        nrms,
                        offsets,
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        ct_vol,
                        meta,
                        pts,
                        nrms,
                        [],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                    )
                with self.assertRaises(ValueError):
                    sampling._vector([1.0, 2.0])

                fake_ct.dense_rc = 1
                with self.assertRaises(ValueError):
                    sampling.sample_ct_stack(
                        ct_vol,
                        meta,
                        pts,
                        nrms,
                        offsets,
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                    )
                fake_ct.dense_rc = 0

                # sample_zarr with native_crops=True and native_crops=False (including singleton crop pad)
                zroot = _write_local_zarr(
                    t / "z.zarr", ct_vol, chunks=(2, 2, 2), scale=[2.0, 2.0, 2.0]
                )
                _, mk_z1, rec_z1 = sampling.sample_zarr(
                    zroot,
                    meta,
                    pts,
                    nrms,
                    [0.0],
                    frame="scroll-1",
                    voxel_um=2.0,
                    library=fake_lib_path,
                    cache=t / "zcache",
                    native_crops=True,
                )
                self.assertIn("zarr", rec_z1)
                self.assertTrue(mk_z1.all())

                # native_crops=False exercises _sample_blocks including exact integer singleton axis pad!
                st_z2, mk_z2, _ = sampling.sample_zarr(
                    zroot,
                    meta,
                    pts,
                    nrms,
                    [0.0, 100.0],
                    frame="scroll-1",
                    voxel_um=2.0,
                    library=fake_lib_path,
                    cache=t / "zcache",
                    native_crops=False,
                )
                self.assertEqual(st_z2.shape, (2, 2, 2))
                self.assertTrue(mk_z2[0].any())
                self.assertFalse(mk_z2[1].any())

                # _sample_native_blocks error codes & reader failure propagation
                fake_ct.crop_rc = 3
                with self.assertRaises(MemoryError):
                    sampling.sample_zarr(
                        zroot,
                        meta,
                        pts,
                        nrms,
                        [0.0],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                        cache=t / "zcache",
                        native_crops=True,
                    )
                fake_ct.crop_rc = 1
                with self.assertRaises(ValueError):
                    sampling.sample_zarr(
                        zroot,
                        meta,
                        pts,
                        nrms,
                        [0.0],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                        cache=t / "zcache",
                        native_crops=True,
                    )
                fake_ct.crop_rc = 0

                # sample_zarr validation errors
                with self.assertRaises(ValueError):
                    sampling.sample_zarr(
                        "ftp://bad/url",
                        meta,
                        pts,
                        nrms,
                        [0.0],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                        cache=t / "zcache",
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_zarr(
                        zroot,
                        {**meta, "support": sup_vol},
                        pts,
                        nrms,
                        [0.0],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                        cache=t / "zcache",
                    )
                with self.assertRaises(ValueError):
                    sampling.sample_zarr(
                        zroot,
                        {**meta, "origin_xyz": [9.0, 0.0, 0.0]},
                        pts,
                        nrms,
                        [0.0],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                        cache=t / "zcache",
                    )
                # Invalid normals in _sample_blocks
                bad_nrms = nrms * 5.0
                with self.assertRaisesRegex(ValueError, "invalid covered normals"):
                    sampling.sample_zarr(
                        zroot,
                        meta,
                        pts,
                        bad_nrms,
                        [0.0],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                        cache=t / "zcache",
                        native_crops=False,
                    )
                # Reader exception inside _sample_native_blocks callback restored cleanly
                with (
                    patch.object(
                        Volume, "read", side_effect=RuntimeError("reader boom")
                    ),
                    self.assertRaisesRegex(RuntimeError, "reader boom"),
                ):
                    sampling.sample_zarr(
                        zroot,
                        meta,
                        pts,
                        nrms,
                        [0.0],
                        frame="scroll-1",
                        voxel_um=2.0,
                        library=fake_lib_path,
                        cache=t / "zcache",
                        native_crops=True,
                    )

                # read_grid valid & error cases
                grid_path = t / "grid.npz"
                valid_mask = np.ones((2, 2), dtype=np.bool_)
                np.savez(grid_path, points_xyz=pts, normals_xyz=nrms, valid=valid_mask)
                gx, gn = sampling.read_grid(grid_path)
                np.testing.assert_array_equal(gx, pts)
                np.testing.assert_array_equal(gn, nrms)

                import warnings

                bad_dup = t / "dup.npz"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with ZipFile(bad_dup, "w") as zf:
                        zf.writestr("a.npy", b"1")
                        zf.writestr("a.npy", b"2")
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    sampling.read_grid(bad_dup)

                bad_valid = t / "bad_valid.npz"
                np.savez(
                    bad_valid,
                    points_xyz=pts,
                    normals_xyz=nrms,
                    valid=np.zeros((2, 2), bool),
                )
                with self.assertRaisesRegex(ValueError, "validity differs"):
                    sampling.read_grid(bad_valid)

                bad_shape = t / "bad_shape.npz"
                np.savez(
                    bad_shape,
                    points_xyz=pts,
                    normals_xyz=np.zeros((1, 2, 3)),
                    valid=valid_mask,
                )
                with self.assertRaisesRegex(ValueError, "same shape"):
                    sampling.read_grid(bad_shape)

                # CLI main() for --ct and --zarr
                meta_path = t / "meta.json"
                meta_path.write_text(json.dumps(meta))
                out_ct = t / "out_ct"
                sampling.main(
                    [
                        "--library",
                        str(fake_lib_path),
                        "--ct-metadata",
                        str(meta_path),
                        "--grid",
                        str(grid_path),
                        "--output",
                        str(out_ct),
                        "--ct",
                        str(ct_path),
                        "--ct-support",
                        str(sup_path),
                        "--frame",
                        "scroll-1",
                        "--voxel-um",
                        "2.0",
                        "--depth-offsets",
                        "0.0",
                        "0.5",
                    ]
                )
                self.assertTrue((out_ct / "ct_stack.npz").is_file())
                self.assertTrue((out_ct / "receipt.json").is_file())

                out_z = t / "out_z"
                sampling.main(
                    [
                        "--library",
                        str(fake_lib_path),
                        "--ct-metadata",
                        str(meta_path),
                        "--grid",
                        str(grid_path),
                        "--output",
                        str(out_z),
                        "--zarr",
                        str(zroot),
                        "--cache",
                        str(t / "zcache2"),
                        "--frame",
                        "scroll-1",
                        "--voxel-um",
                        "2.0",
                        "--depth-offsets",
                        "0.0",
                    ]
                )
                self.assertEqual(
                    json.loads((out_z / "receipt.json").read_text())["backend"],
                    "wf_ct_crop_stack_v1",
                )

                # CLI parser errors
                from contextlib import redirect_stderr

                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    sampling.main(
                        [
                            "--library",
                            str(fake_lib_path),
                            "--ct-metadata",
                            str(meta_path),
                            "--grid",
                            str(grid_path),
                            "--output",
                            str(t / "bad1"),
                            "--zarr",
                            str(zroot),
                            "--frame",
                            "scroll-1",
                            "--voxel-um",
                            "2.0",
                            "--depth-offsets",
                            "0.0",
                        ]
                    )
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    sampling.main(
                        [
                            "--library",
                            str(fake_lib_path),
                            "--ct-metadata",
                            str(meta_path),
                            "--grid",
                            str(grid_path),
                            "--output",
                            str(t / "bad2"),
                            "--ct",
                            str(ct_path),
                            "--offline",
                            "--frame",
                            "scroll-1",
                            "--voxel-um",
                            "2.0",
                            "--depth-offsets",
                            "0.0",
                        ]
                    )
                fake_ct.cover_all = False
                with self.assertRaisesRegex(ValueError, "no covered samples"):
                    sampling.main(
                        [
                            "--library",
                            str(fake_lib_path),
                            "--ct-metadata",
                            str(meta_path),
                            "--grid",
                            str(grid_path),
                            "--output",
                            str(t / "bad3"),
                            "--ct",
                            str(ct_path),
                            "--frame",
                            "scroll-1",
                            "--voxel-um",
                            "2.0",
                            "--depth-offsets",
                            "0.0",
                        ]
                    )


class FieldCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(os.environ, {"WF_SOLVER_LIBRARY": str(SOLVER_LIB)})
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_solver_profile_library_digest_and_cpu_solves(self) -> None:
        for name in ("native-v1", "python-v1"):
            for method in ("pcg", "relations", "schwarz"):
                prof = field.solver_profile(name, method)
                self.assertIn("rtol", prof)
        with self.assertRaises(ValueError):
            field.solver_profile("bad", "pcg")  # type: ignore[arg-type]

        d_noprobe = field.library_digest("cpu", probe=False)
        d_probe32 = field.library_digest("cpu", probe=True, dtype="float32")
        self.assertEqual(d_noprobe, d_probe32)
        with self.assertRaises(ValueError):
            field.library_digest("cpu", probe="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            field._ordinal("tpu:0")
        with self.assertRaises(ValueError):
            field._library(-1, False, dtype="float16")  # type: ignore[arg-type]

        shape = (2, 2, 3)
        target = np.zeros((*shape, 3), dtype=np.float64)
        target[..., 0] = 1.0
        weights = np.ones(shape, dtype=np.float64)

        # Solve with float32, auto/spectral/amg/geometric, field_atol, pairs, reference, initial, constraints
        _, info_auto = field.solve_field(
            target, weights, preconditioner="auto", rtol=1e-10, maxiter=200
        )
        self.assertTrue(info_auto["converged"])
        self.assertEqual(info_auto["gauge"]["kind"], "zero")

        _, info32 = field.solve_field(
            target, weights, dtype="float32", rtol=1e-5, maxiter=200
        )
        self.assertEqual(info32["dtype"], "float32")

        fixed = np.full(shape, np.nan)
        fixed[0, 0, 0] = 2.0
        _, info_cert = field.solve_field(
            target,
            weights,
            fixed=fixed,
            initial=np.zeros(shape),
            preconditioner="amg",
            field_atol=1e-3,
            rtol=1e-10,
            maxiter=200,
        )
        self.assertEqual(
            info_cert["convergence_criterion"], "residual_and_field_error_bound"
        )
        self.assertIn("field_error_bound", info_cert)

        _, info_geo = field.solve_field(
            target,
            weights,
            fixed=fixed,
            pairs=[[0, 1]],
            lam=0.5,
            preconditioner="geometric",
            rtol=1e-8,
            maxiter=200,
        )
        self.assertEqual(info_geo["preconditioner"], "geometric")

        # Reference gauge: scalar and nodal
        _, info_ref_s = field.solve_field(
            target,
            weights,
            reference=np.zeros(shape),
            reference_weight=0.1,
            maxiter=200,
        )
        self.assertEqual(info_ref_s["gauge"]["kind"], "reference")
        _, info_ref_n = field.solve_field(
            target,
            weights,
            reference=np.zeros(shape),
            reference_weight=np.full(shape, 0.1),
            maxiter=200,
        )
        self.assertEqual(info_ref_n["gauge"]["weighting"], "nodal")

        # Constraints gauge (custom CSR without scipy + large group IDs remapped)
        cs = _SimpleConstraints(
            (3, 12),
            [0, 1, 2, 3],
            [0, 5, 6],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [3.0, 4.0, 5.0],
            [-1, 100, 100],
            gauge=True,
        )
        _, info_cs = field.solve_field(target, weights, constraints=cs, maxiter=200)
        self.assertEqual(info_cs["gauge"]["kind"], "constraints")

        # All-NaN fixed falls back to zero gauge; list/numpy-scalar inputs work
        _, info_nan = field.solve_field(
            target.tolist(),
            weights.tolist(),
            fixed=np.full(shape, np.nan),
            maxiter=50,
        )
        self.assertEqual(info_nan["gauge"]["kind"], "zero")

        # _real with numpy scalar list including NaN & fake torch tensor
        arr_from_list = field._real(
            [np.float32(1.0), np.float32(np.nan)], "x", allow_nan=True
        )
        self.assertTrue(np.isnan(arr_from_list[1]))

        class _FakeTorch:
            def __init__(self, a, *, cplx=False, flt=True):
                self._a = a
                self._c = cplx
                self._f = flt

            def detach(self):
                return self

            def is_complex(self):
                return self._c

            def cpu(self):
                return self

            def is_floating_point(self):
                return self._f

            def double(self):
                return self

            def numpy(self):
                return self._a

        self.assertEqual(field._host(_FakeTorch(weights)).shape, shape)
        with self.assertRaises(ValueError):
            field._host(_FakeTorch(weights, cplx=True))

        # Validation error branches in solve_field
        for kw in (
            {"dtype": "float16"},
            {"dtype": "float32", "preconditioner": "amg"},
            {"prepared": True},
            {"device": "cuda:0", "field_atol": 1e-3},
            {"field_atol": -1.0},
            {"device": "cuda:0", "preconditioner": "amg"},
            {
                "cells": field.FieldCells([0], [[1] * 8], [0], [field.CELL_NONE]),
                "preconditioner": "amg",
            },
            {
                "cells": field.FieldCells([0], [[1] * 8], [0], [field.CELL_NONE]),
                "device": "cpu",
            },
            {"maxiter": True},
            {"rtol": 0.0},
            {"lam": 1.0},
            {"reference": np.zeros(shape)},
            {"reference": np.zeros(shape), "reference_weight": -1.0},
        ):
            with self.assertRaises(ValueError):
                field.solve_field(target, weights, **kw)  # type: ignore[arg-type]

        # CSR validation errors in _bind_rows
        bad_unsorted = _SimpleConstraints(
            (1, 12), [0, 2], [3, 1], [1.0, 1.0], [1.0], [0.0], [-1]
        )
        with self.assertRaises(ValueError):
            field.solve_field(target, weights, constraints=bad_unsorted)
        with self.assertRaises(ValueError):
            field.solve_field(
                target, weights, constraints=SimpleNamespace(shape=(1, 1, 1))
            )  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            field.solve_field(
                target, weights, constraints=SimpleNamespace(matrix=cs.matrix)
            )  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            field.solve_field(
                target,
                weights,
                constraints=SimpleNamespace(
                    matrix=SimpleNamespace(format="csc", shape=(1, 12)),
                    weights=[1],
                    targets=[0],
                    groups=[-1],
                ),  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            field.solve_field(
                target,
                weights,
                constraints=SimpleNamespace(
                    matrix=cs.matrix,
                    weights=cs.weights,
                    targets=cs.targets,
                    groups=cs.groups,
                ),  # type: ignore[arg-type]
            )
        # StencilConstraints path in _bind_rows
        st_c = StencilConstraints([[0, 1]], [[1.0, -1.0]], shape, targets=[1.0])
        _, info_stc = field.solve_field(
            target, weights, fixed=fixed, constraints=st_c, maxiter=100
        )
        self.assertIn("iterations", info_stc)
        # Custom restrict returning None
        none_prov = SimpleNamespace(shape=shape, restrict=lambda lo, hi, ext: None)
        _, info_none = field.solve_field(
            target, weights, constraints=none_prov, maxiter=50
        )  # type: ignore[arg-type]
        self.assertEqual(info_none["gauge"]["kind"], "zero")

        # solver_profile missing symbol / rejected
        with (
            patch.object(_engine, "library", return_value=SimpleNamespace()),
            self.assertRaises(EngineError),
        ):
            field.solver_profile("native-v1", "pcg")
        bad_prof_fn = SimpleNamespace(wf_solver_profile_v1=lambda *_a: 1)
        with (
            patch.object(_engine, "library", return_value=bad_prof_fn),
            self.assertRaises(EngineError),
        ):
            field.solver_profile("native-v1", "pcg")

        # _library missing env and directory path
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WF_SOLVER_LIBRARY", None)
            with self.assertRaises(EngineError):
                field._library(-1, False)
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, {"WF_SOLVER_LIBRARY": td}),
            self.assertRaises(EngineError),
        ):
            field._library(-1, False)

        # _real error branches (non-numeric, non-finite, wrong shape, bad list item)
        with self.assertRaises(ValueError):
            field._real(["a"], "x")
        with self.assertRaises(ValueError):
            field._real([np.complex128(1j)], "x")
        with self.assertRaises(ValueError):
            field._real(np.array([np.inf]), "x")
        with self.assertRaises(ValueError):
            field._real(np.zeros((2, 2)), "x", (3,))
        with self.assertRaises(ValueError):
            field._indices(np.array([-1]), "idx", 5)
        with self.assertRaises(ValueError):
            field._no_exterior(np.array([0], np.int64))
        with self.assertRaises(ValueError):
            field.solve_field(np.zeros((2, 2, 2, 2)), weights)
        with self.assertRaises(ValueError):
            field.solve_field(target, np.zeros(shape))
        with self.assertRaises(ValueError):
            field.solve_field(target, weights, pairs=np.array([1, 2, 3]))

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_cuda_identity_cells_and_error_text_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_cuda_path = Path(tmp) / "libwf_cuda.so"
            fake_cuda_path.write_bytes(b"fake-cuda")

            def _ident(ordinal, res_p, _err):
                r = res_p._obj
                r.uuid[:] = list(range(16))
                r.major = 8
                r.minor = 9
                r.runtime_version = 12040
                r.driver_version = 12050
                return 0

            def _probe_or_solve(req_p, out_p, n, rep_p, _err):
                req, rep = req_p._obj, rep_p._obj
                for i in range(int(n)):
                    v = req.fixed[i]
                    out_p[i] = v if math.isfinite(v) else 8.0
                rep.iterations = 1
                rep.residual_norm = 0.0
                rep.residual_scale = 1.0
                rep.converged = 1
                return 0

            def _cells_solve(req_p, _cells_p, out_p, n, rep_p, _err):
                return _probe_or_solve(req_p, out_p, n, rep_p, _err)

            class _FakeCudaLib:
                pass

            fake_cuda = _FakeCudaLib()
            for attr, fn in (
                ("wf_cuda_get_identity_v1", _ident),
                ("wf_field_solve_v1", _probe_or_solve),
                ("wf_field_solve_fp32_v1", _probe_or_solve),
                ("wf_field_solve_cells_v1", _cells_solve),
                ("wf_field_solve_cells_fp32_v1", _cells_solve),
                ("wf_last_error_v1", lambda: b"short error: full detailed diagnostic"),
            ):

                class _W:
                    def __init__(self, f):
                        self._f = f
                        self.argtypes = None
                        self.restype = None

                    def __call__(self, *a):
                        return self._f(*a)

                setattr(fake_cuda, attr, _W(fn))

            # error_text expansion
            buf = ct.create_string_buffer(b"short error")
            self.assertIn("full detailed diagnostic", field.error_text(fake_cuda, buf))  # type: ignore[arg-type]

            field._identity.cache_clear()
            field._load.cache_clear()
            field._probe.cache_clear()
            try:
                with (
                    patch.dict(os.environ, {"WF_CUDA_LIBRARY": str(fake_cuda_path)}),
                    patch.object(ct, "CDLL", return_value=fake_cuda),
                ):
                    cid = field.cuda_identity("cuda:0")
                    self.assertEqual(cid["device"], "cuda:0")
                    self.assertEqual(cid["compute_capability"], [8, 9])

                    with self.assertRaises(ValueError):
                        field.cuda_identity("cpu")

                    shape = (2, 2, 2)
                    target = np.zeros((*shape, 3))
                    weights = np.ones(shape)
                    cs = _SimpleConstraints(
                        (1, 8), [0, 1], [0], [1.0], [1.0], [0.0], [-1], gauge=True
                    )
                    cells = field.FieldCells(
                        base=np.array([0], dtype=np.uint32),
                        weights=np.ones((1, 8), dtype=np.float64),
                        first=np.array([0], dtype=np.uint32),
                        second=np.array([field.CELL_NONE], dtype=np.uint32),
                    )
                    _, info_c64 = field.solve_field(
                        target,
                        weights,
                        device="cuda:0",
                        constraints=cs,
                        cells=cells,
                        dtype="float64",
                    )
                    self.assertEqual(info_c64["kernel"], "native-cuda-v1")
                    _, info_c32 = field.solve_field(
                        target,
                        weights,
                        device="cuda:0",
                        constraints=cs,
                        cells=cells,
                        dtype="float32",
                    )
                    self.assertEqual(info_c32["dtype"], "float32")

                    # _bind_cells validation errors
                    with self.assertRaises(ValueError):
                        field._bind_cells(
                            field.FieldCells([99], np.ones((1, 8)), [0], [0]),
                            nodes=8,
                            rows=1,
                        )
                    with self.assertRaises(ValueError):
                        field._bind_cells(
                            field.FieldCells([-1], np.ones((1, 8)), [0], [0]),
                            nodes=8,
                            rows=1,
                        )
                    with self.assertRaises(ValueError):
                        field._bind_cells(
                            field.FieldCells([[0]], np.ones((1, 8)), [0], [0]),
                            nodes=8,
                            rows=1,
                        )
            finally:
                field._identity.cache_clear()
                field._load.cache_clear()
                field._probe.cache_clear()


class VolumeRemoteUrlSecurityTests(unittest.TestCase):
    def test_volume_and_sample_zarr_reject_unsafe_remote_urls(self) -> None:
        from sprezzatura import _volume

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            benign = t / "benign-zarr"
            benign.mkdir()
            (benign / ".zattrs").write_text(json.dumps({"multiscales": []}))
            cache = t / "cache"

            bad_urls = [
                benign.as_uri(),
                "http://127.0.0.1:18080/zarr",
                "http://169.254.169.254/latest/meta-data",
                "http://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr",
                "ftp://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr",
                "https://user:pass@vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr",
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr?token=1",
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr#frag",
                "https://vesuvius-challenge-open-data.s3.amazonaws.com:8443/scroll.zarr",
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll\x00.zarr",
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll\r\n.zarr",
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll\x7f.zarr",
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/a/../secret",
                "https://127.0.0.1/scroll.zarr",
                "https://169.254.169.254/latest/meta-data",
            ]

            meta = {
                "frame": "scroll-1",
                "voxel_um": 2.0,
                "origin_xyz": [0.0, 0.0, 0.0],
                "spacing_xyz": [1.0, 1.0, 1.0],
            }
            pts = np.zeros((1, 1, 3), dtype=np.float64)
            nrms = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float64)

            with (
                patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": ""}),
                patch("socket.getaddrinfo") as mock_dns,
            ):
                for bad_url in bad_urls:
                    with (
                        self.subTest(target="Volume", url=bad_url),
                        self.assertRaises(ValueError),
                    ):
                        Volume(bad_url, level=0, cache=cache, offline=False)
                    with (
                        self.subTest(target="sample_zarr", url=bad_url),
                        self.assertRaises(ValueError),
                    ):
                        sampling.sample_zarr(
                            bad_url,
                            meta,
                            pts,
                            nrms,
                            [0.0],
                            frame="scroll-1",
                            voxel_um=2.0,
                            library=t / "unused.so",
                            cache=cache,
                        )
                mock_dns.assert_not_called()
            self.assertFalse(cache.exists())

            # Preserves s3:// -> https:// rewriting for allowed bucket
            self.assertEqual(
                _volume._validate_remote_url(
                    "s3://vesuvius-challenge-open-data/scroll.zarr/"
                ),
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr",
            )

    def test_dns_global_ip_validation_and_offline_no_dns(self) -> None:
        import socket

        from sprezzatura import _volume

        for private_ip in ("127.0.0.1", "169.254.169.254", "10.0.0.1", "::1"):
            with (
                self.subTest(ip=private_ip),
                patch(
                    "socket.getaddrinfo",
                    return_value=[
                        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (private_ip, 443))
                    ],
                ),
                self.assertRaisesRegex(ValueError, "private remote Zarr"),
            ):
                _volume._resolve_public_host(
                    "vesuvius-challenge-open-data.s3.amazonaws.com"
                )

        # Mixed public + private resolution must fail closed
        with (
            patch(
                "socket.getaddrinfo",
                return_value=[
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
                ],
            ),
            self.assertRaisesRegex(ValueError, "private remote Zarr"),
        ):
            _volume._resolve_public_host(
                "vesuvius-challenge-open-data.s3.amazonaws.com"
            )

        # DNS lookup failure raises ValueError cleanly
        with (
            patch("socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")),
            self.assertRaisesRegex(ValueError, "unavailable"),
        ):
            _volume._resolve_public_host(
                "vesuvius-challenge-open-data.s3.amazonaws.com"
            )

        # Public global IP passes
        with patch(
            "socket.getaddrinfo",
            return_value=[
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
            ],
        ):
            _volume._resolve_public_host(
                "vesuvius-challenge-open-data.s3.amazonaws.com"
            )

        # Offline reads for valid https:// and s3:// URLs must not perform DNS lookups
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            with patch("socket.getaddrinfo") as mock_dns:
                for valid_url in (
                    "s3://vesuvius-challenge-open-data/scroll.zarr",
                    "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr",
                ):
                    with self.assertRaises(FileNotFoundError):
                        Volume(valid_url, level=0, cache=cache, offline=True)
                mock_dns.assert_not_called()

    def test_remote_opener_rejects_unsafe_redirects_and_allows_bounded_https(
        self,
    ) -> None:
        import socket
        from email.message import Message
        from urllib.error import HTTPError
        from urllib.request import (
            FileHandler,
            FTPHandler,
            HTTPHandler,
            HTTPRedirectHandler,
        )

        from sprezzatura import _volume

        opener = _volume._build_remote_opener(allow_http=False)
        handler_types = tuple(type(h) for h in opener.handlers)
        self.assertNotIn(FileHandler, handler_types)
        self.assertNotIn(FTPHandler, handler_types)
        self.assertNotIn(HTTPHandler, handler_types)
        self.assertNotIn(HTTPRedirectHandler, handler_types)

        class _FakeResp:
            def __init__(self, payload: bytes):
                self._bio = io.BytesIO(payload)
                self.status = 200
                self.headers = Message()

            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)

            def close(self) -> None:
                self._bio.close()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()
                return False

        def _redirect_err(url: str, location: str | None) -> HTTPError:
            hdrs = Message()
            if location is not None:
                hdrs["Location"] = location
            return HTTPError(url, 302, "Found", hdrs, io.BytesIO(b""))

        def _fake_dns(host: str, port: int, **_kw):
            mapping = {
                "vesuvius-challenge-open-data.s3.amazonaws.com": "93.184.216.34",
                "cdn.hf.co": "93.184.216.35",
                "127.0.0.1": "127.0.0.1",
                "169.254.169.254": "169.254.169.254",
                "internal.corp": "10.0.0.5",
            }
            ip = mapping.get(host)
            if ip is None:
                raise socket.gaierror("unknown host")
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

        class _RedirectOpener:
            def __init__(self, location: str | None):
                self.location = location
                self.calls: list[str] = []

            def open(self, url: str, timeout: float = 30.0):
                self.calls.append(url)
                raise _redirect_err(url, self.location)

        start_url = (
            "https://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr/.zattrs"
        )

        # Unsafe redirect targets must be rejected before issuing the next request
        unsafe_redirects = [
            "file:///etc/passwd",
            "http://127.0.0.1/internal/.zattrs",
            "http://vesuvius-challenge-open-data.s3.amazonaws.com/scroll.zarr/.zattrs",
            "https://127.0.0.1/internal/.zattrs",
            "https://169.254.169.254/latest/meta-data",
            "https://internal.corp/secret/.zattrs",
            "https://user:pass@cdn.hf.co/obj",
            "https://cdn.hf.co:8443/obj",
            "https://cdn.hf.co/a/../secret",
            None,
        ]
        for target in unsafe_redirects:
            bad_opener = _RedirectOpener(target)
            with (
                self.subTest(redirect=target),
                patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": ""}),
                patch("socket.getaddrinfo", side_effect=_fake_dns),
                patch(
                    "sprezzatura._volume._build_remote_opener", return_value=bad_opener
                ),
            ):
                with self.assertRaises(ValueError):
                    _volume._open_remote_url(start_url)
                self.assertEqual(bad_opener.calls, [start_url])

        # Redirect loop exceeding 5 hops must fail
        loop_opener = _RedirectOpener("https://cdn.hf.co/next")
        with (
            patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": ""}),
            patch("socket.getaddrinfo", side_effect=_fake_dns),
            patch("sprezzatura._volume._build_remote_opener", return_value=loop_opener),
        ):
            with self.assertRaisesRegex(ValueError, "redirect limit exceeded"):
                _volume._open_remote_url(start_url)
            self.assertEqual(len(loop_opener.calls), 6)

        # Valid bounded HTTPS redirect (including signed query on redirect target) succeeds
        valid_calls: list[str] = []

        class _ValidRedirectOpener:
            def open(self, url: str, timeout: float = 30.0):
                valid_calls.append(url)
                if len(valid_calls) == 1:
                    raise _redirect_err(url, "https://cdn.hf.co/objects/zattrs?sig=abc")
                return _FakeResp(b'{"multiscales": []}')

        with (
            patch.dict(os.environ, {"WF_TEST_ALLOW_LOOPBACK_HTTP": ""}),
            patch("socket.getaddrinfo", side_effect=_fake_dns),
            patch(
                "sprezzatura._volume._build_remote_opener",
                return_value=_ValidRedirectOpener(),
            ),
        ):
            with _volume._open_remote_url(start_url) as resp:
                self.assertEqual(resp.read(), b'{"multiscales": []}')
            self.assertEqual(
                valid_calls,
                [start_url, "https://cdn.hf.co/objects/zattrs?sig=abc"],
            )


if __name__ == "__main__":
    unittest.main()
