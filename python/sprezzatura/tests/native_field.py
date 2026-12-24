"""Compare the installed field SDK with an independent dense solve."""

import hashlib
import json
import math
import os
import subprocess
import sys
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Constraints, constraints_anchored, dense_field_solution, host
from scipy.sparse import csr_matrix
from sprezzatura import EngineError
from sprezzatura.field import FieldCells, error_text, library_digest, solve_field
from sprezzatura.restrict import StencilConstraints

LIBRARY = Path(os.environ["WF_SOLVER_LIBRARY"]).resolve(strict=True)


class Field(unittest.TestCase):
    def test_field_signature(self):
        from typing import get_args, get_type_hints

        from numpy.typing import ArrayLike, NDArray
        from sprezzatura.field import FieldInfo
        from sprezzatura.restrict import QuadraticConstraints

        hints = get_type_hints(
            solve_field,
            localns={
                "Operand": ArrayLike | torch.Tensor,
                "TorchDevice": torch.device,
                "QuadraticConstraints": QuadraticConstraints,
                "StencilConstraints": StencilConstraints,
                "NDArray": NDArray,
                "np": np,
            },
        )
        self.assertIs(get_args(hints["return"])[1], FieldInfo)
        self.assertEqual(hints["field_atol"], float | None)

    def setUp(self):
        self.shape = (2, 3, 4)
        self.n = math.prod(self.shape)
        indices = np.arange(self.n, dtype=np.float64).reshape(self.shape)
        self.weights = (indices + 1) / 7
        self.target = np.stack(
            [indices / 9, (3 - indices) / 8, indices % 5 - 1.5], axis=-1
        )
        self.spacing = (2.5, 0.125, 4.75)

    def test_incomplete_terms(self):
        from sprezzatura.relations import solve_with_relations
        from sprezzatura.schwarz import solve_schwarz

        for solve in (solve_field, solve_with_relations, solve_schwarz):
            options = {"chunk": 32, "halo": 4} if solve is solve_schwarz else {}
            with self.assertRaisesRegex(ValueError, "pairs"):
                solve(self.target, self.weights, lam=5, **options)
            for lam in (0, 5):
                for shape in ((0,), (0, 2)):
                    for dtype in (float, bool):
                        with self.assertRaisesRegex(ValueError, "integer indices"):
                            solve(
                                self.target,
                                self.weights,
                                pairs=np.empty(shape, dtype),
                                lam=lam,
                                **options,
                            )
                    for pairs in ([], np.empty(shape, np.int64)):
                        field, _ = solve(
                            np.zeros_like(self.target),
                            self.weights,
                            pairs=pairs,
                            lam=lam,
                            **options,
                        )
                        np.testing.assert_array_equal(field, 0)
        for solve in (solve_field, solve_with_relations):
            for partial in ({"reference": self.weights}, {"reference_weight": 0}):
                with self.assertRaisesRegex(ValueError, "reference"):
                    solve(self.target, self.weights, **partial)

    def test_grid_optimization_and_geometric_cycle(self):
        shape = (23, 31, 53)
        z, y, x = np.indices(shape, dtype=np.float64)
        weights = 0.2 + (x + 2 * y + z) % 7
        target = np.stack((1 + x / 100, y / 100, z / 100), axis=-1)
        fixed = np.full(shape, np.nan)
        fixed.flat[0] = 3
        args = (target, weights)
        with patch.dict(os.environ, WF_FIELD_THREADS="1"):
            expected, reference = solve_field(*args, fixed=fixed, maxiter=17)
        self.assertFalse(reference["converged"])
        with patch.dict(os.environ, WF_FIELD_THREADS="3"):
            actual, result = solve_field(
                *args, fixed=fixed, maxiter=17, preconditioner="auto"
            )
        self.assertEqual(result["preconditioner_metadata"]["kind"], "jacobi")
        np.testing.assert_array_equal(expected, actual)
        self.assertEqual(result["residual_norm"], reference["residual_norm"])
        small = target[:9, :11, :13]
        unit = np.ones(small.shape[:-1])
        a, auto = solve_field(small, unit, preconditioner="auto", rtol=1e-10)
        self.assertTrue(auto["converged"])
        self.assertEqual(auto["iterations"], 1)
        b, geometric = solve_field(small, unit, preconditioner="geometric", rtol=1e-10)
        self.assertTrue(geometric["converged"])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)

    def compare(self, **settings):
        settings.setdefault("dtype", "float64")
        settings.setdefault("rtol", 1e-12)
        args = (self.target, self.weights, self.spacing)
        fixed = settings.get("fixed")
        constraints = settings.get("constraints")
        penalty = np.broadcast_to(
            np.asarray(host(settings.get("reference_weight", 0.0)), float),
            self.shape,
        )
        dense_settings = {
            key: settings[key]
            for key in (
                "pairs",
                "lam",
                "fixed",
                "reference",
                "reference_weight",
                "constraints",
            )
            if key in settings
        }
        has_fixed = fixed is not None and np.isfinite(host(fixed)).any()
        if (
            not has_fixed
            and not np.any(penalty)
            and not constraints_anchored(constraints)
        ):
            implicit = np.full(self.shape, np.nan)
            implicit.flat[0] = 0.0
            dense_settings["fixed"] = implicit
        expected, scale, *_ = dense_field_solution(*args, **dense_settings)
        field, info = solve_field(*args, **settings)
        self.assertEqual(field.dtype, np.dtype(np.float64))
        self.assertEqual(field.shape, self.shape)
        tolerance = 1e-10 if settings["dtype"] == "float64" else 2e-4
        self.assertEqual(
            info["reason"], "converged" if info["converged"] else "maxiter"
        )
        self.assertEqual(info["convergence_criterion"], "residual")
        fixed_values = (
            None if fixed is None else int(np.count_nonzero(np.isfinite(host(fixed))))
        )
        if fixed_values:
            expected_gauge = {"kind": "fixed", "count": fixed_values}
        elif np.any(penalty):
            expected_gauge = (
                {
                    "kind": "reference",
                    "weighting": "nodal",
                    "count": int(np.count_nonzero(penalty)),
                }
                if np.ndim(settings.get("reference_weight", 0.0))
                else {
                    "kind": "reference",
                    "weight": float(settings.get("reference_weight", 0.0)),
                }
            )
        elif constraints_anchored(constraints):
            expected_gauge = {"kind": "constraints"}
        else:
            expected_gauge = {"kind": "zero", "flat_index": 0, "value": 0.0}
        self.assertEqual(info["gauge"], expected_gauge)
        if info["converged"]:
            self.assertEqual(info["reason"], "converged")
            self.assertLessEqual(info["relative_residual"], settings["rtol"])
        else:
            self.assertEqual(info["reason"], "maxiter")
            self.assertGreater(info["relative_residual"], settings["rtol"])
        self.assertEqual(info["dtype"], settings["dtype"])
        self.assertEqual(info["backend"], "native")
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["kernel"], "native-cpu-v1")
        self.assertEqual(
            info["library_sha256"], library_digest("cpu", dtype=settings["dtype"])
        )
        self.assertGreaterEqual(info["elapsed_s"], 0.0)
        self.assertLessEqual(info["iterations"], settings.get("maxiter", 4000))
        self.assertTrue(
            math.isclose(info["residual_scale"], scale, rel_tol=1e-10, abs_tol=1e-12)
        )
        self.assertEqual(
            info["relative_residual"], info["residual_norm"] / info["residual_scale"]
        )
        if info["converged"]:
            np.testing.assert_allclose(field, expected, rtol=tolerance, atol=tolerance)
            self.assertLessEqual(info["relative_residual"], settings["rtol"])
        else:
            self.assertGreater(info["relative_residual"], settings["rtol"])
        json.dumps(info, allow_nan=False)
        return field, info

    def test_mixed_system_against_dense_normal_equations(self):
        fixed = np.full(self.shape, np.nan)
        fixed.flat[[1, 9]] = [np.nextafter(-1.0, -2.0), 2.75]
        initial = self.weights[::-1].copy()
        reference = np.sin(self.weights)
        penalty = np.where(self.weights < 1.5, 0.25, 0.0)
        pairs = np.array([[0, 23], [9, 2], [9, 2], [12, 12]], dtype=np.int32)
        # A repeated endpoint, an empty row in a nonempty group, a singleton
        # and a zero-weight observation must all keep their original meanings.
        matrix = np.zeros((7, self.n))
        matrix[0, [1, 4]] = [0.75, 0.25]
        matrix[1, [4, 9]] = [0.5, 0.5]
        matrix[3, [3, 7]] = [1, -1]
        matrix[4:, 11] = [3, 7, 0.5]
        weights = np.array([2, 1, 5, 4, 1, 0, 3], dtype=np.float64)
        targets = np.array([0, -1, 3, 2, 10, -5, 4], dtype=np.float64)
        rows = Constraints(
            csr_matrix(matrix), weights, targets, [19, 19, 19, -1, 42, 19, -1]
        )
        originals = [v.copy() for v in (fixed, initial, reference, penalty, pairs)]
        field, info = self.compare(
            pairs=pairs,
            lam=0.375,
            fixed=fixed,
            reference=reference,
            reference_weight=penalty,
            initial=initial,
            constraints=rows,
        )
        self.assertTrue(info["converged"])
        self.assertEqual(info["gauge"], {"kind": "fixed", "count": 2})
        anchors = np.isfinite(fixed)
        np.testing.assert_array_equal(field[anchors], fixed[anchors])
        for before, after in zip(
            originals, (fixed, initial, reference, penalty, pairs), strict=True
        ):
            np.testing.assert_array_equal(before, after)

        # Independent dense assembly. Eliminate group means and fixed columns
        # explicitly, then use LAPACK instead of iterating.
        normal = np.diag(penalty.ravel())
        rhs = (penalty * reference).ravel()
        unit = np.eye(self.n)
        for u in range(self.n):
            coord = np.unravel_index(u, self.shape)
            for axis in range(3):
                if coord[axis] + 1 >= self.shape[axis]:
                    continue
                v = u + math.prod(self.shape[axis + 1 :])
                d = unit[v] - unit[u]
                weight = (self.weights.flat[u] + self.weights.flat[v]) / 2
                g = self.target[..., 2 - axis]
                step = (g.flat[u] + g.flat[v]) * self.spacing[2 - axis] / 2
                normal += weight * np.outer(d, d)
                rhs += weight * step * d
        for p, q in pairs:
            normal += 0.375 * np.outer(unit[p] - unit[q], unit[p] - unit[q])
        center = np.diag(weights)
        for group in ([0, 1, 2, 5], [4]):
            mass = weights[group]
            center[np.ix_(group, group)] -= np.outer(mass, mass) / mass.sum()
        normal += matrix.T @ center @ matrix
        rhs += matrix.T @ center @ targets
        free = ~anchors.ravel()
        reduced = normal[np.ix_(free, free)]
        rhs = (rhs - normal @ np.nan_to_num(fixed.ravel()))[free]
        np.testing.assert_allclose(
            field.ravel()[free], np.linalg.solve(reduced, rhs), rtol=1e-10, atol=1e-10
        )
        self.assertAlmostEqual(info["residual_scale"], np.linalg.norm(rhs), places=11)

        single, receipt = solve_field(
            self.target,
            self.weights,
            self.spacing,
            pairs=pairs,
            lam=0.375,
            fixed=fixed,
            reference=reference,
            reference_weight=penalty,
            initial=initial,
            constraints=rows,
            dtype="float32",
            rtol=1e-5,
        )
        self.assertTrue(receipt["converged"])
        self.assertEqual(receipt["dtype"], "float32")
        np.testing.assert_array_equal(single[anchors], fixed[anchors])
        solve_values = single.ravel()[free]
        np.testing.assert_array_equal(solve_values, solve_values.astype(np.float32))
        np.testing.assert_allclose(
            solve_values, np.linalg.solve(reduced, rhs), rtol=1e-4, atol=1e-4
        )
        self.assertAlmostEqual(
            receipt["residual_norm"],
            np.linalg.norm(rhs - reduced @ solve_values),
            places=11,
        )

    def test_fp32_fresh_residual_and_repeatability(self):
        settings = {"dtype": "float32", "rtol": 1e-5, "maxiter": 200}
        args = (self.target, self.weights, self.spacing)
        implicit = np.full(self.shape, np.nan)
        implicit.flat[0] = 0.0
        expected, *_ = dense_field_solution(*args, fixed=implicit)
        actual, receipt = solve_field(*args, **settings)
        self.assertTrue(receipt["converged"])
        self.assertEqual(receipt["kernel"], "native-cpu-v1")
        self.assertEqual(receipt["dtype"], "float32")
        self.assertEqual(
            receipt["library_sha256"], library_digest("cpu", dtype="float32")
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
        again, same = solve_field(*args, **settings)
        np.testing.assert_array_equal(again, actual)
        for key in ("iterations", "residual_norm", "reason"):
            self.assertEqual(same[key], receipt[key])

        shape = (1, 1, 2)
        target = np.zeros((*shape, 3))
        target[..., 0] = 1
        fixed = np.array([[[1 + 2.0**-28, np.nan]]])
        field, report = solve_field(
            target, np.ones(shape), fixed=fixed, dtype="float32", rtol=1e-12, maxiter=3
        )
        np.testing.assert_array_equal(field, [[[fixed.flat[0], 2]]])
        self.assertEqual(report["iterations"], 3)
        self.assertEqual(report["reason"], "maxiter")
        self.assertEqual(report["residual_norm"], 2.0**-28)

    def test_fp32_requires_representable_operator_and_matching_library(self):
        args = (self.target, self.weights, self.spacing)
        with self.assertRaisesRegex(ValueError, "dtype"):
            library_digest("cpu", dtype="float16")
        with (
            patch("sprezzatura.field._load", return_value=object()),
            self.assertRaisesRegex(EngineError, "lacks float32"),
        ):
            solve_field(*args, dtype="float32")
        for value in (1e40, 1e-42, 1e-50):
            with self.subTest(value=value), self.assertRaisesRegex(EngineError, "FP32"):
                solve_field(*args, dtype="float32", initial=np.full(self.shape, value))
        matrix = np.zeros((1, self.n))
        matrix[0, :2] = [1, -1 + 2.0**-30]
        lost = Constraints(matrix)
        with self.assertRaisesRegex(EngineError, "FP32 constraint gauge"):
            solve_field(*args, dtype="float32", constraints=lost)

    def test_gauges_and_group_offsets(self):
        matrix = np.eye(self.n)[[3, 4, 11]]
        unequal = matrix.copy()
        unequal[2] *= 2
        grouped = Constraints(matrix, [1, 2, 2], [-1, 3, 4], [9, 9, 9])
        absolute_group = Constraints(unequal, [1, 2, 2], [-1, 3, 4], [9, 9, 9])
        plain = Constraints(matrix, [0, 1, 2], [2, 3, 4])
        nodal = np.zeros(self.shape)
        nodal.flat[5] = 4
        for expected, settings in (
            ("zero", {}),
            ("zero", {"constraints": grouped}),
            ("zero", {"constraints": Constraints(np.empty((0, self.n)))}),
            (
                "zero",
                {"reference": self.weights, "reference_weight": nodal * 0, "pairs": []},
            ),
            ("constraints", {"constraints": absolute_group}),
            ("constraints", {"constraints": plain}),
            ("reference", {"reference": self.weights, "reference_weight": 2.0}),
            (
                "reference",
                {
                    "reference": self.weights,
                    "reference_weight": nodal,
                    "constraints": plain,
                },
            ),
        ):
            with self.subTest(gauge=expected):
                field, info = self.compare(**settings)
                self.assertTrue(info["converged"])
                self.assertEqual(info["gauge"]["kind"], expected)
                if expected == "zero":
                    self.assertEqual(field.flat[0], 0)

    def test_stencil_repeated_slots_and_empty_group_member(self):
        stencil = StencilConstraints(
            [[0, 0, 1], [3, 7, 1], [1, 1, 1], [4, 8, 9]],
            [[0.25, 0.5, 0.25], [1, 0, 0], [0, 0, 0], [1, -1, 0]],
            self.shape,
            weights=[2, 5, 3, 1],
            targets=[6, 3, 2, -2],
            groups=[19, 19, 19, -1],
        )
        matrix = np.zeros((4, self.n))
        matrix[0, :2] = 0.75, 0.25
        matrix[1, 3] = 1
        matrix[3, [4, 8]] = 1, -1
        rows = Constraints(matrix, [2, 5, 3, 1], [6, 3, 2, -2], [19, 19, 19, -1])
        expected, _ = self.compare(constraints=rows)
        field, info = solve_field(
            self.target,
            self.weights,
            self.spacing,
            constraints=stencil,
            rtol=1e-12,
        )
        self.assertTrue(info["converged"])
        self.assertEqual(info["gauge"], {"kind": "constraints"})
        np.testing.assert_allclose(field, expected, rtol=1e-11, atol=1e-11)

    def test_initial_budget_and_readonly_inputs(self):
        fixed = np.full(self.shape, np.nan)
        fixed.flags.writeable = False
        initial = self.weights * 2
        initial.flags.writeable = False
        self.weights = self.weights[..., ::-1].copy(order="F")
        self.weights.flags.writeable = False
        self.target = self.target.copy(order="F")
        field, info = self.compare(
            fixed=fixed,
            initial=initial,
            maxiter=np.int64(0),
        )
        self.assertFalse(info["converged"])
        self.assertEqual(info["iterations"], 0)
        self.assertEqual(info["reason"], "maxiter")
        self.assertTrue(np.isnan(fixed).all())
        np.testing.assert_array_equal(field.ravel()[1:], initial.ravel()[1:])
        self.assertEqual(field.flat[0], 0)
        self.assertFalse(np.shares_memory(field, initial))
        _, info = self.compare(maxiter=2)
        self.assertFalse(info["converged"])
        self.assertEqual(info["iterations"], 2)
        field, info = self.compare(fixed=initial, maxiter=0)
        self.assertTrue(info["converged"])
        self.assertEqual(info["residual_scale"], 1)
        np.testing.assert_array_equal(field, initial)

    def test_exact_initial_and_tensors(self):
        self.shape = (1, 1, 4)
        self.weights = torch.ones(self.shape, dtype=torch.float64)
        self.target = torch.tensor([2.0, 1, 3]).expand(*self.shape, 3).requires_grad_()
        self.spacing = (0.5, 1, 1)
        initial = torch.arange(4).reshape(self.shape)
        field, info = self.compare(
            initial=initial,
            device=torch.device("cpu"),
            maxiter=0,
        )
        self.assertTrue(info["converged"])
        np.testing.assert_array_equal(field, initial.numpy())

    def test_explicit_library_and_device(self):
        self.assertEqual(
            library_digest("cpu"), hashlib.sha256(LIBRARY.read_bytes()).hexdigest()
        )
        for path in ("", str(LIBRARY.parent), str(LIBRARY) + ".missing", __file__):
            with (
                self.subTest(path=path),
                patch.dict(os.environ, WF_SOLVER_LIBRARY=path),
                self.assertRaises(EngineError),
            ):
                solve_field(self.target, self.weights)
        for path in ("", str(LIBRARY)):
            with self.subTest(cuda=path), patch.dict(os.environ, WF_CUDA_LIBRARY=path):
                with self.assertRaises(EngineError):
                    solve_field(self.target, self.weights, device="cuda")
                with self.assertRaises(EngineError):
                    library_digest("cuda:0")

    def test_cells_need_cuda_and_errors_keep_their_full_text(self):
        # SDK-106: cells are a CUDA description; the CPU path refuses them before loading.
        cells = FieldCells([0], [[1.0] * 8], [0], [0])
        with self.assertRaises(ValueError):
            solve_field(self.target, self.weights, cells=cells)
        import ctypes

        lib = ctypes.CDLL(str(LIBRARY))
        short = ctypes.create_string_buffer(b"x" * 10, 256)
        self.assertEqual(error_text(lib, short), "x" * 10)

    def test_pre_admission_digest_does_not_load_or_probe_cuda(self):
        # Read ordinary file bytes to ensure this path never calls dlopen.
        with (
            patch.dict(os.environ, WF_CUDA_LIBRARY=__file__),
            patch("ctypes.CDLL", side_effect=AssertionError("loader called")),
        ):
            self.assertEqual(
                library_digest("cuda:3", probe=False),
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            )
        with self.assertRaises(ValueError):
            library_digest("cpu", probe=None)

    def test_lightweight_import_and_digest(self):
        # Even in the science environment, importing the SDK and probing the
        # shared object must work with third-party packages absent.
        root = Path(sys.modules["sprezzatura"].__file__).resolve().parent.parent
        code = f"""
import sys
sys.path.insert(0, {str(root)!r})
from sprezzatura.field import library_digest
assert library_digest("cpu") == {library_digest("cpu")!r}
assert not {{"numpy", "scipy", "torch"}}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, "-IS", "-c", code], check=True)

    def test_nested_values_preserve_anchors_and_reject_unsupported_scalars(self):
        target = np.zeros((1, 1, 2, 3))
        target[..., 0] = 2
        weights = np.ones((1, 1, 2))
        for value in (
            Decimal(2**53 + 1),
            Fraction(2**53 + 1),
            Decimal("1e-500"),
            Decimal(1),
            Fraction(1, 2),
            2**53 + 1,
            np.uint64(2**53 + 1),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "fixed"):
                solve_field(target, weights, fixed=[[[value, np.nan]]])
        with self.assertRaisesRegex(ValueError, "reference_weight"):
            solve_field(
                target,
                weights,
                reference=weights,
                reference_weight=[[[Decimal("1e-500"), 0]]],
            )
        free = np.longdouble("nan")
        field, info = solve_field(target, weights, fixed=[[[np.int64(7), free]]])
        self.assertEqual(info["gauge"], {"kind": "fixed", "count": 1})
        np.testing.assert_array_equal(field, [[[7.0, 9.0]]])
        with self.assertRaisesRegex(ValueError, "initial"):
            solve_field(target, weights, initial=[[[7, free]]])

    def test_cpu_field_error_bound(self):
        shape = (1, 1, 7)
        target = np.zeros((*shape, 3))
        target[..., 0] = 1.0
        exact = np.arange(7.0).reshape(shape)
        group = Constraints(np.eye(7)[[0, 3, 5]], [2, 3, 1], [7, 10, 12], [4, 4, 4])
        for options in (
            {},
            {"preconditioner": "spectral"},
            {"preconditioner": "amg"},
            {"reference": exact, "reference_weight": 1.5},
            {"constraints": group},
            {"fixed": exact},
        ):
            with self.subTest(options=options):
                field, info = solve_field(
                    target, np.ones(shape), field_atol=1e-8, rtol=1e-12, **options
                )
                self.assertTrue(info["converged"])
                self.assertEqual(
                    info["convergence_criterion"], "residual_and_field_error_bound"
                )
                self.assertGreaterEqual(
                    info["field_error_bound"], np.max(np.abs(field - exact))
                )
                self.assertLessEqual(info["field_error_bound"], 1e-8)
                self.assertEqual(info["max_anchor_error"], 0)
                json.dumps(info, allow_nan=False)

    def test_cpu_certificate_detects_cancellation_at_large_anchor(self):
        target = np.zeros((1, 1, 2, 3))
        target[..., 0] = 1.0
        _, info = solve_field(
            target, np.ones((1, 1, 2)), fixed=[[[1e16, np.nan]]], field_atol=0.01
        )
        self.assertEqual(info["residual_norm"], 0.0)
        self.assertEqual(info["field_residual_norm"], 1.0)
        self.assertGreaterEqual(info["field_error_bound"], 1.0)
        self.assertFalse(info["converged"])
        self.assertEqual(info["reason"], "field_accuracy")

    def test_invalid_inputs_before_native_call(self):
        settings = {"target_xyz": self.target, "weights": self.weights}
        malformed = SimpleNamespace(
            matrix=csr_matrix([[1.0] * self.n]), weights=[1], targets=[0], groups=[-1]
        )
        malformed.matrix.indptr[-1] += 1
        repeated = Constraints(np.ones((1, self.n)))
        repeated.matrix.indices[1] = repeated.matrix.indices[0]
        ambiguous = np.zeros((1, self.n))
        ambiguous[0, :2] = [1, np.nextafter(-1.0, 0)]
        for bad in (
            {"dtype": "float32", "preconditioner": "amg"},
            {"dtype": "float32", "preconditioner": "spectral"},
            {"dtype": "float32", "field_atol": 1e-4},
            {"dtype": "complex128"},
            {"preconditioner": "amg", "device": "cuda:0"},
            {"preconditioner": "spectral", "device": "cuda"},
            {"preconditioner": "unsupported"},
            {"kernel": "fused"},
            {"return_tensor": True},
            {"prepared": object()},
            {"field_atol": 0},
            {"field_atol": -1.0},
            {"field_atol": 1.0, "device": "cuda:0"},
            {"field_atol": math.nan},
            {"field_atol": True},
            {"rtol": 0},
            {"rtol": math.inf},
            {"maxiter": False},
            {"maxiter": -1},
            {"maxiter": 1.5},
            {"maxiter": 2**64},
            {"device": "mps"},
            {"device": "cuda:-1"},
            {"device": "cuda:01"},
            {"device": "cuda:2147483648"},
            {"target_xyz": self.target[0]},
            {"target_xyz": self.target[:0]},
            {"target_xyz": self.target * np.nan},
            {"target_xyz": self.target + 1j},
            {"weights": np.ones((3, 2, 4))},
            {"weights": -self.weights},
            {"weights": self.weights * np.inf},
            {"spacing_xyz": [1, 2, 0]},
            {"spacing_xyz": [1, 1]},
            {"fixed": self.weights * np.inf},
            {"fixed": np.full(self.shape, 2**53 + 1, dtype=np.int64)},
            {"initial": self.weights * np.nan},
            {"initial": self.weights[0]},
            {"reference_weight": 1},
            {"reference_weight": self.weights[0]},
            {"reference_weight": -1},
            {"reference": self.weights * np.nan},
            {"lam": -1},
            {"pairs": [[1, 2.0]]},
            {"pairs": [[-1, 1]]},
            {"pairs": [[1, self.n]]},
            {"pairs": [[1, 2, 3]]},
            {"pairs": np.array([[1, 2**64 - 1]], dtype=np.uint64)},
            {"constraints": object()},
            {"constraints": malformed},
            {"constraints": repeated},
            {"constraints": Constraints([[1.0]])},
            {"constraints": Constraints(ambiguous)},
            {"constraints": StencilConstraints([[0]], [[1]], (3, 2, 4))},
        ):
            with self.subTest(option=next(iter(bad))), self.assertRaises(ValueError):
                solve_field(**(settings | bad))


if __name__ == "__main__":
    unittest.main()
