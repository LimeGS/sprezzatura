"""Independent checks of the native profiled objective, budget and certificates."""

import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Constraints as Rows
from oracle import dense_field_operator
from sprezzatura import EngineError
from sprezzatura.relations import robust_weights, solve_with_relations


def solve(weights, target=None, **options):
    if target is None:
        target = np.zeros((*weights.shape, 3))
    result, info = solve_with_relations(target, weights, dtype="float64", **options)
    json.dumps(info, allow_nan=False)
    assert info["backend"] == "native"
    return result, info


class NativeRelations(unittest.TestCase):
    def test_robust_weights_without_a_solve(self):
        # SDK-107: the profiled weights at a field equal the solver's final factors.
        shape = (1, 1, 5)
        rows = Rows(np.eye(5), weights=10, groups=[0] * 5)
        x, info = solve(
            np.ones(shape),
            fixed=np.array([0, 0, np.nan, 0, 10.0]).reshape(shape),
            constraints=rows,
            robust_delta=1,
            outer_iterations=100,
            rtol=1e-10,
        )
        effective, factors = robust_weights(x, rows, 1)
        np.testing.assert_allclose(factors, info["robust_factors"], rtol=1e-6)
        np.testing.assert_allclose(effective, 10 * factors, rtol=1e-12)
        # Absolute rows: the factor is delta over the residual beyond delta.
        absolute = Rows(np.eye(5), weights=10, groups=[-1] * 5)
        _, factors = robust_weights(
            np.array([0, 0, 0, 0, 10.0]).reshape(shape), absolute, 1
        )
        np.testing.assert_array_equal(factors, [1, 1, 1, 1, 0.1])
        with self.assertRaises(ValueError):
            robust_weights(x, rows, 1, center_weights=[1, 1])
        with self.assertRaises(ValueError):
            robust_weights(x, rows, 0)

    def test_grouped_huber_solves_the_profiled_derivative(self):
        shape = (1, 1, 5)
        pins = np.array([0, 0, np.nan, 0, 10.0]).reshape(shape)
        rows = Rows(np.eye(5), weights=10, groups=[0] * 5)
        x, info = solve(
            np.ones(shape),
            fixed=pins,
            constraints=rows,
            robust_delta=1,
            outer_iterations=100,
            field_atol=1e-8,
            rtol=1e-10,
        )
        self.assertTrue(info["converged"])
        self.assertEqual(info["gauge"], {"kind": "fixed", "count": 4})
        self.assertGreater(len(info["outer_history"]), 1)
        self.assertEqual(info["outer_iterations"], len(info["outer_history"]))
        self.assertEqual(info["inner_iterations"], info["iterations"])
        self.assertEqual(info["iterations_unit"], "last_inner_solve")
        counts = [step["inner_iterations"] for step in info["outer_history"]]
        self.assertEqual(counts, [1] * info["outer_iterations"])
        self.assertEqual(sum(counts), info["total_inner_iterations"])
        self.assertIsNone(info["outer_history"][0]["stationary_relative_residual"])
        self.assertEqual(info["robust_factors"][:4], [1] * 4)
        self.assertLess(info["robust_factors"][4], 0.11)
        # Center c and free node u satisfy 4c-u=1 and 12u-10c=0.
        u = Fraction(x.flat[2])
        self.assertLessEqual(
            abs(u - Fraction(5, 19)), Fraction(info["field_error_bound"])
        )
        derivative = abs(12 * u - 10 * (1 + u) / 4)
        self.assertLessEqual(derivative, Fraction(info["field_residual_upper"]))
        self.assertLessEqual(info["field_error_bound"], info["field_atol"])

    def test_fixed_weighted_groups_zero_mass_and_singletons(self):
        shape = (1, 2, 3)
        pins = np.array([0.0, 1.0, 100.0, -5.0, 8.0, 9.0]).reshape(shape)
        rows = Rows(
            np.eye(6),
            targets=[0, 0, 0, 0, 0, 2],
            weights=[3, 2, 1, 0, 1, 2],
            groups=[4, 4, 4, 4, 9, -1],
        )
        x, info = solve(
            np.ones(shape),
            fixed=pins,
            constraints=rows,
            robust_delta=2,
            field_atol=1e-9,
        )
        self.assertTrue(info["converged"])
        self.assertEqual(info["field_error_bound"], 0)
        np.testing.assert_array_equal(x, pins)
        # Inliers of weights 3 and 2 and one saturated score give c=4/5.
        np.testing.assert_allclose(
            info["robust_factors"], [1, 1, 2 / 99.2, 2 / 5.8, 1, 2 / 7]
        )

    def test_stationarity_requires_the_actual_score_and_reports_budget(self):
        shape = (1, 1, 2)
        delta, eps = 1e-5, 1e-9
        targets = np.array([0.0, 0.0, 0.0, 1.0])
        rows = Rows([[0.0, 1.0]] * 4, targets=targets)
        for budget in [2, 100]:
            x, info = solve(
                np.full(shape, eps),
                fixed=np.array([0, np.nan]).reshape(shape),
                constraints=rows,
                robust_delta=delta,
                rtol=1e-12,
                outer_iterations=budget,
            )
            value = x.flat[1]
            expected = abs(eps * value + np.clip(value - targets, -delta, delta).sum())
            self.assertAlmostEqual(info["residual_norm"], expected, delta=2e-20)
            self.assertTrue(info["inner_converged"])
            if budget == 2:
                self.assertFalse(info["converged"])
                self.assertEqual(info["reason"], "outer_iteration_limit")
            else:
                self.assertTrue(info["converged"])
                self.assertAlmostEqual(value, delta / (3 + eps), delta=1e-12)

    def test_hinge_mask_and_persistent_anchors(self):
        weights = np.ones((1, 1, 2))
        cases = [
            ({}, [-1, 1], 2, [0, 1]),
            (
                {"reference": np.zeros_like(weights), "reference_weight": [[[1, 0]]]},
                [0, 1],
                2,
                [2 / 3, 4 / 3],
            ),
            ({"constraints": Rows([[0, 1]], targets=2)}, [1, 0], 3, [8 / 3, 7 / 3]),
        ]
        for options, row, target, exact in cases:
            with self.subTest(solution=exact):
                x, info = solve(
                    weights,
                    separation=Rows([row], targets=target),
                    **options,
                    field_atol=1e-8,
                    rtol=1e-10,
                )
                self.assertTrue(info["converged"])
                self.assertEqual(info["separation_violations"], 1)
                np.testing.assert_allclose(
                    x.ravel(), exact, rtol=0, atol=info["field_error_bound"] + 1e-14
                )
        hinge = Rows([[1, 0]], targets=1)
        x, info = solve(weights, separation=hinge, rtol=1e-12)
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(x, 1, atol=1e-12)
        self.assertEqual(info["gauge"]["kind"], "constraints")
        with self.assertRaisesRegex(EngineError, "absolute Huber or hinge"):
            solve(weights, separation=hinge, field_atol=1e-6)

    def test_combined_objective_matches_reference_and_keeps_inputs(self):
        rng = np.random.default_rng(80912)
        shape = (2, 3, 4)
        target = rng.normal(size=(*shape, 3))
        weights = rng.uniform(0.4, 1.5, shape)
        fixed = np.full(shape, np.nan)
        fixed.flat[3] = 0.45
        rows = Rows(
            np.eye(weights.size)[[1, 3, 4, 5, 6, 9, 10, 11, 12]],
            weights=[1, 2, 3, 0, 1, 3, 1, 4, 0.5],
            targets=[0, 1, 8, -2, 0, -5, 1, 3, 10],
            groups=[1, 1, 1, 1, 2, 2, 2, -1, -1],
        )
        hinge = Rows(
            np.eye(weights.size)[[1, 3, 4, 8, 9]],
            weights=[2, 1, 1, 2, 0],
            targets=[1.5, -1, 1, 10, 3],
        )
        kwargs = {
            "fixed": fixed,
            "initial": rng.normal(size=shape),
            "spacing": [0.75, 1.5, 2],
            "constraints": rows,
            "separation": hinge,
            "robust_delta": 0.9,
            "pairs": [[0, 8], [0, 8], [11, 13]],
            "lam": 0.75,
            "reference": rng.normal(size=shape),
            "reference_weight": 0.3,
            "outer_iterations": 100,
            "rtol": 1e-9,
        }
        before = (rows.digest, hinge.digest, kwargs["initial"].copy(), fixed.copy())
        normal, rhs = dense_field_operator(
            target,
            weights,
            kwargs["spacing"],
            pairs=kwargs["pairs"],
            lam=kwargs["lam"],
            reference=kwargs["reference"],
            reference_weight=kwargs["reference_weight"],
        )
        constraint_matrix = rows.matrix.toarray()
        separation_matrix = hinge.matrix.toarray()
        row_weights = np.asarray(rows.weights, dtype=np.float64)
        row_targets = np.asarray(rows.targets, dtype=np.float64)
        row_groups = np.asarray(rows.groups, dtype=np.int64)
        lower_weights = np.asarray(hinge.weights, dtype=np.float64)
        lower_targets = np.asarray(hinge.targets, dtype=np.float64)
        group_ids = [g for g in sorted(set(row_groups.tolist()) - {-1})]
        group_index = {g: i for i, g in enumerate(group_ids)}
        fixed_mask = np.isfinite(fixed).ravel()
        fixed_values = np.nan_to_num(fixed.ravel())
        free = ~fixed_mask
        delta = kwargs["robust_delta"]

        def independent(y):
            field = fixed_values.copy()
            field[free] = y[: int(free.sum())]
            centers = y[int(free.sum()) :]
            residual = constraint_matrix @ field - row_targets
            objective = 0.5 * field @ normal @ field - rhs @ field
            gradient = normal @ field - rhs
            center_gradient = np.zeros(len(group_ids))
            for index, weight in enumerate(row_weights):
                group = int(row_groups[index])
                centered = residual[index] - (
                    centers[group_index[group]] if group >= 0 else 0.0
                )
                if abs(centered) <= delta:
                    objective += 0.5 * weight * centered * centered
                    score = weight * centered
                else:
                    objective += weight * delta * (abs(centered) - 0.5 * delta)
                    score = weight * float(np.clip(centered, -delta, delta))
                gradient += score * constraint_matrix[index]
                if group >= 0:
                    center_gradient[group_index[group]] -= score
            hinge_residual = separation_matrix @ field - lower_targets
            active = hinge_residual < 0
            objective += 0.5 * float(
                np.sum(lower_weights[active] * hinge_residual[active] ** 2)
            )
            gradient += separation_matrix[active].T @ (
                lower_weights[active] * hinge_residual[active]
            )
            return objective, np.r_[gradient[free], center_gradient]

        start = np.r_[np.zeros(int(free.sum())), np.zeros(len(group_ids))]
        optimum = minimize(
            independent,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 5000},
        )
        self.assertTrue(optimum.success, optimum.message)
        expected = fixed_values.copy()
        expected[free] = optimum.x[: int(free.sum())]
        expected = expected.reshape(weights.shape)
        baseline = None
        for policy in ["jacobi", "amg", "spectral"]:
            with self.subTest(policy=policy):
                result, info = solve(weights, target, preconditioner=policy, **kwargs)
                self.assertTrue(info["converged"])
                self.assertEqual(info["preconditioner"], policy)
                self.assertLessEqual(info["relative_residual"], 1e-9)
                self.assertEqual(info["gauge"], {"kind": "fixed", "count": 1})
                self.assertEqual(len(info["robust_factors"]), rows.matrix.shape[0])
                np.testing.assert_allclose(result, expected, atol=5e-6, rtol=5e-6)
                if baseline is None:
                    baseline = (result, info)
                else:
                    np.testing.assert_allclose(
                        result, baseline[0], atol=5e-8, rtol=5e-8
                    )
                    np.testing.assert_allclose(
                        info["robust_factors"], baseline[1]["robust_factors"], atol=1e-7
                    )
                    self.assertAlmostEqual(
                        info["residual_scale"],
                        baseline[1]["residual_scale"],
                        delta=1e-10,
                    )
        self.assertEqual((rows.digest, hinge.digest), before[:2])
        np.testing.assert_array_equal(kwargs["initial"], before[2])
        np.testing.assert_array_equal(fixed, before[3])

    def test_quadratic_only_zero_reference_and_budget(self):
        w = np.ones((1, 1, 2))
        x, info = solve(w)
        np.testing.assert_array_equal(x, 0)
        self.assertTrue(info["converged"])
        self.assertEqual(info["residual_scale"], 1)
        self.assertEqual(info["convergence_criterion"], "residual")
        result, info = solve(w, constraints=Rows([[-1, 1]], targets=2), field_atol=1e-9)
        np.testing.assert_allclose(result, [[[0, 1]]], atol=1e-12)
        self.assertTrue(info["converged"])
        self.assertLessEqual(info["field_error_bound"], info["field_atol"])
        _, info = solve(w, separation=Rows([[-1, 1]], targets=2), maxiter=0)
        self.assertFalse(info["converged"])
        self.assertEqual(info["reason"], "maxiter")
        self.assertFalse(info["inner_converged"])
        self.assertEqual(len(info["outer_history"]), 1)

    def test_too_tight_roundoff_margin_cannot_be_accepted(self):
        _, info = solve(
            np.ones((1, 1, 2)),
            fixed=[[[0, np.nan]]],
            constraints=Rows([[0, 1]], targets=1),
            robust_delta=2,
            rtol=1e-12,
            outer_iterations=2,
            field_atol=1e-24,
        )
        self.assertEqual(info["residual_norm"], 0)
        self.assertGreater(info["field_error_bound"], info["field_atol"])
        self.assertFalse(info["converged"])
        self.assertEqual(info["reason"], "field_accuracy")

    def test_reject_unsupported_or_ambiguous_inputs(self):
        options = [
            {"device": "cuda"},
            {"return_tensor": True},
            {"prepared": object()},
            {"robust_delta": 0},
            {"outer_iterations": True},
            {"field_atol": -0.5},
            {"pairs": [[0, 2]]},
            {"reference_weight": 0.1},
            {"constraints": object()},
            {"separation": Rows([[1, 0]], groups=[0])},
        ]
        for kwargs in options:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                solve(np.ones((1, 1, 2)), **kwargs)
        with self.assertRaisesRegex(ValueError, "float64"):
            solve_with_relations(
                np.zeros((1, 1, 2, 3)), np.ones((1, 1, 2)), dtype="float32"
            )


if __name__ == "__main__":
    unittest.main()
