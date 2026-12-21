"""Check host field decisions against analytic cases and exact rational data."""

import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Constraints, exact_residual_squared, field_residual
from sprezzatura import EngineError, checkpoint
from sprezzatura.energy import Verification, current_residual, finish_core
from sprezzatura.restrict import StencilConstraints


def job_for(values):
    return {
        "current": values,
        "fixed_values": np.full_like(values, np.nan),
        "lo": [0] * 3,
        "owned": tuple(slice(0, n) for n in values.shape),
        "weights": np.ones_like(values),
        "target": np.zeros((*values.shape, 3), np.float64),
        "guard_rows": None,
    }


def finish(job, proposal, rows=None, damp=False, guard=True, shape=None):
    return finish_core(
        job,
        rows,
        proposal,
        job["current"].shape if shape is None else shape,
        [1] * 3,
        guard=guard,
        damp=damp,
        corrected=False,
        observe=True,
    )


class Energy(unittest.TestCase):
    def test_field_receipt_schema_matches_both_criteria(self):
        from typing import get_type_hints

        from sprezzatura.field import FieldInfo, solve_field

        target = np.zeros((1, 1, 7, 3))
        target[..., 0] = 1.0
        weights = np.ones(target.shape[:3])
        _, plain = solve_field(target, weights)
        _, certified = solve_field(target, weights, field_atol=1e-8)
        self.assertEqual(plain.keys(), FieldInfo.__required_keys__)
        self.assertEqual(certified.keys(), get_type_hints(FieldInfo).keys())
        self.assertEqual(certified.keys() - plain.keys(), FieldInfo.__optional_keys__)
        self.assertEqual(certified["field_atol"], 1e-8)
        self.assertLessEqual(certified["field_error_bound"], 1e-8)
        self.assertNotIn("field_error_bound", plain)
        weights[..., 2:4] = 1e-250
        _, unbounded = solve_field(target * 1e100, weights, field_atol=1e-8, maxiter=0)
        self.assertEqual(unbounded.keys(), certified.keys())
        self.assertIsNone(unbounded["field_error_bound"])
        self.assertFalse(unbounded["converged"])

    def test_nominal_residual_matches_grouped_core_and_masks_fixed_equations(self):
        rng = np.random.default_rng(99)
        shape = (2, 3, 4)
        target = rng.standard_normal((*shape, 3)).astype(np.float32)
        weights = 0.2 + rng.random(shape)
        field = rng.standard_normal(shape)
        mask = field > 1
        rows = Constraints(
            np.eye(field.size)[[1, 7, 10, 14]],
            [2, 1.5, 0, 0.7],
            [1, 2, -1, 0],
            [11, 11, 11, -1],
        )
        args = (target, weights, [2, 1, 0.5], rows, field, mask, "cpu")
        result = current_residual(*args)
        np.testing.assert_allclose(
            result, field_residual(*args), atol=1e-13, rtol=1e-13
        )
        self.assertFalse(result[mask].any())
        for device in ("other", None, "cuda", "cuda:0"):
            with self.assertRaisesRegex(ValueError, "device"):
                current_residual(*args[:-1], device)
        with self.assertRaisesRegex(ValueError, "boolean mask"):
            current_residual(*args[:-2], mask[..., :-1], "cpu")

    def test_anchors_and_damped_update_apply_to_owned_nodes_only(self):
        job = job_for(np.zeros((1, 1, 6)))
        job["owned"] = (slice(0, 1), slice(0, 1), slice(1, 5))
        job["fixed_values"].flat[1] = 0.5
        # Only the first interior free node moves. Given the fixed 0.5 at
        # its left and zero at its right, the optimum is 0.25.
        proposal = np.array([[[9.0, 2.0, 0.0, 0.0]]])
        result = finish(job, proposal, damp=True)
        self.assertEqual(result["step"], 0.125)
        self.assertEqual(result["change"], 0.5)
        self.assertEqual(result["guard"]["decision"], "ordinary_codec")
        self.assertLessEqual(-0.125, result["guard"]["change_upper"])
        self.assertLess(result["guard"]["change_upper"], 0)
        np.testing.assert_array_equal(result["core"], [[[0.5, 0.25, 0.0, 0.0]]])
        np.testing.assert_array_equal(
            result["exact_mask"], [[[True, False, False, False]]]
        )
        np.testing.assert_array_equal(result["delta"], result["core"])
        # A disabled guard still restores pins and computes the actual update.
        raw = finish(job, proposal, guard=False)
        self.assertIsNone(raw["guard"])
        self.assertEqual(raw["change"], 2)
        np.testing.assert_array_equal(raw["core"], [[[0.5, 2.0, 0.0, 0.0]]])
        self.assertEqual(proposal.flat[0], 9)

    def test_rounding_can_spoil_an_exact_minimizer(self):
        _, y, x = np.indices((2, 2, 3))
        optimum = np.asarray(x + 2**25 * y, np.float64)
        job = job_for(optimum.copy())
        job["fixed_values"].flat[0] = 0
        job["target"][..., :2] = 1, 2**25
        result = finish(job, optimum)
        self.assertEqual(result["guard"]["decision"], "lossless_proposal")
        self.assertGreater(result["guard"]["normal_change_upper"], 0)
        self.assertEqual(result["guard"]["lossless_change_upper"], 0)
        self.assertTrue(result["exact_mask"].all())
        with tempfile.TemporaryDirectory() as folder:
            writer = checkpoint.Writer(Path(folder) / "field", False, RuntimeError)
            try:
                preview = writer.preview(result["core"], result["exact_mask"])
            finally:
                writer.close()
        np.testing.assert_array_equal(preview, optimum)

    def test_tie_and_indefinite_moves_cannot_pass(self):
        job = job_for(np.zeros((1, 1, 2)))
        job["target"][..., 0] = 1
        result = finish(job, np.array([[[0.0, 2.0]]]))
        self.assertEqual(result["guard"]["decision"], "retained_feasible_core")
        self.assertEqual(result["step"], 0)
        self.assertFalse(result["core"].any())
        job["target"][..., 0] = np.finfo(float).max
        result = finish(job, np.array([[[0.0, 2.0]]]))
        self.assertIsNone(result["guard"]["normal_change_upper"])
        self.assertEqual(result["guard"]["decision"], "retained_feasible_core")
        job["lo"] = [0, 0, 1]
        with self.assertRaisesRegex(EngineError, "missing energy halo"):
            finish(job, np.array([[[0.0, 2.0]]]), shape=(1, 1, 3))

    def test_custom_csr_guard_preserves_group_center_and_empty_row(self):
        job = job_for(np.zeros((1, 1, 2)))
        rows = Constraints([[0, 1], [0, 0]], [2, 2], [1, 0], [9, 9])
        result = finish(job, np.array([[[0.0, 0.5]]]), rows)
        guard = result["guard"]
        self.assertEqual(guard["scope"], "declared_conditional_rows")
        # (x-1)^2 + x^2 decreases from 1 to 1/2.
        self.assertLessEqual(-0.5, guard["change_upper"])
        self.assertLess(guard["change_upper"], -0.49)

    def test_exterior_cancellation_checks_original_slots(self):
        shape = (1, 1, 8)
        job = job_for(np.zeros((1, 1, 4)))
        job["owned"] = (slice(0, 1), slice(0, 1), slice(0, 2))
        stencil = StencilConstraints(
            [[1, 5, 6, 7]], [[1, 2**54, 1, -(2**54)]], shape, weights=100, targets=1
        )
        # The exact exterior sum is one. A folded target can round to one
        # instead of zero, which would accept this higher-energy proposal.
        job["guard_rows"] = stencil
        rows = Constraints([[0, 1, 0, 0]], [100], [1])
        rows._source_rows = np.array([0])
        outside = np.array([5, 6, 7])
        rows._exterior = (np.zeros(3, int), outside, stencil._coeff[0, 1:])
        rows._exterior_values = np.ones(3)
        result = finish(job, np.array([[[0.0, 1.0]]]), rows, shape=shape)
        self.assertEqual(result["guard"]["scope"], "original_rows")
        self.assertEqual(result["guard"]["decision"], "retained_feasible_core")
        outside[0] = 6
        with self.assertRaisesRegex(EngineError, "exterior energy slot"):
            finish(job, np.array([[[0.0, 1.0]]]), rows, shape=shape)

    def test_cropped_norms_enclose_exact_binary_inputs_with_distant_groups(self):
        rng = np.random.default_rng(2026)
        shape = (2, 2, 8)
        stencil = StencilConstraints(
            [[1, 1, 6], [2, 7, 7], [1, 2, 7], [29, 31, 14]],
            [[1.25, -0.25, -1], [1, -0.25, -0.75], [0.75, 0.25, -1], [-1.0, 0.5, 0.5]],
            shape,
            weights=[1.5, 2, 3, 1],
            targets=[0, 1, 0.75, 0.25],
            groups=[8, 8, -1, 8],
        )
        for _ in range(4):
            field = rng.standard_normal(shape)
            fixed = np.full(shape, np.nan)
            fixed.flat[[0, 31]] = field.flat[[0, 31]]
            ref = np.nan_to_num(fixed)
            weights = 0.5 + rng.random(shape)
            target = rng.standard_normal((*shape, 3))
            spacing = (1, 0.25, 0.5)

            def saved(keys, field=field):
                return field.ravel()[keys]

            def reference(keys, ref=ref):
                return ref.ravel()[keys]

            check = Verification(shape, stencil, saved, reference)
            for a, b in ((4, 8), (0, 4)):
                lo, hi = (
                    np.array([0, 0, max(0, a - 1)]),
                    np.array([2, 2, min(8, b + 1)]),
                )
                crop = tuple(slice(x, y) for x, y in zip(lo, hi))
                owned = (slice(0, 2), slice(0, 2), slice(a - lo[2], b - lo[2]))
                check.check(
                    lo,
                    owned,
                    target[crop],
                    weights[crop],
                    spacing,
                    field[crop],
                    fixed[crop],
                    stencil.restrict(lo, hi, saved),
                    stencil.restrict(lo, hi, reference),
                    1e-8,
                )
            exact = exact_residual_squared(
                target, weights, spacing, field, fixed, stencil
            )
            exact_ref = exact_residual_squared(
                target, weights, spacing, ref, fixed, stencil
            )
            state = check.state
            self.assertGreaterEqual(Fraction(state.upper) ** 2, exact)
            self.assertLessEqual(Fraction(state.lower) ** 2, exact_ref)
            self.assertAlmostEqual(state.upper, state.norm, places=10)
            self.assertAlmostEqual(state.lower, state.reference_norm, places=10)
            self.assertEqual(state.anchors, 2)
            self.assertFalse(state.converged)

    def test_inactive_stencil_does_not_require_exterior_reads(self):
        values = np.array([[[0.0, 1.0, 2.0]]])
        job = job_for(values)
        job["target"][..., 0] = 1
        job["fixed_values"].flat[0] = 0
        rows = Constraints([[1, 0, -1]], weights=0)
        stencil = StencilConstraints([[0, 2]], [[1, -1]], values.shape, weights=0)

        def unread(keys):
            self.fail("a zero-weight row requested field values")

        check = Verification(values.shape, stencil, unread, unread)
        check.check(
            job["lo"],
            job["owned"],
            job["target"],
            job["weights"],
            [1] * 3,
            values,
            job["fixed_values"],
            rows,
            rows,
            1e-10,
        )
        self.assertTrue(check.state.converged)
        self.assertEqual(check.state.anchors, 1)
        self.assertLess(check.state.upper, 1e-10)
        self.assertGreater(check.state.lower, 0.99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
