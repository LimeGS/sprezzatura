"""Check host field decisions against Core, analytic cases and exact rational data."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import block_solver
import field_block_verification as verification
import numpy as np
from constraint_templates import StencilConstraints
from field_block_coarse import _current_residual, _exact_residual_squared
from field_constraints import QuadraticConstraints
from field_store import BlockStore
from sprezzatura import EngineError
from sprezzatura.energy import Verification, current_residual, finish_core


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
    def test_nominal_residual_matches_grouped_core_and_masks_fixed_equations(self):
        rng = np.random.default_rng(99)
        shape = (2, 3, 4)
        target = rng.standard_normal((*shape, 3)).astype(np.float32)
        weights = 0.2 + rng.random(shape)
        field = rng.standard_normal(shape)
        mask = field > 1
        rows = QuadraticConstraints(
            np.eye(field.size)[[1, 7, 10, 14]],
            [2, 1.5, 0, 0.7],
            [1, 2, -1, 0],
            [11, 11, 11, -1],
        )
        args = (target, weights, [2, 1, 0.5], rows, field, mask, "cpu")
        result = current_residual(*args)
        np.testing.assert_allclose(
            result, _current_residual(*args), atol=1e-13, rtol=1e-13
        )
        self.assertFalse(result[mask].any())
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
        np.testing.assert_array_equal(
            BlockStore.preview_core(result["core"], result["exact_mask"]), optimum
        )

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
        rows = QuadraticConstraints([[0, 1], [0, 0]], [2, 2], [1, 0], [9, 9])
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
        rows = QuadraticConstraints([[0, 1, 0, 0]], [100], [1])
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
            exact = _exact_residual_squared(
                target, weights, spacing, field, fixed, stencil
            )
            exact_ref = _exact_residual_squared(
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
        rows = QuadraticConstraints([[1, 0, -1]], weights=0)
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

    def test_native_block_pipeline_bypasses_reference_energy_and_rounded_gate(self):
        shape = (2, 2, 4)
        b = 2.0**54
        gradient = np.zeros((*shape, 3), np.float32)
        gradient[..., 0] = [0, 2, 2 * b, -2 * b]
        anchors = np.full(shape, np.nan)
        anchors[:, :, :2] = -b

        def observations(lo, hi):
            crop = tuple(slice(a, c) for a, c in zip(lo, hi))
            return (
                gradient[crop],
                np.ones(tuple(hi - lo), np.float32),
                np.ones(tuple(hi - lo), bool),
                {},
            )

        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(block_solver, "_EXACT_VERIFY_NODES", 0),
            patch.object(block_solver, "_current_residual", side_effect=AssertionError),
            patch.object(verification, "_current_residual", side_effect=AssertionError),
            patch.object(verification, "flux_norm_bounds", side_effect=AssertionError),
            patch.object(
                block_solver, "decoded_energy_change_upper", side_effect=AssertionError
            ),
        ):
            root = Path(work) / "field"
            result = block_solver.solve_blocks(
                root,
                shape,
                2,
                {"case": "native-cancel"},
                observations,
                origin_xyz=[0, 0, 0],
                spacing_xyz=[1, 1, 1],
                order=[[0, 0, 0], [0, 0, 1]],
                fixed=lambda lo, hi: anchors[
                    tuple(slice(a, c) for a, c in zip(lo, hi))
                ],
                rtol=1e-12,
                verify_final_residual=True,
                local_step=True,
                kernel="native",
                device="cpu",
                dtype="float64",
                prepared_cache_bytes=0,
            )
            final = result["final_residual"]
            self.assertFalse(result["global_converged"])
            self.assertEqual(final["arithmetic"], "outward_enclosure")
            self.assertGreaterEqual(final["residual_norm_upper"], 2)
            self.assertLessEqual(final["reference_norm_lower"], 2)
            guard = json.loads((root / "CHECKPOINT.json").read_text())["progress"][
                "local_energy_guard"
            ]
            self.assertLessEqual(guard["change_upper"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
