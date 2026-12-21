"""Compare installed native CPU preconditioners with an independent dense solve."""

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Constraints, dense_field_solution
from scipy.sparse import eye
from sprezzatura import EngineError
from sprezzatura.field import solve_field


class Preconditioners(unittest.TestCase):
    def compare(self, policy, target, weights, **options):
        settings = {
            key: value
            for key, value in options.items()
            if key
            in ("pairs", "lam", "fixed", "reference", "reference_weight", "constraints")
        }
        expected, scale, *_ = dense_field_solution(
            target, weights, options.get("spacing", (1, 1, 1)), **settings
        )
        fixed = options.get("fixed")
        gauge = (
            {"kind": "fixed", "count": int(np.isfinite(fixed).sum())}
            if fixed is not None and np.isfinite(fixed).any()
            else {"kind": "constraints"}
        )
        options.update(dtype="float64", rtol=1e-12)
        saved, info = solve_field(target, weights, preconditioner=policy, **options)
        self.assertTrue(info["converged"])
        self.assertLessEqual(info["relative_residual"], 1e-12)
        self.assertEqual(info["preconditioner"], policy)
        self.assertEqual(info["backend"], "native")
        self.assertEqual(info["gauge"], gauge)
        self.assertAlmostEqual(
            info["residual_scale"], scale, delta=1e-10 * max(1, scale)
        )
        np.testing.assert_allclose(saved, expected, atol=1e-9, rtol=1e-9)
        if fixed is not None:
            mask = np.isfinite(fixed)
            np.testing.assert_array_equal(saved[mask], fixed[mask])
        return info

    def test_spectral_point_and_faces(self):
        rng = np.random.default_rng(1667)
        for shape in [(1, 1, 17), (2, 4, 8), (3, 3, 3), (4, 7, 5)]:
            target = rng.normal(size=(*shape, 3))
            fixed = np.full(shape, np.nan)
            fixed.flat[7] = 3
            weights = np.full(shape, 1.5)
            for mode in ["point", "all_fixed", "faces"]:
                if mode == "faces" and min(shape) < 3:
                    continue
                with self.subTest(shape=shape, mode=mode):
                    if mode == "all_fixed":
                        fixed.fill(4.25)
                    if mode == "faces":
                        fixed[1:-1, 1:-1, 1:-1] = np.nan
                    info = self.compare("spectral", target, weights, fixed=fixed)
                    self.assertEqual(
                        info["iterations"], 0 if mode == "all_fixed" else 1
                    )
                    self.assertEqual(
                        info["preconditioner_metadata"], {"kind": mode, "alpha": 1.5}
                    )

    def test_pairs_reference_group_and_empty_member(self):
        rng = np.random.default_rng(175)
        for shape in [(1, 2, 9), (5, 6, 7)]:
            n = math.prod(shape)
            rows = np.zeros((5, n))
            rows[0, [0, 1]] = [0.5, 0.5]
            rows[2, [1, -2]] = [1, 0.75]
            rows[3, [3, -1]] = [2, -1]
            rows[4, 3] = 7
            constraints = Constraints(
                rows, [3, 1, 2, 0.5, 0], [1, -2, 3, 0, 8], [20, 20, 20, -1, 20]
            )
            fixed = np.full(shape, np.nan)
            fixed.flat[0] = -0.25
            for policy in ("spectral", "amg"):
                with self.subTest(shape=shape, policy=policy):
                    info = self.compare(
                        policy,
                        rng.normal(size=(*shape, 3)),
                        0.25 + rng.random(shape),
                        fixed=fixed,
                        pairs=[[0, 1], [2, 2], [1, 4], [1, 4]],
                        lam=0.75,
                        reference=rng.normal(size=shape),
                        reference_weight=rng.random(shape),
                        constraints=constraints,
                        initial=rng.normal(size=shape),
                    )
                    if policy == "amg":
                        self.assertTrue(
                            info["preconditioner_metadata"]["projected_groups"]
                        )
                        if n <= 64:
                            # The coarse Cholesky solve is exact for this block.
                            self.assertEqual(info["iterations"], 1)

    def test_amg_constraint_gauge_and_no_free_nodes(self):
        shape = (2, 3, 4)
        target, weights = np.ones((*shape, 3)), np.ones(shape)
        rows = np.zeros((2, weights.size))
        rows[0, 2], rows[1, 6] = 1, 2
        constraints = Constraints(rows, [1, 3], [0, 1], [12, 12])
        info = self.compare("amg", target, weights, constraints=constraints)
        self.assertEqual(info["gauge"], {"kind": "constraints"})
        info = self.compare("amg", target, weights, fixed=np.ones(shape))
        self.assertEqual(info["iterations"], 0)

    def test_broad_group_still_centers_the_equation(self):
        # The group exceeds the 50 million entry setup limit. Avoid a
        # quadratic allocation and verify the original objective directly.
        n = 7073
        shape = (1, 1, n)
        target = np.zeros((*shape, 3))
        target[..., 0] = 1
        fixed = np.full(shape, np.nan)
        fixed.flat[0] = 0
        rows = Constraints(
            eye(n, format="csr"),
            targets=np.arange(n) + 53,
            groups=np.zeros(n, np.int64),
        )
        saved, info = solve_field(
            target,
            np.ones(shape),
            fixed=fixed,
            constraints=rows,
            preconditioner="amg",
            rtol=1e-12,
        )
        self.assertFalse(info["preconditioner_metadata"]["projected_groups"])
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(saved.ravel(), np.arange(n), atol=1e-6, rtol=1e-9)

    def test_unsupported_masks_and_devices_are_explicit(self):
        shape = (4, 4, 4)
        target = np.ones((*shape, 3))
        weights = np.ones(shape)
        fixed = np.full(shape, np.nan)
        fixed[0] = 0
        with self.assertRaisesRegex(EngineError, "spectral requires"):
            solve_field(target, weights, fixed=fixed, preconditioner="spectral")
        with patch("sprezzatura.field._library", side_effect=AssertionError("loaded")):
            for policy in ("spectral", "amg"):
                with (
                    self.subTest(policy=policy),
                    self.assertRaisesRegex(ValueError, "CUDA"),
                ):
                    solve_field(target, weights, preconditioner=policy, device="cuda:1")


if __name__ == "__main__":
    unittest.main()
