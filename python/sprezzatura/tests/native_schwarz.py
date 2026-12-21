"""Resident flexible Schwarz compared with the independent field solve."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sprezzatura import EngineError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import dense_field_solution
from sprezzatura.schwarz import solve_schwarz


class Schwarz(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(187)
        self.shape = (5, 4, 11)
        self.g = rng.normal(size=(*self.shape, 3))
        self.w = rng.uniform(0.5, 1.5, size=self.shape)
        self.pins = np.full(self.shape, np.nan)
        self.pins[1, 1, 0] = 1.25
        self.pins[4, 2, 10] = -1.75
        self.common = {
            "fixed": self.pins,
            "spacing_xyz": [0.5, 1.3, 3],
            "initial": rng.normal(size=self.shape),
            # Distant and duplicated cuts, fixed endpoints and a self pair.
            "pairs": [[1, 184], [184, 1], [7, 7], [55, 49], [219, 1], [48, 52]],
            "lam": 2.0,
        }

    def test_coarse_spaces_and_nonlocal_penalties(self):
        expected, *_ = dense_field_solution(
            self.g,
            self.w,
            self.common["spacing_xyz"],
            fixed=self.common["fixed"],
            pairs=self.common["pairs"],
            lam=self.common["lam"],
        )
        for kind in ("trilinear", "aggregation"):
            for limit in (0, 1000):
                events = []
                with self.subTest(kind=kind, limit=limit):
                    field, receipt = solve_schwarz(
                        self.g,
                        self.w,
                        **self.common,
                        chunk=4,
                        halo=2,
                        coarse_factor=2,
                        coarse_kind=kind,
                        direct_coarse_limit=limit,
                        callback=events.append,
                        rtol=1e-10,
                        maxiter=50,
                        restricted=limit == 0,
                    )
                    self.assertTrue(receipt["converged"], receipt)
                    self.assertEqual(receipt["backend"], "native")
                    self.assertEqual(receipt["local"]["preconditioner"], "amg")
                    self.assertEqual(receipt["tiles"], 6)
                    self.assertEqual(receipt["gauge"], {"kind": "fixed", "count": 2})
                    self.assertEqual(receipt["coarse"]["kind"], kind)
                    self.assertEqual(
                        receipt["coarse"]["method"], "direct" if limit else "amg-pcg"
                    )
                    self.assertEqual(receipt["iterations"], len(events))
                    self.assertEqual(
                        [e["relative_residual"] for e in events],
                        receipt["residual_history"][1:],
                    )
                    mask = np.isfinite(self.pins)
                    np.testing.assert_array_equal(field[mask], self.pins[mask])
                    np.testing.assert_allclose(field, expected, atol=1e-8, rtol=0)
                    json.dumps(receipt, allow_nan=False)

    def test_one_level_reuse_and_first_sweep_parity(self):
        settings = {
            **self.common,
            "chunk": 4,
            "halo": 2,
            "coarse_factor": None,
            "local_preconditioner": "jacobi",
            "rtol": 1e-9,
        }
        expected, *_ = dense_field_solution(
            self.g,
            self.w,
            self.common["spacing_xyz"],
            fixed=self.common["fixed"],
            pairs=self.common["pairs"],
            lam=self.common["lam"],
        )
        for restricted in (False, True):
            with self.subTest(restricted=restricted):
                fresh, info = solve_schwarz(
                    self.g, self.w, **settings, restricted=restricted, maxiter=1
                )
                rebuilt_first, same = solve_schwarz(
                    self.g,
                    self.w,
                    **settings,
                    restricted=restricted,
                    maxiter=1,
                    reuse_local=False,
                )
                np.testing.assert_allclose(fresh, rebuilt_first, atol=2e-9, rtol=0)
                self.assertEqual(info["reason"], "maxiter")
                self.assertEqual(info["sweeps"], 1)
                self.assertIsNone(info["coarse"])
                self.assertEqual(same["reason"], info["reason"])
                a, first = solve_schwarz(
                    self.g, self.w, **settings, restricted=restricted
                )
                b, rebuilt = solve_schwarz(
                    self.g, self.w, **settings, restricted=restricted, reuse_local=False
                )
                self.assertTrue(first["converged"] and rebuilt["converged"])
                self.assertEqual(first["residual_history"], rebuilt["residual_history"])
                np.testing.assert_array_equal(a, b)
                np.testing.assert_allclose(a, expected, atol=1e-7, rtol=0)

    def test_scale_invariance_and_field_certificate(self):
        g = np.zeros((1, 1, 2, 3))
        g[..., 0] = 1
        for scale in (1e-200, 1.0, 1e200):
            result, receipt = solve_schwarz(
                g,
                np.full(g.shape[:3], scale),
                pairs=[[0, 1]],
                lam=scale,
                chunk=2,
                halo=0,
                field_atol=1e-10,
                coarse_factor=None,
            )
            self.assertTrue(receipt["converged"])
            self.assertEqual(receipt["gauge"]["kind"], "zero")
            self.assertAlmostEqual(receipt["residual_scale"] / scale, 1)
            self.assertLessEqual(receipt["field_error_bound"], 1e-10)
            np.testing.assert_allclose(result.ravel(), [0, 0.5])
        _, receipt = solve_schwarz(
            g,
            np.ones(g.shape[:3]),
            fixed=[[[2.0**54, np.nan]]],
            chunk=2,
            halo=0,
            field_atol=0.1,
            coarse_factor=None,
        )
        self.assertFalse(receipt["converged"])
        self.assertEqual(receipt["reason"], "field_accuracy")
        self.assertEqual(receipt["field_residual_norm"], 1)
        self.assertGreaterEqual(receipt["field_error_bound"], 1)

    def test_callback_cannot_rewrite_the_certified_problem(self):
        target = np.zeros((1, 1, 2, 3))
        target[..., 0] = 1
        fixed = np.array([[[2.0**54, np.nan]]])
        weights = np.ones((1, 1, 2))
        settings = {
            "fixed": fixed,
            "chunk": 2,
            "halo": 0,
            "field_atol": 0.1,
            "coarse_factor": None,
            "reuse_local": False,
        }
        reference, expected = solve_schwarz(target, weights, **settings)

        def recycle(event):
            target.fill(0)
            weights.fill(2)
            fixed.fill(0)

        field, receipt = solve_schwarz(target, weights, callback=recycle, **settings)
        self.assertFalse(target.any())
        np.testing.assert_array_equal(field, reference)
        self.assertFalse(receipt["converged"])
        for key in (
            "field_error_bound",
            "field_residual_norm",
            "reason",
            "residual_history",
        ):
            self.assertEqual(receipt[key], expected[key])

    def test_zero_rhs_all_pinned_and_breakdown(self):
        _, info = solve_schwarz(
            np.zeros_like(self.g),
            self.w,
            chunk=5,
            halo=1,
            initial=np.ones(self.shape),
            coarse_factor=None,
            maxiter=0,
        )
        self.assertEqual(info["residual_scale"], 1)
        self.assertEqual(info["relative_residual"], info["residual_norm"])
        self.assertEqual(info["sweeps"], 0)
        self.assertFalse(info["converged"])
        result, info = solve_schwarz(
            self.g, self.w, chunk=4, halo=1, fixed=self.w, field_atol=1e-9
        )
        self.assertTrue(info["converged"])
        self.assertEqual(info["field_error_bound"], 0)
        self.assertIsNone(info["coarse"])
        np.testing.assert_array_equal(result, self.w)
        _, info = solve_schwarz(
            self.g, self.w, chunk=5, halo=1, local_maxiter=0, coarse_factor=None
        )
        self.assertFalse(info["converged"])
        self.assertEqual(info["reason"], "breakdown")
        self.assertEqual(info["sweeps"], 1)
        self.assertEqual(info["local"]["nonconverged"], info["tiles"])

    def test_callback_abort_and_no_fallback(self):
        from sprezzatura.field import solver_profile

        profile = solver_profile("native-v1", "schwarz")
        self.assertEqual(profile["local_rtol"], 1e-3)
        self.assertIsNone(profile["coarse_factor"])
        self.assertEqual(solver_profile("python-v1", "relations")["rtol"], 1e-5)
        with self.assertRaises(ValueError):
            solver_profile("native-v1\0suffix", "pcg")
        for target in (self.g, np.zeros_like(self.g)):
            initial = []
            _, info = solve_schwarz(
                target, self.w, **{**profile, "maxiter": 0}, progress=initial.append
            )
            self.assertEqual([event["iteration"] for event in initial], [0])
            self.assertEqual(
                info["residual_history"], [initial[0]["relative_residual"]]
            )
            self.assertEqual(info["converged"], not target.any())
        with self.assertRaisesRegex(EngineError, "callback aborted"):
            solve_schwarz(self.g, self.w, **profile, progress=lambda event: 1)
        iterations = []

        def abort_positive(event):
            iterations.append(event["iteration"])
            return -1 if event["iteration"] else 0

        with self.assertRaisesRegex(EngineError, "callback aborted"):
            solve_schwarz(self.g, self.w, **profile, progress=abort_positive)
        self.assertEqual(iterations, [0, 1])
        seen = []

        def stop(event):
            seen.append(event)
            raise KeyboardInterrupt("requested interruption")

        with self.assertRaisesRegex(KeyboardInterrupt, "requested interruption"):
            solve_schwarz(self.g, self.w, chunk=4, halo=2, callback=stop)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["iteration"], 1)
        with self.assertRaisesRegex(KeyboardInterrupt, "requested interruption"):
            solve_schwarz(self.g, self.w, **profile, progress=stop)
        self.assertEqual(seen[-1]["iteration"], 0)
        with (
            patch.dict(os.environ, WF_SOLVER_LIBRARY=""),
            self.assertRaises(EngineError),
        ):
            solve_schwarz(self.g, self.w, chunk=4, halo=2)

    def test_validate_before_a_stationary_solve(self):
        config = {"chunk": 4, "halo": 1, "maxiter": 0}
        for settings in (
            {"chunk": True},
            {"halo": 0},
            {"maxiter": 2**100},
            {"reuse_local": 1},
            {"pairs": [[0, -2]]},
            {"device": "cuda"},
            {"local_rtol": np.nan},
            {"local_preconditioner": "unknown"},
            {"coarse_kind": "unknown"},
            {"coarse_factor": 1},
            {"field_atol": 0},
            {"callback": 1},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                solve_schwarz(np.zeros_like(self.g), self.w, **(config | settings))
        with self.assertRaises(ValueError):
            solve_schwarz(
                np.zeros((1, 1, 1, 3)),
                [[[1]]],
                fixed=[[[2**53 + 1]]],
                chunk=1,
                halo=0,
                field_atol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
