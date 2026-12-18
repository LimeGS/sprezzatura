"""Compare the installed host Galerkin path with independent global operators."""

import itertools
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from field_amg import assemble_free_operator
from field_block_coarse import CoarseSpace as Reference
from field_schwarz import trilinear_prolongation
from field_store import BlockStore
from sprezzatura import EngineError
from sprezzatura.coarse import CoarseSpace


class NativeCoarse(unittest.TestCase):
    def test_transfers_and_grouped_galerkin_across_crops(self):
        rng = np.random.default_rng(442)
        for shape, factor in [((9, 7, 10), 3), ((1, 5, 9), 4), ((1, 1, 17), 3)]:
            with self.subTest(shape=shape):
                chunk = 4
                size = math.prod(shape)
                weights = rng.uniform(0.2, 2, shape)
                mask = rng.random(shape) < 0.08
                mask.flat[[0, -1]] = True
                ids = rng.integers(0, size, (13, 2))
                ids[0] = [0, size - 3]
                ids[1] = [size - 1, 2]
                rows = StencilConstraints(
                    ids,
                    rng.normal(size=ids.shape),
                    shape,
                    weights=[0.25, 0.75, 0, *np.ones(10)],
                    groups=[18, 18, 18, 12, 12, 12, 12, 7, 7, 7, -1, -1, -1],
                )

                def zeros(nodes):
                    return np.zeros(np.shape(nodes))

                native = CoarseSpace(shape, factor)
                residual = rng.normal(size=shape)
                rhs = np.zeros(native.size)
                norm = ref = 0.0
                for key in itertools.product(*(range(-(-n // chunk)) for n in shape)):
                    low = np.array(key) * chunk
                    high = np.minimum(low + chunk, shape)
                    lo, hi = np.maximum(low - 1, 0), np.minimum(high + 1, shape)
                    crop = tuple(map(slice, lo, hi))
                    owned = tuple(map(slice, low, high))
                    local = rows.restrict(lo, hi, zeros)
                    template = rows.prepare(lo, hi)
                    exterior = None
                    if template is not None:
                        row, node, coeff = template.exterior()
                        # The provider's terms need not be sorted by row.
                        exterior = tuple(
                            part[::-1]
                            for part in (row, node, ~mask.ravel()[node], coeff)
                        )
                    native.add_block(
                        lo,
                        low,
                        high,
                        weights[crop],
                        ~mask[crop],
                        local,
                        exterior=exterior,
                    )
                    item = native.restrict(
                        low, high, residual[owned], ~mask[owned], residual[owned] * 2
                    )
                    norm, ref = native.reduce(rhs, norm, ref, item)
                p = trilinear_prolongation(shape, factor)
                free = sp.diags((~mask.ravel()).astype(float)) @ p
                full = rows.restrict([0] * 3, shape, zeros)
                a = assemble_free_operator(weights, mask, constraints=full, threads=1)
                expected = (free.T @ a @ free).toarray()
                np.testing.assert_allclose(
                    native.matrix.toarray(), expected, atol=5e-12, rtol=2e-13
                )
                np.testing.assert_allclose(rhs, free.T @ residual.ravel(), atol=1e-13)
                self.assertAlmostEqual(norm, np.linalg.norm(residual[~mask]), places=12)
                self.assertAlmostEqual(ref, 2 * norm, places=12)
                test = rng.normal(size=native.size)
                points = np.indices(shape).reshape(3, -1).T
                dense = native.prolong_box([0] * 3, shape, test).ravel()
                np.testing.assert_array_equal(dense, native.prolong_nodes(points, test))
                np.testing.assert_allclose(dense, p @ test, atol=5e-15)

    def test_direct_and_multilevel_corrections_against_dense_solution(self):
        rng = np.random.default_rng(42)
        shape = (13, 10, 9)
        original = CoarseSpace(shape, 2)
        mask = np.ones(shape, bool)
        mask.flat[[0, -1]] = False
        original.add_block(
            (0, 0, 0), (0, 0, 0), shape, rng.uniform(0.1, 1.0, shape), mask, None
        )
        matrix = original.matrix
        buffers = original.export_csr()
        np.testing.assert_array_equal(matrix.indptr, buffers.indptr)
        np.testing.assert_array_equal(matrix.indices, buffers.indices)
        np.testing.assert_array_equal(matrix.data, buffers.data)
        self.assertGreater(original.size, 64)
        rhs = rng.normal(size=original.size)
        expected = np.linalg.solve(matrix.toarray(), rhs)
        for limit in (10000, 0):
            with self.subTest(limit=limit):
                saved = CoarseSpace(shape, 2)
                saved.matrix = matrix
                saved.setup(limit, 0.0)
                correction, alpha = saved.solve(rhs, True)
                restored = CoarseSpace(shape, 2)
                restored.import_csr(*buffers)
                restored.setup(limit, 0.0)
                raw, raw_step = restored.solve_buffer(rhs, True)
                self.assertEqual(correction.tobytes(), raw.tobytes())
                self.assertEqual(alpha, raw_step)
                self.assertEqual(saved.last, restored.last)
                self.assertTrue(0 < alpha <= 1)
                if limit:
                    self.assertEqual(saved.info["method"], "direct")
                    self.assertIsNone(saved.last)
                else:
                    self.assertEqual(saved.info["method"], "amg-pcg")
                    self.assertTrue(saved.last["converged"])
                    self.assertGreater(saved.last["iterations"], 0)
                np.testing.assert_allclose(
                    correction,
                    expected,
                    rtol=1e-7 if not limit else 1e-11,
                    atol=1e-7 if not limit else 1e-11,
                )
                zero, alpha = saved.solve(np.zeros(saved.size), True)
                np.testing.assert_array_equal(zero, np.zeros(saved.size))
                self.assertEqual(alpha, 0.0)

    def test_floor_singularities_and_invalid_csr(self):
        space = CoarseSpace((1, 1, 7), 2)
        space.matrix = sp.diags([0.0, 4.0, 1e-9, 2.0], format="csr")
        space.setup(100, 1e-3)
        self.assertEqual(space.info["dropped"], 1)
        x, step = space.solve(np.ones(4), False)
        np.testing.assert_array_equal(x, [0.0, 0.25, 0.0, 0.5])
        self.assertEqual(step, 1.0)
        broken = CoarseSpace((1, 1, 3), 2)
        broken.matrix = sp.csr_matrix(np.ones((2, 2)))
        with self.assertRaisesRegex(EngineError, "positive definite"):
            broken.setup(5, 0)
        invalid = CoarseSpace((1, 1, 3), 2)
        bad = sp.eye(2, format="csr")
        bad.indices[1] = 2
        with self.assertRaisesRegex(ValueError, "columns"):
            invalid.matrix = bad
        with self.assertRaisesRegex(EngineError, "outside"):
            space.prolong_nodes([[1, 0, 1]], x)

    def test_safeguards(self):
        native = CoarseSpace((1, 1, 5), 2)
        history = [{"relative_residual": 0.1}, {"relative_residual": 0.2}]
        with self.assertRaisesRegex(EngineError, "diverging"):
            native.guard(0.3, 1.0, history, 2, 1e-9, "auto", 2)
        self.assertEqual(
            native.guard(0.3, 1.0, history, 0, 1e-9, "auto", 2), (0.3, True)
        )
        self.assertEqual(
            native.guard(0.3, 1.0, history, 2, 0.01, "auto", 1), (0.3, False)
        )
        history[0]["local_step_active"] = True
        self.assertEqual(
            native.guard(0.0, 0.0, history, 2, 0.01, "auto", 2), (None, True)
        )

    def test_coarse_pass_provider_stop_error_and_mutable_buffers(self):
        owner = threading.get_ident()
        shape = (1, 1, 9)
        w = np.ones(shape)
        g = np.zeros((*shape, 3))
        fixed = np.full(shape, np.nan)
        fixed.flat[0] = 0
        calls = []
        failure = LookupError("provider failed")

        def run(workers, mode):
            native = CoarseSpace(shape, 2)
            values = np.zeros(shape)
            rhs = np.empty(native.size)
            calls.clear()

            def provider(i):
                self.assertEqual(threading.get_ident(), owner)
                calls.append(i)
                if i == 3:
                    if mode == "stop":
                        return None
                    if mode == "fail":
                        raise failure
                w.fill(i + 1)
                g[..., 0] = i + 1
                values.fill(i)
                return (
                    (0, 0, 0),
                    (0, 0, i),
                    (1, 1, i + 1),
                    g,
                    w,
                    fixed,
                    values,
                    None,
                    None,
                    None,
                )

            totals = native.pass_blocks(
                9,
                workers,
                rhs,
                [1, 1, 1],
                provider,
                assemble=True,
                need_reference=True,
                cold_reference=False,
            )
            if totals is None:
                return None
            return totals, rhs.tobytes(), native.matrix.toarray().tobytes()

        self.assertEqual(run(1, "complete"), run(3, "complete"))
        self.assertEqual(calls, list(range(9)))
        self.assertIsNone(run(3, "stop"))
        self.assertEqual(calls, [0, 1, 2, 3])
        with self.assertRaises(LookupError) as error:
            run(3, "fail")
        self.assertIs(error.exception, failure)
        self.assertEqual(calls, [0, 1, 2, 3])

    def test_ordered_reduction_matches_across_restart_and_worker_count(self):
        shape = (1, 3, 8)
        stride = 3
        values = np.indices(shape)[2].astype(np.float64)
        target = np.zeros((*shape, 3), np.float32)
        target[..., 0] = 1
        weights = (1 + values / 10).astype(np.float32)

        def observations(lo, hi):
            box = tuple(map(slice, lo, hi))
            return target[box], weights[box], np.ones(tuple(hi - lo), bool), {}

        def run(root, workers, **options):
            return solve_blocks(
                root,
                shape,
                stride,
                {"case": "native-coarse-ramp"},
                observations,
                origin_xyz=[0, 0, 0],
                spacing_xyz=[1, 1, 1],
                order=[[0, 0, i] for i in range(3)],
                kernel="native",
                coarse_factor=2,
                coarse_workers=workers,
                sweeps=2,
                rtol=1e-11,
                **options,
            )

        def manifest(root):
            return json.loads((root / "CHECKPOINT.json").read_bytes())

        def snapshot(root):
            m = manifest(root)
            with BlockStore(root, shape, stride, m["identity"], resume=True) as store:
                stored = store.read([0] * 3, shape)
            np.testing.assert_allclose(stored, values, rtol=0.0, atol=1e-7)
            p = m["progress"]
            return (
                stored.tobytes(),
                p["coarse_operator"]["sha256"],
                p["coarse"]["correction_sha256"],
            )

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                Reference, "solver", side_effect=AssertionError("Python solver called")
            ),
        ):
            straight = Path(folder) / "straight"
            restart = Path(folder) / "restart"
            self.assertEqual(run(straight, 1)["status"], "SWEEP_BUDGET_REACHED")

            def stop():
                return bool(manifest(restart)["chunks"])

            self.assertEqual(run(restart, 3, stop=stop)["status"], "CHECKPOINTED_STOP")
            self.assertEqual(
                run(restart, 2, resume=True)["status"], "SWEEP_BUDGET_REACHED"
            )
            self.assertEqual(snapshot(straight), snapshot(restart))


if __name__ == "__main__":
    unittest.main()
