"""Independent checks of the native sparse restriction and gauge paths."""

import pickle
import tempfile
import sys
from pathlib import Path
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Constraints
from sprezzatura.restrict import (
    combine,
    constant_gauge,
    prepare,
    prepare_nodes,
    restrict,
)
from sprezzatura.restrict import StencilConstraints


def reference_gather(shape, chunk, indices):
    coords = np.array(np.unravel_index(indices.astype(np.intp).ravel(), shape)).T
    grid_shape = tuple((n + chunk - 1) // chunk for n in shape)
    labels = np.ravel_multi_index(tuple((coords // chunk).T), grid_shape)
    order = np.argsort(labels, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(order)]
    if not indices.size:
        starts = np.array([0], np.int64)
    keys = tuple(
        tuple(np.unravel_index(labels[order[a]], grid_shape))
        for a in starts[:-1]
    )
    local = np.empty(len(order), np.int64)
    for key, a, b in zip(keys, starts[:-1], starts[1:]):
        sub_shape = tuple(
            min(chunk, n - k * chunk) for k, n in zip(key, shape, strict=True)
        )
        local[a:b] = np.ravel_multi_index(
            tuple((coords[order[a:b]] % chunk).T), sub_shape
        )
    return keys, starts, order, local


class Restriction(unittest.TestCase):
    def test_gather_plan(self):
        shape = (4, 6, 11)
        rng = np.random.default_rng(3225)
        requests = [
            np.array(29),
            np.empty((1, 0), int),
            np.array([[263, 1, 0], [1, 13, 12]], np.uint64),
            rng.integers(np.prod(shape), size=(15, 28))[:, ::2],
        ]
        for chunk in (1, 3, 6, 32):
            for indices in requests:
                expected = reference_gather(shape, chunk, indices)
                plan = prepare_nodes(shape, chunk, indices)
                self.assertEqual(plan.result_shape, indices.shape)
                keys, starts, order, local = expected
                self.assertEqual(plan.keys, keys)
                for name, value in (
                    ("starts", starts),
                    ("order", order),
                    ("local", local),
                ):
                    array = getattr(plan, name)
                    np.testing.assert_array_equal(array, value)
                    self.assertFalse(array.flags.writeable)
        for bad in (np.array([-1]), np.array([264]), np.array([1.5])):
            with self.assertRaises(ValueError):
                prepare_nodes(shape, 3, bad)

    def test_sparse_domain_and_repeated_slots(self):
        size = 2**56
        shape = (1, size, 1)
        archive = StencilConstraints(
            [[4, 4], [5, 6], [size - 1, 0], [7, 8]],
            [[1, -1], [2, 0], [3, 0], [1, -1]],
            shape,
            groups=[91, 91, 91, -1],
            targets=[0, 1, 5, 0],
        )
        lo, hi = (0, 4, 0), (1, 5, 1)
        self.assertIsNone(restrict(archive, (0, 1, 0), (1, 3, 1), self.fail))
        rows = restrict(archive, lo, hi, lambda ids: np.ones(len(ids)))
        np.testing.assert_array_equal(rows._source_rows, [0, 1, 2])
        np.testing.assert_array_equal(rows.targets, [0, -1, 2])
        np.testing.assert_array_equal(rows._exterior[1], [5, size - 1])
        self.assertEqual(rows.matrix.nnz, 0)
        plan = prepare_nodes(shape, 8, rows._exterior[1])
        self.assertEqual(plan.keys, ((0, 0, 0), (0, 2**53 - 1, 0)))
        with self.assertRaises(ValueError):
            restrict(archive, lo, hi, lambda ids: np.nan * ids)
        with self.assertRaises(ValueError):
            restrict(archive, lo, hi, lambda ids: [0])

    def test_corrupt_prefetch_rejected_before_call(self):
        archive = StencilConstraints([[0, 9]], [[1, -1]], (1, 1, 10))
        template = prepare(archive, (0, 0, 0), (1, 1, 1))
        restored = pickle.loads(pickle.dumps(template))
        restored.slots = restored.slots[:0]
        with self.assertRaisesRegex(ValueError, "archive buffer"):
            restored.restrict(lambda _: [2.0])

    def test_no_live_values_retained(self):
        archive = StencilConstraints([[0, 9]], [[1, -1]], (1, 1, 10))

        def evaluate(index):
            return restrict(archive, (0, 0, 0), (1, 1, 1), lambda _: [index]).targets[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(evaluate, range(32))), list(range(32)))

    def test_stack_keeps_independent_group_labels(self):
        shape = (2, 2, 8)
        lo, hi = (0, 0, 2), (2, 2, 5)
        values = np.arange(32.0) ** 2
        first = StencilConstraints(
            [[2, 8], [0, 1]], [[1, -1], [1, 0]], shape, groups=[7, 7]
        )
        second = StencilConstraints(
            [[3, 31], [0, 1], [17, 2]],
            [[1, -1], [1, 0], [1, -1]],
            shape,
            groups=[7, 7, -1],
        )
        got = combine(first.restrict(lo, hi, values.__getitem__), second.restrict(lo, hi, values.__getitem__))
        self.assertEqual(got.matrix.shape, (5, 12))
        for name, expected in (
            ("groups", [0, 0, 1, 1, -1]),
            ("targets", [values[8], -values[0], values[31], -values[0], -values[17]]),
        ):
            np.testing.assert_array_equal(getattr(got, name), expected)
        np.testing.assert_array_equal(got.matrix.data, [1, 1, -1])
        np.testing.assert_array_equal(got.matrix.indices, [0, 1, 0])
        np.testing.assert_array_equal(got.matrix.indptr, [0, 1, 1, 2, 2, 3])
        np.testing.assert_array_equal(got._exterior[0], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(got._exterior[1], [8, 0, 31, 0, 17])
        np.testing.assert_array_equal(
            got._exterior_values, values[got._exterior[1]]
        )

    def test_global_fp32_gauge_precedes_local_dirichlet_anchors(self):
        shape = (1, 1, 8)
        for coefficients, labels in (
            ([[1.0, -1 + 2.0**-30]], [-1]),
            ([[1.0, 0], [0, 1 + 2.0**-30]], [81, 81]),
        ):
            archive = StencilConstraints(
                [[0, 7]] * len(labels), coefficients, shape, groups=labels
            )
            local = restrict(archive, (0, 0, 0), shape, np.zeros(8).__getitem__)
            csr = archive.restrict((0, 0, 0), shape, np.zeros(8).__getitem__)
            for rows in (archive, local, csr):
                self.assertTrue(constant_gauge(rows))
                with self.assertRaisesRegex(ValueError, "not representable"):
                    constant_gauge(rows, np.float32)
                with self.assertRaisesRegex(ValueError, "not representable"):
                    rows.constant_gauge(np.float32)
        with self.assertRaisesRegex(ValueError, "precision"):
            constant_gauge(archive, np.float16)

    def test_independent_oracle_gauge_matches_native(self):
        fixtures = (
            ([[1.0, -1.0]], 1.0, [-1], np.float64, False, None),
            ([[1.0, 0.0], [1.0, 0.0]], 1.0, [99, 99], np.float64, False, None),
            ([[1.0, 0.0], [2.0, 0.0]], 1.0, [99, 99], np.float64, True, None),
            ([[1.0, 0.0], [2.0, 0.0]], 1.0, [99, 99], np.float32, True, None),
            (
                [[1.0, -1.0 + 2.0**-30]],
                1.0,
                [-1],
                np.float32,
                None,
                "not representable",
            ),
            (
                [[1.0, -1.0]],
                1e-40,
                [-1],
                np.float32,
                None,
                "gauge weight outside normal FP32 range",
            ),
            (
                [[1e-40, -1e-40]],
                1.0,
                [-1],
                np.float32,
                None,
                "gauge coefficient outside normal FP32 range",
            ),
            (
                [[1e39, -1e39]],
                1.0,
                [-1],
                np.float32,
                None,
                "gauge coefficient outside normal FP32 range",
            ),
            (
                [[5e-324, -5e-324]],
                1.0,
                [-1],
                np.float64,
                None,
                "subnormal arithmetic",
            ),
            ([[1.0, -1.0]], 5e-324, [-1], np.float64, False, None),
            (
                [
                    [2.0**-1022 + 2.0**-1074, 2.0**-1022],
                    [2.0**-1022 + 2.0**-1074, 2.0**-1022],
                ],
                1.0,
                [99, 99],
                np.float64,
                False,
                None,
            ),
            (
                [[1.0, 5e-324, -5e-324, -1.0]],
                1.0,
                [-1],
                np.float64,
                False,
                None,
            ),
            (
                [[np.nan, 1.0]],
                1.0,
                [-1],
                np.float64,
                None,
                "invalid gauge coefficient",
            ),
            (
                [[1e308, 1e308]],
                1.0,
                [-1],
                np.float64,
                None,
                "nonfinite arithmetic",
            ),
            (
                [[np.nan, 1.0]],
                1e-40,
                [-1],
                np.float32,
                None,
                "gauge weight outside normal FP32 range",
            ),
        )
        for matrix, weight, groups, precision, expected, message in fixtures:
            rows = Constraints(matrix, weights=weight, groups=groups)
            with self.subTest(
                matrix=matrix, weight=weight, precision=precision
            ):
                native_error = oracle_error = None
                try:
                    native = constant_gauge(rows, precision)
                except Exception as error:
                    native_error = error
                try:
                    oracle = rows.constant_gauge(precision)
                except Exception as error:
                    oracle_error = error
                if message is None:
                    self.assertIsNone(native_error)
                    self.assertIsNone(oracle_error)
                    self.assertEqual(oracle, native)
                    self.assertEqual(oracle, expected)
                else:
                    self.assertIsInstance(native_error, ValueError)
                    self.assertIsInstance(oracle_error, ValueError)
                    self.assertIn(message, str(native_error))
                    self.assertEqual(str(oracle_error), str(native_error))

    def test_gauge(self):
        for coeff, expected in (
            ([[1, -1], [0, 0]], False),
            ([[1, 0], [1, 0]], False),
            ([[1, 0], [2, 0]], True),
            ([[1, 0], [1, 2**-60]], None),
        ):
            for rows in (
                StencilConstraints([[0, 1], [0, 1]], coeff, (1, 1, 2), groups=[99, 99]),
                Constraints(coeff, groups=[99, 99]),
            ):
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "not representable"):
                        constant_gauge(rows)
                else:
                    self.assertEqual(constant_gauge(rows), expected)


if __name__ == "__main__":
    unittest.main()
