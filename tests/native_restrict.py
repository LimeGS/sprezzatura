"""Differential checks for the native sparse restriction and physical readers."""

import hashlib
import io
import os
import pickle
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from field_constraints import QuadraticConstraints, combine_constraints
from field_store import BlockStore
from sprezzatura.restrict import constant_gauge, prepare, prepare_nodes, restrict
from winding_field import bounded_constraints, field, global_pairs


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
        with tempfile.TemporaryDirectory() as tmp:
            for chunk in (1, 3, 6, 32):
                with BlockStore(Path(tmp) / str(chunk), shape, chunk, {}) as store:
                    for indices in requests:
                        ref = store.prepare_nodes(indices)
                        plan = prepare_nodes(shape, chunk, indices)
                        self.assertEqual(plan.keys, ref.keys)
                        self.assertEqual(plan.result_shape, indices.shape)
                        for name in ("starts", "order", "local"):
                            array = getattr(plan, name)
                            np.testing.assert_array_equal(array, getattr(ref, name))
                            self.assertFalse(array.flags.writeable)
        for bad in (np.array([-1]), np.array([264]), np.array([1.5])):
            with self.assertRaises(ValueError):
                prepare_nodes(shape, 3, bad)

    def test_conditional_groups(self):
        rng = np.random.default_rng(200)
        shape = (6, 8, 13)
        total = np.prod(shape)
        lo, hi = (1, 3, 0), (4, 8, 3)
        for width in (1, 7, 8, 16, 21, 131):
            nodes = rng.integers(total, size=(80, width))
            coeff = rng.integers(-4, 5, size=nodes.shape) / 8
            groups = rng.integers(-1, 14, size=80)
            groups[0] = groups[-1] = 2**52
            nodes[0, 0], coeff[0, 0] = 143, 0.75
            nodes[-1, :] = total - 1
            weights = rng.integers(0, 8, size=80)
            targets = rng.standard_normal(80)
            for budget in (0, 1 << 22):
                archive = StencilConstraints(
                    nodes,
                    coeff,
                    shape,
                    groups=groups,
                    weights=weights,
                    targets=targets,
                    cache_bytes=budget,
                    spatial_index_bytes=budget,
                )
                for live in (rng.standard_normal(total), rng.standard_normal(total)):
                    ref = archive.restrict(lo, hi, live.__getitem__)
                    terms = archive.prepare(lo, hi).exterior()
                    with patch.object(archive, "_build", side_effect=AssertionError):
                        rows = restrict(archive, lo, hi, live.__getitem__)
                    for name in ("weights", "groups", "targets", "_source_rows"):
                        np.testing.assert_array_equal(
                            getattr(rows, name), getattr(ref, name)
                        )
                    for name in ("data", "indices", "indptr"):
                        np.testing.assert_array_equal(
                            getattr(rows.matrix, name), getattr(ref.matrix, name)
                        )
                    for got, expected in zip(rows._exterior, terms, strict=True):
                        np.testing.assert_array_equal(got, expected)
                    np.testing.assert_array_equal(rows._exterior_values, live[terms[1]])
                    self.assertEqual(
                        constant_gauge(rows), ref.constant_gauge(np.float64)
                    )
                    self.assertLessEqual(archive.stats["bytes"], budget)

    def test_sparse_domain_and_repeated_slots(self):
        size = 2**56
        shape = (1, size, 1)
        archive = StencilConstraints(
            [[4, 4], [5, 6], [size - 1, 0], [7, 8]],
            [[1, -1], [2, 0], [3, 0], [1, -1]],
            shape,
            groups=[91, 91, 91, -1],
            targets=[0, 1, 5, 0],
            cache_bytes=8192,
            spatial_index_bytes=16384,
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
        archive = StencilConstraints([[0, 9]], [[1, -1]], (1, 1, 10), cache_bytes=16384)

        def evaluate(index):
            return restrict(archive, (0, 0, 0), (1, 1, 1), lambda _: [index]).targets[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(evaluate, range(32))), list(range(32)))
        self.assertGreater(archive.stats["hits"], 0)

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
        got = field._native_combined(first, second, lo, hi, values.__getitem__)
        ref = combine_constraints(
            [s.restrict(lo, hi, values.__getitem__) for s in (first, second)]
        )
        self.assert_rows(got, ref)
        np.testing.assert_array_equal(got.groups, [0, 0, 1, 1, -1])
        np.testing.assert_array_equal(got._exterior[0], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(got._exterior[1], [8, 0, 31, 0, 17])
        np.testing.assert_array_equal(got._exterior_values, values[got._exterior[1]])

    def assert_rows(self, got, ref):
        self.assertEqual(got.matrix.shape, ref.matrix.shape)
        for name in ("weights", "groups", "targets"):
            np.testing.assert_array_equal(getattr(got, name), getattr(ref, name))
        for name in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(
                getattr(got.matrix, name), getattr(ref.matrix, name)
            )

    def test_catalogs_and_spawned_prefetch(self):
        shape = (3, 3, 8)
        geometry = {
            "shape_zyx": list(shape),
            "origin_xyz": [0.0] * 3,
            "spacing_xyz": [1.0] * 3,
        }
        extra = StencilConstraints([[2, 31], [3, 7]], [[1, -1], [1, -1]], shape)
        values = np.arange(72.0) ** 2
        boxes = [(np.array([0, 0, i]), np.array([3, 3, i + 2])) for i in (2, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "fibres.sqlite"
            blob = io.BytesIO()
            np.save(blob, np.array([[0.5, 1, 1], [6.5, 1, 1]]))
            with sqlite3.connect(source) as db:
                db.execute(
                    "CREATE TABLE curves (id INTEGER PRIMARY KEY, points BLOB NOT NULL)"
                )
                db.execute("INSERT INTO curves VALUES (1, ?)", (blob.getvalue(),))
            db.close()
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            bounded = Path(tmp) / "bounded"
            catalog = Path(tmp) / "catalog"
            bounded_constraints.build(
                bounded, source, digest, geometry, weight=2.0, quota_bytes=1 << 20
            )
            global_pairs.build(catalog, source, digest, geometry, shape, workers=1)
            pairs = global_pairs.GlobalPairs(catalog, geometry, shape, 2.0)
            self.addCleanup(pairs.close)
            engine = hashlib.sha256(
                Path(os.environ["WF_SOLVER_LIBRARY"]).read_bytes()
            ).hexdigest()
            pairs.prefetch(boxes, 2, engine_sha256=engine)
            with bounded_constraints.PairCatalog(
                bounded, geometry, cache_bytes=1 << 20
            ) as local:
                for provider in (local, pairs):
                    for lo, hi in boxes:
                        for live in (values, values + 3):
                            ref = provider(lo, hi, live.__getitem__)
                            ext = provider.exterior(lo, hi)
                            expected = combine_constraints(
                                [ref, extra.restrict(lo, hi, live.__getitem__)]
                            )
                            with patch.object(
                                StencilConstraints, "_build", side_effect=AssertionError
                            ):
                                got = field._native_combined(
                                    provider, extra, lo, hi, live.__getitem__
                                )
                            self.assert_rows(got, expected)
                            for actual, original in zip(
                                got._exterior, ext, strict=True
                            ):
                                np.testing.assert_array_equal(
                                    actual[: len(original)], original
                                )
                            np.testing.assert_array_equal(
                                got._exterior_values, live[got._exterior[1]]
                            )
            pairs.close()
            self.assertEqual(pairs.stats["prefetched"], len(boxes))

    def test_local_fibre_payload(self):
        shape = (3, 3, 8)
        geometry = {"origin_xyz": [0.0] * 3, "spacing_xyz": [1.0] * 3}
        pairs = (
            np.array([[1.25, 1.0, 0.0], [1.75, 1.0, 0.0]]),
            np.array([[1.5, 1.0, 0.0], [2.25, 1.0, 0.0]]),
        )
        settings = (
            None,
            None,
            None,
            geometry,
            None,
            np.zeros(3, int),
            np.array(shape),
            3.0,
        )
        with patch.object(field, "_pair_points", return_value=pairs):
            ref = field._constraint_rows(*settings)
            with patch.object(field, "pair_constraints", side_effect=AssertionError):
                got = field._constraint_rows(*settings, native=True)
        self.assert_rows(got, ref)
        got.validate_local_pairs(shape, 3.0)
        with self.assertRaises(ValueError):
            got.validate_local_pairs(shape, 4.0)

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
            for provider in (archive, lambda lo, hi, reader, rows=csr: rows):
                with tempfile.TemporaryDirectory() as temp:
                    path = Path(temp) / "unresolved"
                    with self.assertRaisesRegex(ValueError, "not representable"):
                        solve_blocks(
                            path,
                            shape,
                            4,
                            {"fixture": "fp32-gauge"},
                            lambda lo, hi: self.fail(
                                "observations loaded before gauge check"
                            ),
                            order=[(0, 0, 0), (0, 0, 1)],
                            halo=1,
                            origin_xyz=(0, 0, 0),
                            spacing_xyz=(1, 1, 1),
                            kernel="native",
                            dtype="float32",
                            constraints=provider,
                        )
                    self.assertFalse((path / "CHECKPOINT.json").exists())
        with self.assertRaisesRegex(ValueError, "precision"):
            constant_gauge(archive, np.float16)

    def test_gauge(self):
        for coeff, expected in (
            ([[1, -1], [0, 0]], False),
            ([[1, 0], [1, 0]], False),
            ([[1, 0], [2, 0]], True),
            ([[1, 0], [1, 2**-60]], None),
        ):
            for rows in (
                StencilConstraints([[0, 1], [0, 1]], coeff, (1, 1, 2), groups=[99, 99]),
                QuadraticConstraints(coeff, groups=[99, 99]),
            ):
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "not representable"):
                        constant_gauge(rows)
                else:
                    self.assertEqual(constant_gauge(rows), expected)


if __name__ == "__main__":
    unittest.main()
