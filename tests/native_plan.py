"""Native scheduler tests with the installed Core and scientific SDK."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from sprezzatura.plan import Plan


class Schedule(unittest.TestCase):
    def test_stable_colours_partial_grid_and_overflow_safe_bounds(self):
        keys = np.array([[2, 0, 2], [0, 1, 1], [0, 0, 0], [0, 1, 3]], np.int64)
        shape = (9, 5, 15)
        plan = Plan(keys, shape, 4, 3, True, 8)
        np.testing.assert_array_equal(plan.ordered, keys[[0, 2, 1, 3]])
        expected = np.full((3, 2, 4), -1, np.int64)
        expected[tuple(keys.T)] = [0, 2, 0, 2]
        np.testing.assert_array_equal(plan.visit, expected)
        for k in plan.ordered:
            low, high = 4 * k, np.minimum(4 * k + 4, shape)
            np.testing.assert_array_equal(
                plan.bounds(k),
                [low, high, np.maximum(low - 3, 0), np.minimum(high + 3, shape)],
            )
        for block in (0, 2, 4):
            plan.validate_cursor(2, 2, block)
        for sweep, block in ((0, 0), (1, 1), (1, 3), (3, 0), (1, 5), (1 << 64, 0)):
            with self.assertRaises(ValueError):
                plan.validate_cursor(2, sweep, block)
        large = (1 << 63) - 1
        wide = Plan(keys[2:3], (1, 1, large), large, large, False, 0)
        np.testing.assert_array_equal(wide.bounds(keys[2])[3], [1, 1, large])

    def test_invalid_orders(self):
        for xs in ([0, 0], [1, 1], [0, 2], [0], [-1, 0], []):
            keys = np.array([[0, 0, x] for x in xs], np.int64).reshape(-1, 3)
            with self.subTest(xs=xs), self.assertRaises(ValueError):
                Plan(keys, (1, 1, 4), 2, 1, False, 8)

    def test_coupling_and_opaque_providers(self):
        shape = (1, 1, 17)
        keys = np.array([[0, 0, i] for i in (3, 4, 0, 1, 2)], np.int64)
        plan = Plan(keys, shape, 3, 2, True, 8)
        self.assertEqual(plan.coupled(None), 3)
        stencil = StencilConstraints(
            [[1, 7], [4, 4], [10, 10], [0, 13], [3, 15]],
            [[1, -1], [1, 0], [1, 0], [0, -1], [1, -1]],
            shape,
            groups=[-1, 42, 42, -1, -1],
            weights=[0, 1, 2, 1, 1],
        )
        # One active group spans two odd chunks. The even pair has no
        # weight and the last pair touches a chunk outside the partial grid.
        self.assertEqual(plan.coupled(stencil), 2)
        plain = StencilConstraints([[0, 7]], [[1, -1]], shape)
        self.assertEqual(plan.coupled(plain), 1)

    def test_hazards_and_frozen_barrier(self):
        keys = np.array([[0, 0, i] for i in range(16)], np.int64)
        plan = Plan(keys, (1, 1, 32), 2, 1, False, 8)
        events = []
        pending = set()
        maximum = 0

        def prepare(sweep, block, stamp, reads):
            events.append(("read", block))
            self.assertEqual(stamp, min(8, block))
            if block == 2:
                # Read the pending second even chunk. Rebuild after commit.
                reads.append(np.array([4], np.int64))
            return True

        def submit(i):
            nonlocal maximum
            pending.add(i)
            maximum = max(maximum, len(pending))

        def collect(i):
            pending.remove(i)
            events.append(("done", i))

        self.assertTrue(
            plan.run(
                1,
                1,
                0,
                2,
                1,
                stop=lambda: False,
                policy=None,
                begin=lambda sweep, start: True,
                prepare=prepare,
                refresh=lambda i: events.append(("refresh", i)),
                submit=submit,
                collect=collect,
                commit=lambda sweep, i: events.append(("commit", i)),
            )
        )
        self.assertEqual(maximum, 4)
        self.assertFalse(pending)
        self.assertEqual([i for name, i in events if name == "commit"], list(range(16)))
        self.assertLess(events.index(("read", 2)), events.index(("commit", 1)))
        self.assertLess(events.index(("commit", 1)), events.index(("refresh", 2)))
        self.assertLess(events.index(("done", 15)), events.index(("commit", 8)))
        self.assertEqual([i for name, i in events if name == "refresh"], [2])

    def test_checkpoint_policy_worker_count_and_guarded_stencil_replay(self):
        def observations(lo, hi):
            shape = tuple(hi - lo)
            target = np.zeros((*shape, 3), np.float32)
            target[..., 0] = 0.125
            return target, np.ones(shape, np.float32), np.ones(shape, bool), {}

        shape = (2, 2, 30)
        stencil = StencilConstraints(
            [[7, 13], [4, 4], [10, 10]],
            [[1, -1], [1, 0], [1, 0]],
            shape,
            targets=[-0.75, 0.5, 1.25],
            groups=[-1, 1, 1],
        )
        settings = {
            "shape": shape,
            "chunk": 3,
            "halo": 2,
            "identity": {"case": "guarded"},
            "load_observations": observations,
            "origin_xyz": [0, 0, 0],
            "spacing_xyz": [1, 1, 1],
            "order": [[0, 0, i] for i in range(10)],
            "constraints": stencil,
            "kernel": "native",
            "checkpoint": "sweep",
            "colours": 8,
            "sweeps": 2,
            "local_step": True,
            "rtol": 1e-8,
        }
        with tempfile.TemporaryDirectory() as folder:
            serial, workers = Path(folder) / "serial", Path(folder) / "workers"
            baseline = solve_blocks(serial, **settings)
            stopped = solve_blocks(
                workers, local_workers=3, on_sweep=lambda e: e.sweep == 1, **settings
            )
            self.assertEqual(stopped["status"], "CHECKPOINTED_STOP")
            resumed = solve_blocks(workers, local_workers=3, resume=True, **settings)
            self.assertEqual(resumed["completed_sweeps"], baseline["completed_sweeps"])

            def hashes(root):
                manifest = json.loads((root / "CHECKPOINT.json").read_bytes())
                self.assertEqual(
                    manifest["identity"]["coupled_colour_guard_revision"], 1
                )
                return {k: v["sha256"] for k, v in manifest["chunks"].items()}

            self.assertEqual(hashes(serial), hashes(workers))

    def test_callback_exceptions_propagate_and_stop_publication(self):
        def broken(lo, hi):
            raise LookupError("missing block source")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "field"
            with self.assertRaisesRegex(LookupError, "missing block source"):
                solve_blocks(
                    root,
                    [1, 1, 2],
                    2,
                    {"case": "exception"},
                    broken,
                    origin_xyz=[0, 0, 0],
                    spacing_xyz=[1, 1, 1],
                    order=[[0, 0, 0]],
                    kernel="native",
                )
            manifest = json.loads((root / "CHECKPOINT.json").read_bytes())
            self.assertEqual(manifest["chunks"], {})
            self.assertEqual(manifest["progress"]["next_block"], 0)


if __name__ == "__main__":
    unittest.main()
