"""Provider scratch buffers may be reused as soon as their next call starts."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from field_store import BlockStore


class ProviderBuffers(unittest.TestCase):
    def solve(self, shape, chunk, halo, observations, workers, constraints=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "field"
            report = solve_blocks(
                root,
                shape,
                chunk,
                {"case": "reused-buffers"},
                observations,
                origin_xyz=[0, 0, 0],
                spacing_xyz=[1, 1, 1],
                order=[[0, 0, i] for i in range(shape[-1] // chunk)],
                kernel="native",
                halo=halo,
                checkpoint="sweep",
                colours=8,
                constraints=constraints,
                local_step=constraints is not None,
                local_workers=workers,
            )
            self.assertEqual(report["status"], "SWEEP_BUDGET_REACHED")
            identity = json.loads((root / "CHECKPOINT.json").read_bytes())["identity"]
            with BlockStore(root, shape, chunk, identity, resume=True) as store:
                return store.read((0, 0, 0), shape), store.read_observed(
                    (0, 0, 0), shape
                )

    def test_frozen_colour_retains_owned_observation_support(self):
        shape = (1, 1, 8)
        scratch = np.empty(shape, bool)

        def observations(lo, hi):
            crop = tuple(hi - lo)
            target = np.zeros((*crop, 3), np.float32)
            target[..., 0] = 1
            support = scratch[..., : crop[-1]]
            support.fill(lo[-1] < 2)
            return target, np.ones(crop, np.float32), support, {}

        for workers in (1, 2):
            with self.subTest(workers=workers):
                _, observed = self.solve(shape, 2, 1, observations, workers)
                np.testing.assert_array_equal(
                    observed.ravel(), [True] * 4 + [False] * 4
                )

    def test_guarded_colour_remembers_exterior_nodes_after_read(self):
        shape = (2, 2, 30)
        pair = StencilConstraints([[7, 13]], [[1, -1]], shape, targets=[1.5])

        def observations(lo, hi):
            crop = tuple(hi - lo)
            target = np.zeros((*crop, 3), np.float32)
            target[..., 0] = 0.125
            return target, np.ones(crop, np.float32), np.ones(crop, bool), {}

        def provider(lo, hi, read):
            def gather(nodes):
                scratch = np.array(nodes, np.intp)
                values = read(scratch)
                scratch.fill(0)
                return values

            return pair.restrict(lo, hi, gather)

        provider.anchors_constant = False
        serial, _ = self.solve(shape, 3, 2, observations, 1, provider)
        parallel, _ = self.solve(shape, 3, 2, observations, 2, provider)
        self.assertNotEqual(serial.flat[7], 0.0)
        np.testing.assert_array_equal(parallel, serial)


if __name__ == "__main__":
    unittest.main()
