"""Cross-stage regression for the installed scientific block engine."""

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import block_solver as core
import field_block_verification as verification
import numpy as np
from constraint_templates import StencilConstraints
from field_store import BlockStore
from sprezzatura import EngineError


def problem(shape=(5, 6, 17), chunk=4):
    z, y, x = np.indices(shape)
    truth = 1.25 + x / 2 - 3 * y / 8 + 5 * z / 16
    weights = (1 + (7 * x + y + z) % 5).astype("f4")
    target = np.broadcast_to(np.array([0.25, -0.125, 0.0625], "f4"), (*shape, 3))
    fixed = np.where(
        ((x == 0) & (z == 0)) | ((y == 1) & (x == shape[2] - 1)), truth, np.nan
    )
    support = (x + 2 * y + z) % 7 != 3
    nodes = np.array(
        [[1, 13], [2, 2], [10, 10], [shape[2] - 1, 0], [5, truth.size - 1]]
    )
    coeff = np.array([[1, -1], [0.25, 0.75], [1, 0], [1, 0], [1, -1]])
    # Two distant end points, a shared offset across three cores, repeated
    # stencil slots and a prescribed exterior value, all satisfied by truth.
    rhs = (truth.ravel()[nodes] * coeff).sum(axis=1) - [0, 3, 3, 3, 0]
    stencil = StencilConstraints(
        nodes,
        coeff,
        shape,
        weights=[3, 2, 5, 7, 1],
        targets=rhs,
        groups=[-1, 42, 42, 42, -1],
        cache_bytes=300000,
    )

    def load(lo, hi):
        box = tuple(map(slice, lo, hi))
        return target[box], weights[box], support[box], {}

    return (
        {
            "shape": shape,
            "chunk": chunk,
            "identity": {"fixture": "cross-stage-v1"},
            "load_observations": load,
            "origin_xyz": (0, 0, 0),
            "spacing_xyz": (2, 3, 5),
            "order": list(np.ndindex(tuple((n - 1) // chunk + 1 for n in shape)))[::-1],
            "constraints": stencil,
            "fixed": lambda a, b: fixed[tuple(map(slice, a, b))],
            "halo": 2,
            "sweeps": 3,
            "rtol": 1e-9,
            "local_step": True,
            "coarse_factor": 3,
            "coarse_floor": 0.0,
            "coarse_step": True,
            "checkpoint": "sweep",
            "colours": 8,
            "kernel": "native",
            "verify_final_residual": True,
        },
        truth,
        support,
        fixed,
    )


def read(root):
    data = json.loads((root / "CHECKPOINT.json").read_bytes())
    with BlockStore(
        root, data["shape"], data["chunk"], data["identity"], resume=True
    ) as store:
        field = store.read((0, 0, 0), store.shape)
        support = store.read_observed((0, 0, 0), store.shape)
    return data, field, support


class IntegratedBlocks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def stopped_run(self, settings):
        settings.update(checkpoint="block", colours=0, coarse_workers=1)
        settings["identity"].update(
            grid={
                "shape_zyx": settings["shape"],
                "origin_xyz": settings["origin_xyz"],
                "spacing_xyz": settings["spacing_xyz"],
            },
            frame="sample",
            voxel_um=1,
            sheet_step=2,
        )
        root = self.root / "source"
        path = root / "CHECKPOINT.json"
        core.solve_blocks(
            root, **settings, stop=lambda: bool(json.loads(path.read_bytes())["chunks"])
        )
        run = root / "RUN.json"
        run.write_text(json.dumps({"identity": settings["identity"]}))
        pins = {
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "run_sha256": hashlib.sha256(run.read_bytes()).hexdigest(),
        }
        return root, pins

    def test_interrupted_inventory_must_match_visit_order(self):
        from sprezzatura.migration import archive, rollback

        settings, *_ = problem((4, 4, 8))
        settings["coarse_factor"] = None
        settings["order"].reverse()
        root, pins = self.stopped_run(settings)
        backup = self.root / "archive"
        archive(root, backup, **pins)
        path = backup / "rollback/CHECKPOINT.json"
        data = json.loads(path.read_bytes())
        self.assertEqual(list(data["chunks"]), ["0-0-0"])
        entry = data["chunks"].pop("0-0-0")
        old = path.parent / entry["path"]
        entry["path"] = old.name.replace("0-0-0.", "0-0-1.")
        old.rename(path.parent / entry["path"])
        data["chunks"]["0-0-1"] = entry
        path.write_text(json.dumps(data))
        pins["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report = backup / "MIGRATION.json"
        report.write_text(
            json.dumps({**json.loads(report.read_bytes()), "source": pins})
        )
        for operation, source in ((archive, path.parent), (rollback, backup)):
            target = self.root / f"invalid-{operation.__name__}"
            with (
                self.subTest(operation=operation),
                self.assertRaisesRegex(ValueError, "inventory"),
            ):
                operation(source, target, **pins)
            self.assertFalse(target.exists())

    def test_restored_coarse_checkpoint_resumes(self):
        from sprezzatura.migration import archive, rollback

        settings, *_ = problem()
        root, pins = self.stopped_run(settings)
        backup, target = self.root / "copy", self.root / "restored"
        checkpoint = root / "CHECKPOINT.json"
        archive(root, backup, **pins)
        rollback(backup, target, **pins)
        correction = json.loads(checkpoint.read_bytes())["progress"]["coarse"][
            "correction_file"
        ]
        for name in ("COARSE_OPERATOR.npz", correction):
            self.assertEqual((root / name).read_bytes(), (target / name).read_bytes())
            sidecar = backup / "rollback" / name
            raw = sidecar.read_bytes()
            sidecar.write_bytes(raw + b"?")
            with self.assertRaisesRegex(ValueError, "coarse digest"):
                rollback(backup, self.root / "damaged", **pins)
            self.assertFalse((self.root / "damaged").exists())
            sidecar.write_bytes(raw)
        for folder in (root, target):
            core.solve_blocks(folder, **settings, resume=True)
        np.testing.assert_array_equal(read(root)[1], read(target)[1])
        data = json.loads(checkpoint.read_bytes())
        self.assertGreater(len(data["chunks"]), 1)
        data["chunks"].popitem()
        checkpoint.write_text(json.dumps(data))
        pins["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "inventory"):
            archive(root, self.root / "damaged", **pins)
        self.assertFalse((self.root / "damaged").exists())

    def test_custom_order_requires_matching_traversal(self):
        from sprezzatura.migration import archive, rollback

        settings, *_ = problem((4, 4, 12))
        settings["coarse_factor"] = None
        settings["order"] = [(0, 0, 1), (0, 0, 2), (0, 0, 0)]
        root, pins = self.stopped_run(settings)
        backup = self.root / "archive"
        order = self.root / "order.npy"
        np.save(order, settings["order"][::-1])
        for supplied in (None, order):
            with self.assertRaisesRegex(ValueError, "original order"):
                archive(root, backup, order=supplied, **pins)
            self.assertFalse(backup.exists())
        np.save(order, np.asarray(settings["order"], dtype=">i4", order="F"))
        archive(root, backup, order=order, **pins)
        rollback(backup, self.root / "restored", order=order, **pins)

    def test_cache_refreshes_observations_and_never_caches_exterior_values(self):
        shape = (1, 1, 8)
        state = [0]

        def load(lo, hi):
            dims = tuple(hi - lo)
            xyz = np.zeros((*dims, 3), "f4")
            xyz[..., 0] = 1 + (state[0] >= 2)
            state[0] += 1
            return xyz, np.ones(dims, "f4"), np.ones(dims, bool), {}

        def solve(name, budget):
            state[0] = 0
            output = self.root / name
            result = core.solve_blocks(
                output,
                shape,
                4,
                {"fixture": "refresh"},
                load,
                origin_xyz=(0, 0, 0),
                spacing_xyz=(1, 1, 1),
                order=[(0, 0, 0), (0, 0, 1)],
                halo=1,
                kernel="native",
                prepared_cache_bytes=budget,
                sweeps=3,
                rtol=1e-7,
            )
            return result["prepared_cache_stats"], read(output)[1]

        _, reference = solve("uncached", 0)
        stats, result = solve("warm", 65536)
        np.testing.assert_array_equal(reference, result)
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["builds"], 4)
        self.assertLessEqual(stats["peak_bytes"], 65536)
        stats, result = solve("tiny", 1)
        np.testing.assert_array_equal(reference, result)
        self.assertEqual(stats["peak_bytes"], 0)

    def test_mixed_precision_resumes_with_changed_cache(self):
        settings, _, support, fixed = problem()
        settings.update(dtype="float32", rtol=2e-5)
        first, second = self.root / "cold", self.root / "warm"
        reference = core.solve_blocks(first, **settings)
        core.solve_blocks(second, **settings, on_sweep=lambda event: event.sweep == 1)
        result = core.solve_blocks(
            second, **settings, prepared_cache_bytes=2**20, resume=True, local_workers=2
        )
        self.assertGreater(result["prepared_cache_stats"]["hits"], 0)
        self.assertEqual(result["final_residual"], reference["final_residual"])
        data, field, mask = read(second)
        self.assertEqual(data["identity"]["dtype"], "float32")
        np.testing.assert_array_equal(mask, support)
        np.testing.assert_array_equal(field, read(first)[1])
        pins = np.isfinite(fixed)
        np.testing.assert_array_equal(field[pins], fixed[pins])
        with self.assertRaises((ValueError, RuntimeError)):
            core.solve_blocks(second, **dict(settings, dtype="float64"), resume=True)

    def test_native_restart_crosses_workers_and_never_runs_reference_arithmetic(self):
        options, truth, support, fixed = problem()
        with ExitStack() as stack:
            for name in (
                "solve_field",
                "CoarseSpace",
                "_current_residual",
                "decoded_energy_change_upper",
            ):
                stack.enter_context(
                    patch.object(
                        core,
                        name,
                        side_effect=AssertionError(f"reference path: {name}"),
                    )
                )
            for name in (
                "_FieldOperator",
                "_current_residual",
                "_exact_residual_squared",
                "flux_norm_bounds",
            ):
                stack.enter_context(
                    patch.object(
                        verification,
                        name,
                        side_effect=AssertionError(f"reference verification: {name}"),
                    )
                )
            stack.enter_context(
                patch.object(
                    StencilConstraints,
                    "restrict",
                    side_effect=AssertionError("Python restriction"),
                )
            )
            first, second = self.root / "single", self.root / "resume"
            baseline = core.solve_blocks(first, **options, coarse_workers=1)
            stopped = core.solve_blocks(
                second,
                **options,
                local_workers=3,
                coarse_workers=2,
                on_sweep=lambda event: event.sweep == 1,
            )
            self.assertEqual(stopped["status"], "CHECKPOINTED_STOP")
            resumed = core.solve_blocks(
                second, **options, resume=True, local_workers=2, coarse_workers=3
            )
            self.assertEqual(baseline["final_residual"], resumed["final_residual"])
            self.assertEqual(
                resumed["final_residual"]["arithmetic"], "exact_binary_inputs"
            )
            self.assertEqual(resumed["final_residual"]["max_anchor_error"], 0)
            one, a, seen = read(first)
            two, b, seen_again = read(second)
            self.assertEqual(one["identity"], two["identity"])
            self.assertEqual(
                {k: v["sha256"] for k, v in one["chunks"].items()},
                {k: v["sha256"] for k, v in two["chunks"].items()},
            )
            self.assertEqual(
                one["progress"]["coarse"]["correction_sha256"],
                two["progress"]["coarse"]["correction_sha256"],
            )
            self.assertEqual(two["identity"]["coupled_colour_guard_revision"], 1)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(seen, support)
            np.testing.assert_array_equal(seen_again, support)
            pinned = np.isfinite(fixed)
            np.testing.assert_array_equal(a[pinned], truth[pinned])
            np.testing.assert_allclose(a, truth, rtol=0, atol=1e-5)

    def test_sweep_hook_cannot_change_the_plan_spacing(self):
        spacing = np.ones(3)
        target = np.zeros((1, 1, 2, 3), np.float32)
        target[..., 0] = 1

        def recycle(event):
            spacing[0] = 3
            return False

        status = core.solve_blocks(
            self.root / "spacing",
            (1, 1, 2),
            2,
            {"case": "immutable-spacing"},
            lambda lo, hi: (
                target,
                np.ones((1, 1, 2), np.float32),
                np.ones((1, 1, 2), bool),
                {},
            ),
            origin_xyz=[0, 0, 0],
            spacing_xyz=spacing,
            kernel="native",
            order=[[0, 0, 0]],
            on_sweep=recycle,
            verify_final_residual=True,
        )
        data, field, _ = read(self.root / "spacing")
        self.assertEqual(spacing[0], 3)
        self.assertTrue(status["global_converged"])
        self.assertEqual(data["identity"]["spacing_xyz"], [1, 1, 1])
        np.testing.assert_array_equal(field.ravel(), [0, 1])

    def test_partial_provider_uses_original_group_and_remote_boundary(self):
        from sprezzatura.restrict import restrict

        shape = (1, 1, 8)
        fixed = np.full(shape, np.nan)
        fixed.flat[2:] = [2, 3, 4, 5, 6, 7]

        class Provider:
            verification_stencil = StencilConstraints(
                [[1], [7]], [[1], [1]], shape, targets=[1, 7], groups=[3, 3]
            )
            altered = False

            def __call__(self, *args):
                raise AssertionError("expected native provider")

            def native(self, lo, hi, read_nodes):
                rows = restrict(self.verification_stencil, lo, hi, read_nodes)
                return rows.with_targets(rows.targets + 1) if self.altered else rows

        provider = Provider()
        options = {
            "shape": shape,
            "chunk": 2,
            "identity": {"test": "partial-boundary"},
            "order": [[0, 0, 0]],
            "partial_order": True,
            "origin_xyz": (0, 0, 0),
            "spacing_xyz": (1, 1, 1),
            "fixed": lambda lo, hi: fixed[tuple(map(slice, lo, hi))],
            "constraints": provider,
            "load_observations": lambda lo, hi: (
                np.broadcast_to(np.array([1, 0, 0], "f4"), (*tuple(hi - lo), 3)),
                np.ones(tuple(hi - lo), "f4"),
                np.ones(tuple(hi - lo), bool),
                {},
            ),
            "kernel": "native",
            "verify_final_residual": True,
        }
        root = self.root / "partial"
        with (
            patch.object(
                verification, "_FieldOperator", side_effect=AssertionError("PyTorch")
            ),
            patch.object(
                verification,
                "_exact_residual_squared",
                side_effect=AssertionError("Python"),
            ),
        ):
            for limit in (4096, 0):
                with patch.object(core, "_EXACT_VERIFY_NODES", limit):
                    status = core.solve_blocks(root, **options, resume=not limit)
                check = status["final_residual"]
                self.assertFalse(status["global_converged"])
                self.assertTrue(check["converged"])
                self.assertEqual(check["scope"], "saved_owned_free_node_equations")
                self.assertEqual(check["anchors"], 0)
                # b-A*x0 = [-1, 2 + 1/2], with x0=0 only at the owned nodes.
                self.assertAlmostEqual(check["reference_norm"], np.sqrt(7.25))
                self.assertLess(check["residual_norm"], 1e-8)
            provider.altered = True
            with self.assertRaisesRegex(ValueError, "verification stencil"):
                core.solve_blocks(root, **options, resume=True)

    def test_measured_large_grid_never_uses_pytorch(self):
        options, truth, _, _ = problem((16, 17, 17), 9)
        options.update(sweeps=1, preconditioner="amg")
        root = self.root / "interval"
        with patch.object(
            verification,
            "_FieldOperator",
            side_effect=AssertionError("PyTorch residual"),
        ):
            status = core.solve_blocks(root, **options)
        check = status["final_residual"]
        self.assertEqual(check["arithmetic"], "outward_enclosure")
        self.assertEqual(check["checked_blocks"], len(options["order"]))
        self.assertGreaterEqual(check["residual_norm_upper"], check["residual_norm"])
        self.assertEqual(check["max_anchor_error"], 0)
        metadata, x, _ = read(root)
        self.assertEqual(metadata["progress"]["solver"]["preconditioner"], "amg")
        np.testing.assert_allclose(x, truth, rtol=0, atol=1e-5)

    def test_refuse_persisted_counter_overflow_or_tampered_coarse_generation(self):
        settings, *_ = problem()
        settings.update(checkpoint="block", colours=0, coarse_workers=1)
        root = self.root / "refuse"
        checkpoint = root / "CHECKPOINT.json"

        def stop():
            return bool(json.loads(checkpoint.read_bytes())["chunks"])

        status = core.solve_blocks(root, **settings, stop=stop)
        self.assertEqual(status["status"], "CHECKPOINTED_STOP")
        before = checkpoint.read_bytes()
        for name in ("first_exact_sweep", "nonconverged_solves"):
            data = json.loads(before)
            data["progress"][name] = 2**64 + 1
            raw = json.dumps(data).encode()
            checkpoint.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "counter"):
                core.solve_blocks(root, **settings, resume=True)
            self.assertEqual(checkpoint.read_bytes(), raw)
        checkpoint.write_bytes(before)
        with self.assertRaisesRegex(ValueError, "checkpoint identity"):
            core.solve_blocks(root, **settings, resume=True, coarse_direct_limit=0)
        generation = root / json.loads(before)["progress"]["coarse"]["correction_file"]
        generation.write_bytes(generation.read_bytes() + b"?")
        with self.assertRaises((ValueError, EngineError)):
            core.solve_blocks(root, **settings, resume=True)
        self.assertEqual(checkpoint.read_bytes(), before)

    def test_retargeted_host_symlink_is_resolved_before_each_admission(self):
        link = self.root / "engine.so"
        link.symlink_to(Path(os.environ["WF_SOLVER_LIBRARY"]).resolve())
        with patch.dict(os.environ, WF_SOLVER_LIBRARY=str(link)):
            original = core.native_solver_identity("cpu", probe=False)
            replacement = self.root / "replacement.so"
            replacement.write_bytes(b"not a library")
            link.unlink()
            link.symlink_to(replacement)
            changed = core.native_solver_identity("cpu", probe=False)
            self.assertNotEqual(original["engine_sha256"], changed["engine_sha256"])
            self.assertEqual(changed["engine_sha256"], changed["library_sha256"])
            with self.assertRaises(EngineError):
                core.native_solver_identity("cpu")

    def test_host_replacement_by_provider_never_commits(self):
        settings, *_ = problem()
        root = self.root / "switched"
        changed = self.root / "different.so"
        changed.write_bytes(b"wrong engine")
        load = settings["load_observations"]

        def switch(lo, hi):
            os.environ["WF_SOLVER_LIBRARY"] = str(changed)
            return load(lo, hi)

        with patch.dict(os.environ), self.assertRaisesRegex(EngineError, "changed"):
            core.solve_blocks(root, **dict(settings, load_observations=switch))
        self.assertEqual(
            json.loads((root / "CHECKPOINT.json").read_bytes())["chunks"], {}
        )


if __name__ == "__main__":
    unittest.main()
