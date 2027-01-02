"""Exercise the installed arrays SDK in a fresh environment with NumPy only."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sprezzatura import (
    EngineError,
    PreparedRun,
    checkpoint,
    commands,
    global_residual,
    migration,
)
from sprezzatura.restrict import StencilConstraints, UnreliableGauge, prepare_nodes


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Standalone(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shape = (2, 3, 5)

    def test_isolation(self):
        for name in (
            "field_store",
            "block_solver",
            "constraint_templates",
            "field_sources",
            "field_constraints",
            "winding_field",
            "torch",
            "scipy",
        ):
            self.assertIsNone(find_spec(name), name)

    def test_restriction(self):
        plan = prepare_nodes(self.shape, 2, np.array([29, 1, 29]))
        np.testing.assert_array_equal(plan.order, [1, 0, 2])
        np.testing.assert_array_equal(plan.local, [1, 1, 1])
        self.assertFalse(plan.order.flags.writeable)
        rows = StencilConstraints([[0, 0, 29]], [[0.25, 0.75, -1]], self.shape)
        self.assertFalse(rows.constant_gauge(np.float64))
        live = np.array([2.0])
        result = rows.restrict((0, 0, 0), (1, 1, 1), lambda _: live)
        live.fill(4)
        np.testing.assert_array_equal(result.matrix.data, [1])
        np.testing.assert_array_equal(result.targets, [2])
        np.testing.assert_array_equal(result._exterior_values, [2])
        with self.assertRaises(ValueError):
            StencilConstraints([[1, 1]], [[1.0, 2**-54]], self.shape)
        with self.assertRaises(UnreliableGauge):
            StencilConstraints([[1, 2]], [[1, -1 + 2**-52]], self.shape).constant_gauge(
                float
            )

    def test_prepared_and_global(self):
        target = np.zeros((*self.shape, 3), dtype=np.float32)
        target[..., 0] = 1
        weights = np.ones(self.shape, dtype=np.float32)
        mask = np.ones(self.shape, bool)
        mask.flat[0] = False
        pins = np.full(self.shape, np.nan)
        pins.flat[0] = 0
        slots = {
            "nodes": [[0, 4], [5, 9]],
            "coefficients": [[1, -1], [1, -1]],
            "shape_zyx": self.shape,
            "weights": 1,
            "targets": -4,
            "groups": [91, 91],
        }
        field = np.broadcast_to(np.arange(5.0), self.shape).copy()

        def crop(data):
            return lambda lo, hi: data[
                tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
            ]

        def observe(lo, hi):
            return (
                crop(target)(lo, hi),
                crop(weights)(lo, hi),
                crop(mask)(lo, hi),
                {},
            )

        def verify(observations):
            return global_residual.verify(
                self.shape,
                2,
                np.ones(3),
                crop(field),
                observations,
                crop(pins),
                StencilConstraints(**slots).restrict,
                1e-10,
                None,
                None,
                [],
            )

        report = verify(observe)
        self.assertTrue(report["global_converged"])
        self.assertEqual(report["observed_nodes"], 29)
        field.flat[-1] += 0.5
        self.assertFalse(verify(observe)["global_converged"])
        with self.assertRaisesRegex(ValueError, "receipts"):
            verify(lambda lo, hi: (*observe(lo, hi)[:3], {"source": "bad"}))

    def test_edge_rows_numpy_python_parity(self):
        from sprezzatura import FieldProblem, problem

        shape = (2, 3, 5)
        n = int(np.prod(shape))
        big = sys.float_info.max * 0.75
        grads = tuple(
            (
                big if i in (0, 1) else (i % 5) * 0.25 - 0.5,
                -1.0 if i == 3 else (1.0 if i == 3 + shape[2] else (i % 3) * 0.5),
                (i % 4) * 0.125,
            )
            for i in range(n)
        )
        weights = tuple(big if i in (0, 1) else 1.0 + (i % 7) * 0.25 for i in range(n))
        spacing = (1.0, 2.0, 3.0)
        prob = FieldProblem(
            shape_zyx=shape,
            spacing_xyz_um=spacing,
            gradients_xyz=grads,
            weights=weights,
            anchors=((0, 0.0), (n - 1, 1.5)),
            pairs=((0, n - 1, 0.5),),
        )
        raw_np = prob.prepared()
        with patch.object(problem, "_numpy", return_value=None):
            raw_py = prob.prepared()
        self.assertEqual(raw_np, raw_py)

        # Halo crop with first > 0, count < len(gradients), storage_shape != shape
        g_crop = np.asarray(grads, dtype=np.float64).reshape(*shape, 3)[0:2, 1:3, 0:5]
        w_crop = np.asarray(weights, dtype=np.float64).reshape(shape)[0:2, 1:3, 0:5]
        halo_kwargs = {
            "first": 5,
            "count": 5,
            "storage_shape": (2, 2, 5),
        }
        np_lines = list(
            problem.edge_rows(
                shape, g_crop.reshape(-1, 3), w_crop.ravel(), spacing, **halo_kwargs
            )
        )
        with patch.object(problem, "_numpy", return_value=None):
            py_lines = list(
                problem.edge_rows(
                    shape, g_crop.reshape(-1, 3), w_crop.ravel(), spacing, **halo_kwargs
                )
            )
        self.assertEqual(np_lines, py_lines)

        # Cancellation, subnormal, and target underflow match across paths
        for g_bad, sp_bad in (
            (((5e-324, 0.0, 0.0), (0.0, 0.0, 0.0)), (1.0, 1.0, 1.0)),
            (
                ((sys.float_info.min, 0.0, 0.0), (-sys.float_info.min * 0.5, 0.0, 0.0)),
                (1.0, 1.0, 1.0),
            ),
            (
                ((sys.float_info.min, 0.0, 0.0), (sys.float_info.min, 0.0, 0.0)),
                (1e-20, 1.0, 1.0),
            ),
        ):
            with self.assertRaises(ValueError):
                list(problem.edge_rows((1, 1, 2), g_bad, (1.0, 1.0), sp_bad))
            with (
                patch.object(problem, "_numpy", return_value=None),
                self.assertRaises(ValueError),
            ):
                list(problem.edge_rows((1, 1, 2), g_bad, (1.0, 1.0), sp_bad))

    def test_grid_budget_before_observations(self):
        root = self.root / "budget"
        root.mkdir()
        observations = {}
        for name in ("target", "weights", "observed"):
            path = root / f"{name}.npy"
            path.write_bytes(b"not-an-npy")
            observations[name] = {"path": path.name, "sha256": pin(path)}
        recipe = root / "recipe.json"
        recipe.write_text(
            json.dumps(
                {
                    "schema": "sprezzatura-native-v1",
                    "frame": "synthetic/budget",
                    "sheet_step": 1.0,
                    "calibration": "analytic",
                    "grid": {
                        "shape_zyx": [32, 32, 64],
                        "origin_xyz": [0, 0, 0],
                        "spacing_xyz": [1, 1, 1],
                    },
                    "observations": observations,
                    "solver": {"mode": "session", "spill_rows": False},
                }
            )
        )
        workspace = root / "run"
        with self.assertRaisesRegex(
            EngineError, "prepared session grid exceeds selected storage profile"
        ):
            PreparedRun(recipe, workspace).execute("build", 1)
        self.assertFalse(workspace.exists())

    def test_archive(self):
        src = self.root / "run"
        src.mkdir()
        (src / ".writer.lock").touch()
        grid = {"shape_zyx": self.shape, "origin_xyz": [0] * 3, "spacing_xyz": [1] * 3}
        source = {"grid": grid, "frame": "sample", "voxel_um": 1, "sheet_step": 2}
        identity = {
            "schema": "winding-block-solve-v1",
            "source_identity": source,
            "shape": self.shape,
            "chunk": 4,
        }
        run = src / "RUN.json"
        run.write_text(json.dumps({"identity": source}))
        manifest = src / "CHECKPOINT.json"
        archive, restored = self.root / "archive", self.root / "restored"
        for padding in (1, 0):
            chunks = {}
            for index, width in enumerate((4, 1)):
                label = f"0-0-{index}"
                chunk = src / f"{label}.g1234.npz"
                np.savez(
                    chunk,
                    delta=np.ones((2, 3, width), "f4"),
                    offset=np.float64(2),
                    observed=np.array([0, 0, 0] if index == 0 else [padding], "u1"),
                )
                chunks[label] = {
                    "path": chunk.name,
                    "sha256": pin(chunk),
                    "bytes": chunk.stat().st_size,
                    "quantization_max": 0,
                }
            manifest.write_text(
                json.dumps(
                    {
                        "identity": identity,
                        "shape": self.shape,
                        "chunk": 4,
                        "progress": {},
                        "chunks": chunks,
                    }
                )
            )
            pins = {"checkpoint_sha256": pin(manifest), "run_sha256": pin(run)}
            if padding:
                with self.assertRaisesRegex(ValueError, "padding"):
                    migration.archive(src, archive, **pins)
                self.assertFalse(archive.exists())
        before = {p.name: p.read_bytes() for p in src.iterdir()}
        read = checkpoint.Writer.read

        def redirect(writer, name, *args):
            if name == chunks["0-0-1"]["path"]:
                os.environ["WF_SOLVER_LIBRARY"] = str(self.root / "missing.so")
            return read(writer, name, *args)

        with patch.dict(os.environ), patch.object(checkpoint.Writer, "read", redirect):
            migration.archive(src, archive, **pins)
            self.assertEqual(
                os.environ["WF_SOLVER_LIBRARY"], str(self.root / "missing.so")
            )
        migration.rollback(archive, restored, **pins)
        for folder in (src, restored):
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)

        # The visit order is neither lexicographic nor recoverable from the
        # partial inventory. Both console operations must pass the supplied NPY.
        order = self.root / "custom order.npy"
        keys = np.array([[0, 0, 1]], dtype="<i8")
        np.save(order, keys)
        identity.update(
            order_sha256=hashlib.sha256(keys).hexdigest(),
            order_scope="partial",
            halo=1,
            sweeps=1,
        )
        data = json.loads(manifest.read_bytes())
        data.update(
            identity=identity,
            chunks={"0-0-1": chunks["0-0-1"]},
            progress={
                "sweep": 1,
                "next_block": 1,
                "completed_sweeps": [{"sweep": 1, "cores": 1}],
            },
        )
        manifest.write_text(json.dumps(data))
        command = Path(sys.executable).with_name("sprezzatura-sdk")
        # Checkpoint commands use the caller's pins without launching a solver.
        env = dict(os.environ, PATH="/nonexistent")
        backup, copy = self.root / "console archive", self.root / "console restore"
        for action, source, target in (
            ("archive", src, backup),
            ("rollback", backup, copy),
        ):
            argv = [
                command,
                action,
                source,
                target,
                "--checkpoint-sha256",
                pin(manifest),
                "--run-sha256",
                pin(run),
            ]
            failed = subprocess.run(argv, env=env, capture_output=True, check=False)
            self.assertEqual(failed.returncode, 1)
            self.assertIn(b"requires the original order", failed.stderr)
            self.assertFalse(target.exists())
            receipt = json.loads(
                subprocess.check_output([*argv, "--order", order], env=env)
            )
            pins = {"checkpoint_sha256": pin(manifest), "run_sha256": pin(run)}
            self.assertEqual(receipt.get("source", receipt), pins)
        for name in ("RUN.json", "CHECKPOINT.json", chunks["0-0-1"]["path"]):
            self.assertEqual((copy / name).read_bytes(), (src / name).read_bytes())

        native = Path(os.environ["WF_SOLVER_LIBRARY"]).with_name("sprezzatura-native")
        native_env = dict(
            env, WF_SOLVER_LIBRARY="/missing", SPREZZATURA_LIBRARY="/missing"
        )
        native_archive = self.root / "native archive"
        restored = self.root / "native restore"
        np.save(order, keys.astype(">u2"))

        def transfer(action, source, target, *extra, success=False):
            result = subprocess.run(
                [
                    native,
                    "sdk",
                    action,
                    source,
                    target,
                    "--checkpoint-sha256",
                    pin(manifest),
                    "--run-sha256",
                    pin(run),
                    *extra,
                ],
                env=native_env,
                capture_output=True,
                check=False,
            )
            if success:
                self.assertEqual(result.returncode, 0, result.stderr)
                return json.loads(result.stdout)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(target.exists())
            return result.stderr

        for action, source, target in (
            ("archive", src, native_archive),
            ("rollback", native_archive, restored),
        ):
            self.assertIn(
                b"requires the original order", transfer(action, source, target)
            )
            locked = src if action == "archive" else source / "rollback"
            with (locked / ".writer.lock").open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertIn(
                    b"in use", transfer(action, source, target, "--order", order)
                )
            receipt = transfer(action, source, target, "--order", order, success=True)
            self.assertEqual(receipt.get("source", receipt), pins)
        self.assertEqual(
            (native_archive / "MIGRATION.json").read_bytes(),
            (backup / "MIGRATION.json").read_bytes(),
        )
        for path in copy.iterdir():
            self.assertEqual(path.read_bytes(), (restored / path.name).read_bytes())

        compressed = self.root / "compressed archive"
        np.save(order, keys.astype("f8"))
        transfer("archive", src, compressed, "--order", order)
        np.save(order, keys)
        entry = data["chunks"]["0-0-1"]
        member = src / entry["path"]
        for padding in (1, 0):
            np.savez_compressed(
                member,
                delta=np.ones((2, 3, 1), "f4", order="F"),
                offset=np.float64(2),
                observed=np.array([padding], "u1"),
            )
            entry.update(sha256=pin(member), bytes=member.stat().st_size)
            manifest.write_text(json.dumps(data))
            if padding:
                self.assertIn(
                    b"padding", transfer("archive", src, compressed, "--order", order)
                )
            else:
                transfer("archive", src, compressed, "--order", order, success=True)

    def test_prepared_cross_frontend_fixture(self):
        root = self.root / "prepared"
        root.mkdir()
        shape = (3, 4, 6)
        target = np.zeros((*shape, 3), dtype=np.float32)
        target[..., 0] = 0.125 + np.arange(6) / 32
        mask = np.ones(shape, bool)
        mask[0, 0, 0] = False
        x = np.broadcast_to(1.125 + np.arange(6) * 0.25 + np.arange(6) ** 2 / 32, shape)
        pins = np.full(shape, np.nan)
        pins.flat[0] = x.flat[0]
        pins.flat[-1] = x.flat[-1]
        for name, data in (
            ("target", target),
            ("weights", np.ones(shape, dtype=np.float32)),
            ("observed", mask),
            ("fixed", pins),
        ):
            np.save(root / (name + ".npy"), data)
        nodes = np.array([[0, 71], [1, 1], [31, 31], [64, 64]])
        coefficients = np.array(
            [[1, -1], [0.25, 0.75], [1, 0], [1, 0]], dtype=np.float64
        )
        targets = np.array([-2.03125, 0.28125, 0.28125, 1.5], dtype=np.float64)
        weights = np.array([3, 2, 5, 7], dtype=np.float64)
        groups = np.array([-1, 4, 4, 4], dtype=np.int64)
        np.savez_compressed(
            root / "stencils.npz",
            nodes=nodes,
            coefficients=coefficients,
            shape_zyx=np.array(shape),
            weights=weights,
            targets=targets,
            groups=groups,
        )

        def artifact(path):
            return {"path": path.name, "sha256": pin(path)}

        config = {
            "schema": "winding-field-run-v1",
            "frame": "synthetic/world",
            "voxel_um": 8.64,
            "sheet_step": 1.0,
            "calibration": "analytic",
            "grid": {
                "shape_zyx": list(shape),
                "origin_xyz": [11, -4, 19],
                "spacing_xyz": [2, 3, 5],
            },
            "observations": {
                name: artifact(root / (name + ".npy"))
                for name in ("target", "weights", "observed")
            },
            "fixed": artifact(root / "fixed.npy"),
            "constraints": artifact(root / "stencils.npz"),
            "execution": {"chunk": 3, "halo": 1, "sweeps": 2},
            "solver": {"rtol": 1e-10},
        }
        recipe = root / "recipe.json"
        recipe.write_text(json.dumps(config))
        workspace = root / "run"
        session = PreparedRun(recipe, workspace)
        paused = session.execute("build", 1)
        self.assertEqual(paused["status"], "PAUSED")
        self.assertFalse((workspace / "field").exists())
        incomplete = session.execute("verify")
        self.assertEqual(incomplete["status"], "PAUSED")
        self.assertEqual(incomplete["reason"], "incomplete")
        self.assertFalse((workspace / "field").exists())
        resumed = session.execute("resume", 128)
        self.assertEqual(resumed["status"], "COMPLETE")
        self.assertTrue(resumed["result"]["converged"])
        self.assertEqual(resumed["result"]["max_anchor_error"], 0)
        self.assertLessEqual(resumed["result"]["iterations"], 128)
        self.assertEqual(session.execute("verify"), resumed)
        field = np.load(workspace / "field/data/field.npy", allow_pickle=False)
        observed = np.load(workspace / "field/data/observed.npy", allow_pickle=False)
        np.testing.assert_array_equal(observed, mask)
        self.assertEqual(int(observed.sum()), 71)
        self.assertGreater(float(target[0, 0, 0, 0]), 0.0)
        np.testing.assert_allclose(field[mask], x[mask], rtol=0, atol=1e-10)
        fixed_mask = np.isfinite(pins)
        np.testing.assert_array_equal(field[fixed_mask], pins[fixed_mask])
        rows = StencilConstraints(
            nodes,
            coefficients,
            shape,
            weights=weights,
            targets=targets,
            groups=groups,
        )
        one_weights = np.ones(shape, dtype=np.float32)

        def crop(data):
            return lambda lo, hi: data[
                tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
            ]

        def observe(lo, hi):
            return (
                crop(target)(lo, hi),
                crop(one_weights)(lo, hi),
                crop(mask)(lo, hi),
                {},
            )

        report = global_residual.verify(
            shape,
            3,
            (2, 3, 5),
            crop(field),
            observe,
            crop(pins),
            rows.restrict,
            1e-10,
            None,
            None,
            [],
        )
        self.assertTrue(report["global_converged"])
        self.assertEqual(report["observed_nodes"], 71)
        self.assertEqual(report["fixed_storage_max_error"], 0.0)
        self.assertLess(report["relative_residual"], 1e-10)

        # Also exercise resident and spilled sprezzatura-native-v1 sessions explicitly.
        for spill in (False, True):
            mode_config = {
                "schema": "sprezzatura-native-v1",
                "frame": "synthetic/world",
                "sheet_step": 1.0,
                "calibration": "analytic",
                "grid": config["grid"],
                "observations": config["observations"],
                "fixed": config["fixed"],
                "constraints": config["constraints"],
                "solver": {"mode": "session", "rtol": 1e-12, "spill_rows": spill},
            }
            mode_recipe = root / f"recipe-spill-{int(spill)}.json"
            mode_recipe.write_text(json.dumps(mode_config))
            mode_ws = root / f"run-spill-{int(spill)}"
            mode_session = PreparedRun(mode_recipe, mode_ws)
            self.assertEqual(mode_session.execute("build", 1)["status"], "PAUSED")
            mode_resumed = mode_session.execute("resume", 128)
            self.assertEqual(mode_resumed["status"], "COMPLETE")
            self.assertTrue(mode_resumed["result"]["converged"])
            self.assertEqual(mode_resumed["result"]["max_anchor_error"], 0)
            verified = mode_session.execute("verify", chunk=3)
            self.assertEqual(verified["status"], "COMPLETE")
            self.assertTrue(verified["streamed"]["global_converged"])
            self.assertEqual(verified["streamed"]["observed_nodes"], 71)
            self.assertEqual(verified["streamed"]["max_anchor_error"], 0)
            mode_field = np.load(mode_ws / "field/data/field.npy", allow_pickle=False)
            np.testing.assert_allclose(mode_field[mask], x[mask], rtol=0, atol=1e-10)
            np.testing.assert_array_equal(mode_field[fixed_mask], pins[fixed_mask])

    def test_prepared_verification_holds_shared_workspace_lease(self):
        root = self.root / "lease"
        root.mkdir()
        shape = (3, 4, 6)
        target = np.zeros((*shape, 3), dtype=np.float32)
        target[..., 0] = 1
        mask = np.ones(shape, bool)

        def artifact(path):
            return {"path": path.name, "sha256": pin(path)}

        paths = {}
        for name, data in (
            ("target", target),
            ("weights", np.ones(shape, dtype=np.float32)),
            ("observed", mask),
        ):
            paths[name] = root / (name + ".npy")
            np.save(paths[name], data)
        config = {
            "schema": "sprezzatura-native-v1",
            "frame": "synthetic/lease",
            "sheet_step": 1.0,
            "calibration": "analytic",
            "grid": {
                "shape_zyx": list(shape),
                "origin_xyz": [0, 0, 0],
                "spacing_xyz": [1, 1, 1],
            },
            "observations": {name: artifact(path) for name, path in paths.items()},
            "solver": {"rtol": 1e-12, "mode": "session"},
        }
        recipe = root / "recipe.json"
        recipe.write_text(json.dumps(config))
        workspace = root / "run"
        session = PreparedRun(recipe, workspace)
        self.assertEqual(session.execute("build", 0)["status"], "PAUSED")
        self.assertFalse((workspace / "field").exists())
        done = session.execute("resume", 1000)
        self.assertEqual(done["status"], "COMPLETE")
        observed = False
        for _ in range(20):
            outcome = []
            started = threading.Event()

            def verify(started=started, outcome=outcome):
                started.set()
                try:
                    outcome.append(commands.prepared_verify(output=workspace, chunk=1))
                except EngineError as error:  # retry only lease collisions
                    outcome.append(error)

            thread = threading.Thread(target=verify)
            thread.start()
            started.wait()
            fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
            try:
                while thread.is_alive():
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except BlockingIOError:
                        observed = True
                        break
                    time.sleep(0.0002)
            finally:
                os.close(fd)
                thread.join()
            self.assertEqual(len(outcome), 1)
            value = outcome[0]
            if observed:
                if isinstance(value, Exception):
                    self.fail(f"verification failed after lease observation: {value}")
                self.assertTrue(value.ok, value.error)
                break
            if isinstance(value, Exception) and "busy" in str(value):
                continue
            if not isinstance(value, Exception):
                self.assertTrue(value.ok)
        self.assertTrue(observed)


if __name__ == "__main__":
    unittest.main()
