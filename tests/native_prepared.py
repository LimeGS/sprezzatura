"""Installed scientific CLI, SDK, independent global residual and extraction."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sprezzatura as sp
from constraint_templates import StencilConstraints
from sprezzatura.surfaces import extract
from winding_field.cli import main
from winding_field.surface_sources import FieldSource
from winding_field.surface_workflow import run_surfaces


def artifact(path):
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class PreparedStorage(unittest.TestCase):
    def test_installed_mesh_notebook(self):
        notebook = Path(__file__).resolve().parents[1] / "notebooks/prepared_mesh.ipynb"
        cells = json.loads(notebook.read_bytes())["cells"]
        code = "\n\n".join(
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
        )
        # Run the shipped example against the installed wheels, outside the checkout.
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    code + "\nassert surface['status'] == 'MESH_READY'",
                ],
                cwd=directory,
                check=True,
            )

    def test_spill_mask_and_field_match_resident_publications(self):
        from sprezzatura import prepared

        shape = (3, 2, 7)
        mask = np.arange(np.prod(shape)).reshape(shape) % 3 != 0
        weights = np.ones(shape)
        gradients = np.full((*shape, 3), 0.125)

        def load(lo, hi):
            crop = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
            return gradients[crop], weights[crop], mask[crop], None

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(prepared, "_CROP_NODES", 3),
        ):
            root = Path(directory)
            problem = root / "field.rows"
            with problem.open("wb") as out:
                observed = prepared._write(
                    out, (shape, load, None, None), (1, 2, 3), True
                )
            self.assertIsInstance(observed, np.memmap)
            np.testing.assert_array_equal(mask, observed)
            prepared._publish_array(root / "mask.npy", observed, False)
            prepared._publish_array(root / "mask.npy", mask, True)
            for width in (None, 7):
                session = sp.Session(
                    problem,
                    root / str(width),
                    backend="cpu",
                    block_size=width,
                    coarse_factor=2 if width else None,
                    spill_rows=True,
                )
                values = prepared._storage(session.plan.nodes, np.float64, True)
                self.assertIsInstance(values, np.memmap)
                first = prepared._spilled_receipt(session, "solve", values, 0)
                self.assertFalse(first["converged"])
                self.assertEqual(
                    first, prepared._spilled_receipt(session, "verify", values)
                )
                with patch.object(prepared, "_FIELD_BATCH_BYTES", 64):
                    ready = prepared._spilled_receipt(session, "resume-to", values, 160)
                    snap = prepared._spilled_receipt(session, "snapshot", values)
                self.assertTrue(ready["converged"])
                self.assertEqual(
                    snap.pop("generation_sha256"), session.snapshot().generation_sha256
                )
                self.assertEqual(ready, snap)
                resident = session.verify()
                self.assertIsInstance(resident.field, tuple)
                field = root / f"field-{width}.npy"
                prepared._publish_array(field, values.reshape(shape), False)
                prepared._publish_array(
                    field, np.array(resident.field).reshape(shape), True
                )
                values[-1] += 1
                with self.assertRaisesRegex(sp.EngineError, "generation advanced"):
                    prepared._spilled_receipt(session, "snapshot", values)

    def test_reject_large_group_before_expanding_pairs(self):
        from sprezzatura import prepared

        shape = (2, 2, 2)
        size = 2049
        constraints = StencilConstraints(
            (np.arange(size) % 8)[:, None],
            np.ones((size, 1)),
            shape,
            groups=np.zeros(size, dtype=np.int64),
        )
        rows = constraints.restrict((0, 0, 0), shape, self.fail)
        with (
            patch.object(prepared, "combinations", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "2098176 > 2097152"),
        ):
            next(prepared._stencils(rows, 2097152, spill=True))

    def test_spill_contrast_order_coalescing_and_width_after_cancellation(self):
        from sprezzatura import prepared

        shape = (1, 1, 8)
        constraints = StencilConstraints(
            [[4, 7, 1, 7], [0, 2, 4, 5], [6, 6, 6, 6], [6, 6, 6, 6]],
            [[4, 1, 1, 2], [1, 2, 4, 5], [0, 1, 0, 0], [0, 0, 0, 1]],
            shape,
            targets=[2, -1, 1, 1],
            groups=[5, 5, 2, 2],
        )
        rows = constraints.restrict((0, 0, 0), shape, self.fail)
        expected = [(5, "0.5 3 5 1 1 7 3 0 -1 2 -2 5 -5")]
        self.assertEqual(list(prepared._stencils(rows, 2)), expected)
        with patch.object(prepared, "_MAX_STENCIL_TERMS", 5):
            self.assertEqual(list(prepared._stencils(rows, 2, spill=True)), expected)
        with (
            patch.object(prepared, "_MAX_STENCIL_TERMS", 4),
            self.assertRaisesRegex(ValueError, "unsupported constraint width"),
        ):
            list(prepared._stencils(rows, 2, spill=True))
        with self.assertRaisesRegex(ValueError, "row budget"):
            list(prepared._stencils(rows, 1, spill=True))

    def test_rejects_invalid_streamed_fields(self):
        from sprezzatura import prepared

        for record, reason in (
            (b'{"nodes":2}', "missing native field"),
            (b'{"nodes":2,"field":[1,2,3]}', "invalid native field"),
            (b'{"nodes":2,"field":[1,true]}', "invalid native field"),
            (b'{"nodes":2,"field":[1,1e999]}', "invalid native field"),
            (b'{"nodes":2,"field":[1]}', "length differs"),
            (b'{"nodes":2,"field":[1,2,]}', "Expecting value"),
            (b'{"nodes":2,"field":[1,2],"extra":1}', "terminator"),
            (b'{"nodes":2,"field":null,"field":[1,2]}', "duplicate JSON field"),
            (b'{"nodes":2,"field":[1,2]}junk', "terminator"),
            (b'{"nodes":2,"field":[[1],2]}', "invalid native field"),
        ):
            with (
                self.subTest(record=record),
                self.assertRaisesRegex(ValueError, reason),
            ):
                prepared._decode_report(io.BytesIO(record + b"\n"), np.empty(2), False)

    def test_stream_does_not_load_the_entire_receipt(self):
        from sprezzatura import prepared

        class Bounded(io.BytesIO):
            def read(self, size=-1):
                if size < 0 or size > prepared._FIELD_BATCH_BYTES:
                    raise AssertionError("unbounded read")
                return super().read(size)

        expected = np.linspace(-1, 1, 20000)
        stream = Bounded(
            json.dumps(
                {"nodes": len(expected), "field": expected.tolist()},
                separators=(",", ":"),
            ).encode()
            + b"\n"
        )
        values = prepared._storage(len(expected), np.float64, True)
        self.assertEqual(
            prepared._decode_report(stream, values, False), {"nodes": len(expected)}
        )
        np.testing.assert_array_equal(expected, values)


class NativePrepared(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "recipe.json"
        self.run = self.root / "native run"
        self.shape = (3, 4, 6)
        n = 72
        target = np.zeros((*self.shape, 3), dtype="f4")
        target[..., 0] = 0.125 + np.arange(6) / 32
        self.mask = np.ones(self.shape, bool)
        self.mask[0, 0, 0] = False
        self.x = np.broadcast_to(
            1.125 + np.arange(6) * 0.25 + np.arange(6) ** 2 / 32, self.shape
        )
        pins = np.full(self.shape, np.nan)
        pins.flat[0] = self.x.flat[0]
        pins.flat[-1] = self.x.flat[-1]
        for name, data in (
            ("target", target),
            ("weights", np.ones(self.shape, "f4")),
            ("observed", self.mask),
            ("fixed", pins),
        ):
            np.save(self.root / (name + ".npy"), data)
        rows = StencilConstraints(
            [[0, n - 1], [1, 1], [31, 31], [64, 64]],
            [[1, -1], [0.25, 0.75], [1, 0], [1, 0]],
            self.shape,
            weights=[3, 2, 5, 7],
            targets=[-2.03125, 0.28125, 0.28125, 1.5],
            groups=[-1, 4, 4, 4],
        )
        rows.save(self.root / "stencils.npz")
        self.cfg = {
            "schema": "winding-field-run-v1",
            "frame": "synthetic/world",
            "voxel_um": 8.64,
            "sheet_step": 1.0,
            "calibration": "analytic",
            "grid": {
                "shape_zyx": self.shape,
                "origin_xyz": [11, -4, 19],
                "spacing_xyz": [2, 3, 5],
            },
            "observations": {
                name: artifact(self.root / (name + ".npy"))
                for name in ("target", "weights", "observed")
            },
            "fixed": artifact(self.root / "fixed.npy"),
            "constraints": artifact(self.root / "stencils.npz"),
            "execution": {"chunk": 3, "halo": 1, "sweeps": 2},
            "solver": {"rtol": 1e-10},
        }
        self.path.write_text(json.dumps(self.cfg))

    def test_check_grid_budget_before_opening_observations(self):
        for shape, spill, reason in (
            ((32, 32, 64), False, "191488 > 131072"),
            ((64, 64, 129), True, "528384 > 524288"),
        ):
            self.cfg["grid"]["shape_zyx"] = shape
            self.path.write_text(json.dumps(self.cfg))
            run = sp.PreparedRun(self.path, self.run, spill_rows=spill)
            with (
                self.subTest(shape=shape),
                patch("field_sources.NpyObservations", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, reason),
            ):
                run.execute("build", 1)
            self.assertFalse(self.run.exists())

    def test_interrupted_initialization_is_absent_or_resumable(self):
        request = sp.Session._request

        def interrupt(session, action, *args, **kwargs):
            if action == stop_at:
                raise InterruptedError("simulated stop")
            return request(session, action, *args, **kwargs)

        for spill in (False, True):
            with self.subTest(spill=spill):
                output = self.root / f"start-{spill}"
                run = sp.PreparedRun(self.path, output, spill_rows=spill)

                with patch.object(sp.Session, "_request", interrupt):
                    stop_at = "solve"
                    with self.assertRaises(InterruptedError):
                        run.execute("build", 100)
                    self.assertFalse(output.exists())
                    stop_at = "resume-to"
                    with self.assertRaises(InterruptedError):
                        run.execute("build", 100)
                self.assertEqual(run.execute("verify")["iterations"], 0)
                ready = run.execute("resume", 100)
                whole = sp.PreparedRun(self.path, self.root / f"whole-{spill}").execute(
                    "build", 100
                )
                self.assertEqual(ready["generation_sha256"], whole["generation_sha256"])
                self.assertEqual(ready["field"]["sha256"], whole["field"]["sha256"])

    def test_check_constraint_budget_before_core_materializes_the_npz(self):
        path = self.root / "large.npz"
        # Two 16 MiB dense arrays fit comfortably in a small compressed file.
        shape = (131072, 16)
        np.savez_compressed(
            path,
            nodes=np.broadcast_to(np.int64(0), shape),
            coefficients=np.broadcast_to(np.float64(1), shape),
            shape_zyx=self.shape,
            groups=np.full(shape[0], -1),
            weights=1.0,
            targets=0.0,
        )
        self.assertLess(path.stat().st_size, 1 << 20)
        self.cfg["constraints"] = artifact(path)
        self.path.write_text(json.dumps(self.cfg))
        with (
            patch.object(StencilConstraints, "load", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "constraint NPZ"),
        ):
            sp.PreparedRun(self.path, self.run).execute("build", 1)
        self.assertFalse(self.run.exists())

    def test_constraint_headers_bound_normalized_arrays_and_lengths(self):
        from zipfile import ZipFile

        from sprezzatura import prepared

        # Compact input dtypes and two broadcast scalars hide the actual cost.
        data = io.BytesIO()
        np.savez_compressed(
            data,
            nodes=np.zeros((64, 4), dtype="u1"),
            coefficients=np.ones((64, 4), dtype="i1"),
            shape_zyx=self.shape,
            groups=np.full(64, -1, dtype="i1"),
            weights=1,
            targets=0,
        )
        normalized = 8 * (2 * 64 * 4 + 3 * 64 + 3)
        with patch.object(prepared, "_byte_cap", return_value=normalized):
            prepared._admit_constraints(data, False)
            self.assertEqual(StencilConstraints.load(data).shape, self.shape)
        with (
            patch.object(prepared, "_byte_cap", return_value=normalized - 1),
            self.assertRaisesRegex(ValueError, "normalized byte budget"),
        ):
            prepared._admit_constraints(data, False)

        truncated = io.BytesIO()
        with ZipFile(data) as archive, ZipFile(truncated, "w") as dst:
            for name in archive.namelist():
                raw = archive.read(name)
                dst.writestr(name, raw[:-1] if name == "nodes.npy" else raw)
        with self.assertRaisesRegex(ValueError, "invalid constraint NPZ array"):
            prepared._admit_constraints(truncated, True)

    def test_verification_holds_generation_until_publication(self):
        import fcntl

        from winding_field import global_residual

        run = sp.PreparedRun(self.path, self.run)
        original = global_residual.verify

        def probe(*args, **kwargs):
            fd = os.open(self.run / "state", os.O_RDONLY | os.O_DIRECTORY)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            return original(*args, **kwargs)

        with patch.object(global_residual, "verify", probe):
            run.execute("build", 0)
            ready = run.execute("resume", 100)
            self.assertEqual(ready, run.execute("verify"))

    def test_streamed_crops_preserve_bytes_across_all_three_axes(self):
        from sprezzatura import prepared
        from winding_field.field_workflow import load_run_config

        rng = np.random.default_rng(723)
        for key, shape in (("weights", self.shape), ("target", (*self.shape, 3))):
            path = self.root / (key + ".npy")
            np.save(path, np.asfortranarray(rng.uniform(0.125, 2, shape).astype(">f8")))
            self.cfg["observations"][key] = artifact(path)
        self.path.write_text(json.dumps(self.cfg))
        cfg = load_run_config(self.path)
        shape, loader, fixed, stencils = prepared._load(cfg, False)
        spacing = cfg["grid"]["spacing_xyz"]
        reference = io.BytesIO()
        prepared._write(reference, (shape, loader, fixed, stencils), spacing, False)
        for budget in (1, 4, 13, 40):
            with (
                self.subTest(budget=budget),
                patch.object(prepared, "_CROP_NODES", budget),
            ):

                def bounded(lo, hi, budget=budget):
                    self.assertLessEqual(np.prod(np.subtract(hi, lo)), 8 * budget)
                    self.assertNotEqual(tuple(np.subtract(hi, lo)), shape)
                    return loader(lo, hi)

                stream = io.BytesIO()
                mask = prepared._write(
                    stream, (shape, bounded, fixed, stencils), spacing, True
                )
                self.assertEqual(reference.getvalue(), stream.getvalue())
                np.testing.assert_array_equal(self.mask, mask)

    def _observe_in_studio(self, receipt, expected):
        # Isolate the adapter from all scientific packages. Only the runtime
        # identity envelope is synthetic. The on-disk publications and the
        # receipt come from the installed SDK and real native executable.
        binary = Path(shutil.which("sprezzatura-native"))
        log = self.root / "stdout.log"
        log.write_text(json.dumps(receipt, allow_nan=False))
        observation = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-S",
                Path(__file__).with_name("native_observation.py"),
                self.run,
                log,
                self.path,
                hashlib.sha256(binary.read_bytes()).hexdigest(),
            ],
            text=True,
        )
        self.assertEqual(json.loads(observation)["state"], expected, observation)

    def test_cross_frontend(self):
        command = [
            sys.executable,
            "-I",
            "-m",
            "winding_field",
            "prepared",
            "build",
            "--config",
            self.path,
            "--output",
            self.run,
            "--engine",
            "native",
            "--native-block-size",
            "8",
            "--native-coarse-factor",
            "2",
            "--native-iterations",
            "1",
        ]
        first = json.loads(subprocess.check_output(command))
        self.assertFalse(first["converged"])
        self.assertNotIn("field", first)
        self._observe_in_studio(first, "PAUSED")
        opts = {"block_size": 8, "coarse_factor": 2}
        run = sp.PreparedRun(self.path, self.run, **opts)
        mesh = self.root / "surface"
        with self.assertRaisesRegex(ValueError, "converged field"):
            extract(run, mesh, levels=[1.7])
        self.assertFalse(mesh.exists())
        resumed = sp.PreparedRun(
            self.path, self.run, workers=2, spill_rows=True, **opts
        ).execute("resume", 128)
        self._observe_in_studio(first, "FAILED")
        self._observe_in_studio(resumed, "COMPLETE")
        self.assertTrue(resumed["verification"]["global_converged"])
        self.assertEqual(resumed["verification"]["fixed_storage_max_error"], 0)
        self.assertEqual(resumed["verification"]["observed_nodes"], 71)
        self.assertEqual(
            resumed, sp.PreparedRun(self.path, self.run, **opts).execute("verify")
        )
        whole = sp.PreparedRun(self.path, self.root / "whole", **opts).execute(
            "build", 128
        )
        self.assertEqual(whole["generation_sha256"], resumed["generation_sha256"])
        self.assertEqual(whole["field"]["sha256"], resumed["field"]["sha256"])
        with FieldSource(resumed["field"], resumed["geometry"]) as src:
            field, mask = src.read([0, 0, 0], self.shape)
            np.testing.assert_allclose(
                field[self.mask], self.x[self.mask], rtol=0, atol=1e-10
            )
            np.testing.assert_array_equal(mask, self.mask)
        request = self.root / "surface.json"
        request.write_text(
            json.dumps(
                {
                    "schema": "winding-surfaces-v1",
                    "field": resumed["field"],
                    "geometry": resumed["geometry"],
                    "levels": [1.7],
                }
            )
        )
        pointer = self.run / "state" / "CURRENT"
        before = pointer.read_bytes()
        alias = self.root / "alias"
        alias.symlink_to(self.run, target_is_directory=True)
        for invalid in (self.run, self.run / "state" / "mesh", alias / "mesh"):
            with (
                self.subTest(path=invalid),
                self.assertRaisesRegex(ValueError, "workspace"),
            ):
                extract(run, invalid, levels=[1.7])
        stopped = extract(run, mesh, levels=(1.7,), stop=lambda: True)
        self.assertEqual(stopped["status"], "CHECKPOINTED_STOP")
        self.assertFalse((mesh / "MESH.json").exists())
        surface = run_surfaces(request, mesh, resume=True, render=False)
        self.assertEqual(surface["status"], "MESH_READY")
        self.assertGreater(surface["levels"][0]["faces"], 0)
        self.assertEqual(extract(run, mesh, levels=[1.7], resume=True), surface)
        self.assertFalse(surface["physical_acceptance"])
        self.assertEqual(pointer.read_bytes(), before)
        if receipt := os.environ.get("SPREZZATURA_PREPARED_RECEIPT"):
            with Path(receipt).open("x") as out:
                json.dump(
                    {
                        "shape_zyx": self.shape,
                        "max_abs_error": float(
                            np.max(abs(field[self.mask] - self.x[self.mask]))
                        ),
                        "verification": resumed["verification"],
                        "generation_sha256": resumed["generation_sha256"],
                        "field_sha256": resumed["field"]["sha256"],
                        "faces": surface["levels"][0]["faces"],
                        "implementation_sha256": resumed["implementation_sha256"],
                        "binary_sha256": resumed["binary_sha256"],
                    },
                    out,
                    indent=2,
                    allow_nan=False,
                )

    def test_identity_and_damage(self):
        run = sp.PreparedRun(self.path, self.run)
        ready = run.execute("build", 100)
        self.assertTrue(ready["converged"])
        pointer = self.run / "state" / "CURRENT"
        before = pointer.read_bytes()
        with patch(
            "sprezzatura.prepared._implementation",
            return_value={"implementation": "modified"},
        ):
            for action, budget in (("resume", 101), ("verify", None)):
                with self.assertRaisesRegex(ValueError, "implementation"):
                    run.execute(action, budget)
        self.assertEqual(before, pointer.read_bytes())
        self.cfg["grid"]["origin_xyz"][0] += 1
        self.path.write_text(json.dumps(self.cfg))
        with self.assertRaisesRegex(ValueError, "changed"):
            run.execute("resume", 101)
        self.assertEqual(before, pointer.read_bytes())
        self.cfg["grid"]["origin_xyz"][0] -= 1
        self.path.write_text(json.dumps(self.cfg))
        Path(ready["field"]["path"]).write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "product differs"):
            run.execute("verify")
        (self.root / "weights.npy").write_bytes(b"altered")
        with self.assertRaises(ValueError):
            run.execute("resume", 101)
        self.assertEqual(before, pointer.read_bytes())

    def test_gauge_and_options(self):
        for k in ("constraints", "fixed"):
            del self.cfg[k]
        self.path.write_text(json.dumps(self.cfg))
        with redirect_stderr(io.StringIO()):
            for flags in (
                ["--native-iterations", "1"],
                ["--engine", "native", "--prefetch"],
                ["--engine", "native", "--maxiter", "1", "--native-iterations", "1"],
            ):
                self.assertEqual(
                    main(
                        [
                            "prepared",
                            "build",
                            "--config",
                            str(self.path),
                            "--output",
                            str(self.run),
                            *flags,
                        ]
                    ),
                    2,
                )
                self.assertFalse(self.run.exists())
        run = sp.PreparedRun(self.path, self.run)
        output = run.execute("build", 100)
        self.assertTrue(output["converged"])
        np.testing.assert_allclose(
            np.load(output["field"]["path"]), self.x - 1.125, rtol=0, atol=1e-10
        )

    def test_constraint_offset(self):
        self.cfg.pop("fixed")
        np.save(self.root / "target.npy", np.zeros((*self.shape, 3), "f4"))
        self.cfg["observations"]["target"] = artifact(self.root / "target.npy")
        for name, groups in (("direct", [-1]), ("group", [4, 4])):
            with self.subTest(name=name):
                k = len(groups)
                rows = StencilConstraints(
                    [[0], [1]][:k],
                    [[1], [2]][:k],
                    self.shape,
                    weights=[2, 1][:k],
                    targets=[5, 10][:k],
                    groups=groups,
                )
                rows.save(self.root / (name + ".npz"))
                self.cfg["constraints"] = artifact(self.root / (name + ".npz"))
                self.path.write_text(json.dumps(self.cfg))
                run = sp.PreparedRun(self.path, self.root / name)
                ready = run.execute("build", 128)
                self.assertTrue(ready["verification"]["global_converged"])
                np.testing.assert_allclose(
                    np.load(ready["field"]["path"]), 5, rtol=0, atol=1e-9
                )
                self.assertEqual(ready, run.execute("verify"))

    def test_saved_wrapper(self):
        self.path.write_text(
            json.dumps(
                {
                    "schema": "winding-field-cli-request-v1",
                    "request": self.cfg,
                    "output": "bound",
                    "sources": {},
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "original prepared"):
            sp.PreparedRun(self.path, self.run).execute("build", 0)
        self.assertFalse(self.run.exists())

    def test_input_mutation(self):
        solve = sp.Session.solve

        def changed(session, *args, **kwargs):
            result = solve(session, *args, **kwargs)
            observed = np.load(self.root / "observed.npy", mmap_mode="r+")
            observed.flat[0] = True
            observed.flush()
            return result

        with (
            patch.object(sp.Session, "solve", changed),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            sp.PreparedRun(self.path, self.run).execute("build", 128)
        self.assertFalse(list(self.run.glob("*.npy")))

    def test_amg_from_recipe(self):
        self.cfg.pop("constraints")
        self.cfg["solver"]["preconditioner"] = "amg"
        self.path.write_text(json.dumps(self.cfg))
        run = sp.PreparedRun(self.path, self.run)
        with (
            patch("sprezzatura.prepared._load") as loader,
            self.assertRaisesRegex(ValueError, "resident"),
        ):
            sp.PreparedRun(self.path, self.run, spill_rows=True).execute("build", 0)
        loader.assert_not_called()
        start = run.execute("build", 0)
        self.assertEqual(start["plan"]["method"], "amg-pcg")
        done = run.execute("resume", 100)
        self.assertTrue(done["verification"]["global_converged"])
        self.assertEqual(done, run.execute("verify"))
        np.testing.assert_allclose(
            np.load(done["field"]["path"]), self.x, rtol=0, atol=1e-9
        )

    def test_group_contrasts(self):
        # Deliberately inconsistent targets and nonuniform weights require actual
        # group centering; verification uses the original constraint operator.
        rows = StencilConstraints(
            [[1], [15], [66], [70]],
            [[1], [1], [1], [1]],
            self.shape,
            weights=[2, 5, 7, 0],
            targets=[1, -2, 0.5, 8],
            groups=[11] * 4,
        )
        rows.save(self.root / "group.npz")
        self.cfg["constraints"] = artifact(self.root / "group.npz")
        self.path.write_text(json.dumps(self.cfg))
        ready = sp.PreparedRun(self.path, self.run).execute("build", 100)
        self.assertTrue(ready["converged"])
        self.assertLess(ready["verification"]["relative_residual"], 1e-10)


if __name__ == "__main__":
    unittest.main()
