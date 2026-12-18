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

ROOT = Path(__file__).resolve().parents[3]


def artifact(path):
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class PreparedStorage(unittest.TestCase):
    def test_installed_mesh_notebook(self):
        notebook = ROOT / "python/sprezzatura/examples/prepared_mesh.ipynb"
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
                    code
                    + "\nassert surface['last_stage'] == 'mesh' and surface['result']['faces'] > 0",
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

    def test_spill_archive_windows_preserve_full_order_and_normals(self):
        from sprezzatura import _constraint_spill as spill
        from sprezzatura import prepared
        from winding_field.global_residual import verify

        rng = np.random.default_rng(823)
        shape = (3, 4, 6)
        n = 49
        slots = rng.integers(0, np.prod(shape), size=(n, 6))
        coeff = rng.integers(-4, 5, size=(n, 6)) / 4
        slots[0, 1] = slots[0, 0]
        coeff[0, :2] = [0.25, 0.75]
        labels = rng.integers(-1, 5, n)
        labels[labels == 4] = 2**62
        weights = rng.uniform(0.2, 1.2, n)
        weights[::7] = 0
        coeff[8] = 0  # Positive-weight, exterior-only members must still be centered.
        labels[7:9] = 2
        arrays = {
            "nodes": np.asfortranarray(slots, dtype=">u8"),
            "coefficients": np.asfortranarray(coeff, dtype=">f8"),
            "weights": weights,
            "targets": rng.normal(size=n),
            "groups": labels,
            "shape_zyx": shape,
        }
        rows = StencilConstraints(**arrays)
        source = io.BytesIO()
        np.savez_compressed(source, **arrays)
        loaded = prepared._admit_constraints(source, True)
        self.assertTrue(
            all(
                isinstance(x, np.memmap) and not x.flags.writeable
                for x in loaded.values()
            )
        )
        # Only two source rows fit in a validation/projection window.
        with patch.object(spill, "_SLOTS", 12):
            paged = spill.SpillConstraints(loaded, shape, 1024)
        self.assertEqual(paged.step, 2)
        self.assertEqual(rows.constant_gauge(float), paged.constant_gauge(float))
        self.assertEqual(
            list(prepared._stencils(rows.restrict((0, 0, 0), shape, self.fail), 1024)),
            list(prepared._stencils(paged, 1024, spill=True)),
        )
        field = rng.normal(size=shape)
        pins = np.full(shape, np.nan)
        pins.flat[::11] = field.flat[::11]

        def crop(data):
            def read(lo, hi):
                return data[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))]

            return read

        def observe(lo, hi):
            region = tuple(np.subtract(hi, lo))
            return (
                np.zeros((*region, 3), "f4"),
                np.ones(region, "f4"),
                np.ones(region, bool),
                {},
            )

        fixed = crop(pins)
        normal = paged.verifier(field, prepared._anchors(fixed, shape, True), 2)
        args = (shape, 2, [1, 2, 3], crop(field), observe)
        expected = []
        actual = []
        original = verify(
            *args, fixed=fixed, constraints=rows.restrict, regions=expected
        )
        with patch.dict(sys.modules, {"scipy": None, "scipy.sparse": None}):
            streamed = verify(
                *args, fixed=fixed, constraint_normal=normal, regions=actual
            )
        self.assertEqual(streamed, original)
        self.assertEqual(actual, expected)
        with self.assertRaisesRegex(ValueError, "single independent"):
            verify(*args, constraints=rows.restrict, constraint_normal=normal)
        with self.assertRaisesRegex(ValueError, "streamed constraint residual"):
            verify(*args, constraint_normal=lambda *_: np.nan)

    def test_spill_projection_matches_csr_without_scipy(self):
        from scipy.sparse import csr_matrix
        from sprezzatura._constraint_spill import SpillConstraints

        rng = np.random.default_rng(509)
        shape = (2, 3, 6)
        nodes = rng.integers(0, np.prod(shape), (83, 16))
        coeff = rng.integers(-4, 5, nodes.shape) / 4
        # The first row sums to 1 in column order, 0 in original slot order.
        coeff[:3] = 0
        nodes[0, :4], coeff[0, :4] = [2, 0, 1, 2], [0.25, 1, 1, 0.75]
        nodes[1, :2], coeff[1, :2] = [3, 3], [1, -1]
        arrays = {
            "nodes": np.asfortranarray(nodes, dtype=">u8"),
            "coefficients": coeff,
            "shape_zyx": shape,
            "targets": rng.normal(size=len(nodes)),
            "weights": np.ones(len(nodes)),
            "groups": np.full(len(nodes), -1),
        }
        arrays["targets"][0] = 0
        paged = SpillConstraints(arrays, shape, 100)
        nodes, coeff, _, targets, _ = StencilConstraints(**arrays).canonical_rows()
        field = rng.normal(size=np.prod(shape))
        field[:3] = [2**54, -(2**54), 1]
        # Test complete, partial and empty interiors, including empty CSR rows.
        for lo, hi in [((0, 0, 0), shape), ((0, 1, 2), (2, 3, 4)), (shape, shape)]:
            ids = np.r_[0, 2, 1, rng.permutation(len(nodes))]
            xyz = np.stack(np.unravel_index(nodes[ids], shape), axis=-1)
            inside = ((xyz >= lo) & (xyz < hi)).all(axis=-1)
            row, slot = np.nonzero(inside & (coeff[ids] != 0))
            csr = csr_matrix(
                (coeff[ids][row, slot], (row, nodes[ids][row, slot])),
                shape=(len(ids), field.size),
            )
            outside = np.where(inside, 0.0, coeff[ids] * field[nodes[ids]])
            expected = csr @ field - (targets[ids] - outside.sum(axis=1))
            if hi == shape and lo != shape:
                self.assertEqual(expected[0], 1)
            with patch.dict(sys.modules, {"scipy": None, "scipy.sparse": None}):
                if not csr.nnz:
                    with patch.object(np, "argsort", side_effect=AssertionError):
                        page, residual = paged._project(ids, lo, hi, field)
                else:
                    page, residual = paged._project(ids, lo, hi, field)
            np.testing.assert_array_equal(
                page.rows, np.repeat(np.arange(len(ids)), np.diff(csr.indptr))
            )
            np.testing.assert_array_equal(page.indices, csr.indices)
            self.assertEqual(page.data.tobytes(), csr.data.tobytes())
            self.assertEqual(residual.tobytes(), expected.tobytes())

    def test_spill_gauge_and_malformed_inputs(self):
        from sprezzatura import _constraint_spill as spill
        from sprezzatura import prepared
        from sprezzatura.restrict import UnreliableGauge

        shape = (2, 2, 2)

        def load(coefficients, groups=(-1, -1), budget=8):
            source = io.BytesIO()
            np.savez_compressed(
                source,
                nodes=[[0, 1], [1, 2]],
                coefficients=coefficients,
                shape_zyx=shape,
                groups=groups,
                targets=0,
                weights=[1],
            )
            with patch.object(spill, "_SLOTS", 2):
                return spill.SpillConstraints(
                    prepared._admit_constraints(source, True), shape, budget
                )

        uncertain = [1.0, -1 + 2**-52]
        with self.assertRaises(UnreliableGauge):
            load([uncertain, [1, -1]]).constant_gauge(float)
        self.assertTrue(load([uncertain, [1, 0]]).constant_gauge(float))
        self.assertFalse(load([[1, 0], [0, 1]], [4, 4]).constant_gauge(float))
        self.assertTrue(load([[1, 0], [1, 1]], [4, 4]).constant_gauge(float))
        with self.assertRaisesRegex(ValueError, "row budget"):
            load([[1, 0], [1, 1]], [4, 4], budget=0)
        with (
            np.errstate(over="ignore"),
            self.assertRaisesRegex(ValueError, "invalid quadratic diagonal"),
        ):
            load([[1e280, 1], [1, 1]])
        with self.assertRaisesRegex(ValueError, "invalid stencil weights/groups"):
            load([[1, 0], [1, 1]], [-1, -2])

    def test_spill_zip_io_is_bounded(self):
        from zipfile import ZipExtFile, ZipFile

        from sprezzatura import prepared

        original = ZipExtFile.read

        def read(member, n=-1):
            self.assertTrue(0 <= n <= 65536)
            return original(member, n)

        data = io.BytesIO()
        width = 16384
        np.savez_compressed(
            data,
            nodes=np.zeros((3, width), "i8"),
            coefficients=np.zeros((3, width), "f8"),
            shape_zyx=[2, 2, 2],
            weights=1,
            targets=0,
            groups=[-1] * 3,
        )
        with patch.object(ZipExtFile, "read", read):
            arrays = prepared._admit_constraints(data, True)
        self.assertEqual(arrays["nodes"].shape, (3, width))
        broken = io.BytesIO()
        with ZipFile(data) as src, ZipFile(broken, "w") as dst:
            for name in src.namelist():
                raw = src.read(name)
                dst.writestr(
                    name,
                    b"\x93NUMPY\x02\x00" + b"\xff" * 4
                    if name == "weights.npy"
                    else raw,
                )
        with self.assertRaisesRegex(ValueError, "oversized constraint NPZ header"):
            prepared._admit_constraints(broken, True)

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

    def test_spilled_run_never_materializes_archive_or_full_restriction(self):
        resident = sp.PreparedRun(self.path, self.root / "resident").execute(
            "build", 128
        )
        with (
            patch.object(StencilConstraints, "load", side_effect=AssertionError),
            patch.object(StencilConstraints, "restrict", side_effect=AssertionError),
        ):
            paged = sp.PreparedRun(self.path, self.run, spill_rows=True)
            paged.execute("build", 1)
            complete = paged.execute("resume", 128)
            self.assertEqual(complete, paged.execute("verify"))
        for key in ("plan", "verification", "generation_sha256"):
            self.assertEqual(complete[key], resident[key])
        self.assertEqual(complete["field"]["sha256"], resident["field"]["sha256"])

    def test_check_grid_budget_before_opening_observations(self):
        for shape, spill, reason in (
            ((32, 32, 64), False, "191488 > 131072"),
            ((256, 256, 257), True, "16842752 > 16777216"),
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
                ROOT / "studio/tests/standalone/native_observation.py",
                self.run,
                log,
                self.path,
                hashlib.sha256(binary.read_bytes()).hexdigest(),
            ],
            text=True,
        )
        result = json.loads(observation)
        self.assertEqual(result["state"], expected, observation)
        if expected == "FAILED":
            self.assertEqual(result["error"], "invalid native checkpoint")

    def _reference_cli(self, python, action, iterations=None, *flags):
        command = [
            python,
            "-I",
            "-B",
            "-m",
            "winding_field",
            "prepared",
            action,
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
            *flags,
        ]
        if iterations is not None:
            command.extend(["--native-iterations", str(iterations)])
        return json.loads(subprocess.check_output(command))

    def test_cross_frontend(self):
        from sprezzatura import commands

        # The Studio adapter reads the historical publication protocol. Keep
        # its installed producer separate from the current SDK workspace.
        python = os.environ["SPREZZATURA_PREPARED_REFERENCE_PYTHON"]
        first = self._reference_cli(python, "build", 1)
        self.assertFalse(first["converged"])
        self.assertNotIn("field", first)
        self._observe_in_studio(first, "PAUSED")
        reference = self._reference_cli(
            python, "resume", 128, "--native-workers", "2", "--native-spill-rows"
        )
        self._observe_in_studio(first, "FAILED")
        self._observe_in_studio(reference, "COMPLETE")
        self.assertTrue(reference["verification"]["global_converged"])
        self.assertEqual(reference["verification"]["fixed_storage_max_error"], 0)
        self.assertEqual(reference["verification"]["observed_nodes"], 71)
        self.assertEqual(reference, self._reference_cli(python, "verify"))

        workspace = self.root / "sdk"
        session = sp.PreparedRun(self.path, workspace)
        paused = session.execute("build", 1)
        self.assertEqual(paused["status"], "PAUSED")
        self.assertFalse((workspace / "field").exists())
        complete = session.execute("resume", 128)
        self.assertEqual(complete["status"], "COMPLETE")
        self.assertEqual(complete, session.execute("verify"))
        whole = sp.PreparedRun(self.path, self.root / "whole").execute("build", 128)
        self.assertEqual(whole["result"], complete["result"])
        streamed = commands.prepared_verify(output=workspace, chunk=3).data["streamed"]
        self.assertTrue(streamed["global_converged"])
        self.assertEqual(streamed["max_anchor_error"], 0)
        self.assertEqual(streamed["observed_nodes"], 71)
        data = workspace / "field/data"
        field = np.load(data / "field.npy", allow_pickle=False)
        mask = np.load(data / "observed.npy", allow_pickle=False)
        np.testing.assert_array_equal(mask, self.mask)
        np.testing.assert_allclose(
            field[self.mask], self.x[self.mask], rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(
            mask, np.load(reference["field"]["mask"]["path"], allow_pickle=False)
        )
        historical = np.load(reference["field"]["path"], allow_pickle=False)
        np.testing.assert_allclose(field, historical, rtol=0, atol=1e-10)
        if receipt := os.environ.get("SPREZZATURA_CROSS_FRONTEND_RECEIPT"):
            with Path(receipt).open("x") as out:
                json.dump(
                    {
                        "reference": {
                            key: reference[key]
                            for key in (
                                "binary_sha256",
                                "implementation_sha256",
                                "generation_sha256",
                                "verification",
                            )
                        }
                        | {"field_sha256": reference["field"]["sha256"]},
                        "sdk": {
                            "module": artifact(Path(sp.prepared.__file__)),
                            "library": artifact(
                                Path(os.environ["SPREZZATURA_LIBRARY"])
                            ),
                            "field": artifact(data / "field.npy"),
                            "mask": artifact(data / "observed.npy"),
                            "verification": streamed,
                            "max_abs_error": float(np.max(abs(field - self.x))),
                            "max_abs_vs_historical": float(
                                np.max(abs(field - historical))
                            ),
                        },
                    },
                    out,
                    allow_nan=False,
                )

    def test_masked_free_node(self):
        # Only the masked corner is free. Its three forward edges disagree.
        target = np.zeros((*self.shape, 3), "f4")
        target[0, 0, 0, 0] = 1
        weights = np.ones(self.shape, "f4")
        weights[0, 0, 1] = 3
        fixed = np.zeros(self.shape)
        fixed.flat[0] = np.nan
        del self.cfg["constraints"]
        for name, values in (
            ("target", target),
            ("weights", weights),
            ("fixed", fixed),
        ):
            path = self.root / f"{name}.npy"
            np.save(path, values)
            entries = self.cfg if name == "fixed" else self.cfg["observations"]
            entries[name] = artifact(path)
        self.path.write_text(json.dumps(self.cfg))
        reference = self._reference_cli(
            os.environ["SPREZZATURA_PREPARED_REFERENCE_PYTHON"], "build", 128
        )
        workspace = self.root / "sdk"
        result = sp.PreparedRun(self.path, workspace).execute("build", 128)
        self.assertEqual(result["status"], "COMPLETE")
        self.assertTrue(reference["verification"]["global_converged"])
        # X spacing 2 gives target 1. Edge weights (2,1,1) give -1/2;
        # zeroing the masked weight would give (1.5,0.5,0.5) and -3/5.
        fixed.flat[0] = -0.5
        data = workspace / "field/data"
        for field, mask in (
            (data / "field.npy", data / "observed.npy"),
            (reference["field"]["path"], reference["field"]["mask"]["path"]),
        ):
            np.testing.assert_array_equal(np.load(mask, allow_pickle=False), self.mask)
            np.testing.assert_allclose(
                np.load(field, allow_pickle=False), fixed, rtol=0, atol=1e-10
            )

    def test_historical_mesh(self):
        """Run with the paired historical SDK and CLI that expose extract()."""
        from sprezzatura.surfaces import extract
        from winding_field.surface_sources import FieldSource
        from winding_field.surface_workflow import run_surfaces

        first = self._reference_cli(sys.executable, "build", 1)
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
        from winding_field.cli import main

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
