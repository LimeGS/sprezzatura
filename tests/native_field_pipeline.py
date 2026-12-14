"""Exercise the installed CLI, Core and SDK with the CPU field kernel."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

import numpy as np
from constraint_templates import StencilConstraints
from winding_field.demo import synthetic
from winding_field.field_workflow import run_field, verify_field
from winding_field.surface_sources import FieldSource

LIBRARY = Path(os.environ["WF_SOLVER_LIBRARY"]).resolve(strict=True)
KERNEL = "native-cpu-v1"
SWEEPS = 16


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def fixture(root: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    # An affine field in XYZ on an anisotropic ZYX grid. Pin both end planes.
    shape = (3, 3, 6)
    z, y, x = np.indices(shape)
    truth = 1.125 + x / 2 - 3 * y / 8 + 5 * z / 16
    mask = np.ones(shape, bool)
    mask[1, 1, 2] = False
    inputs = {
        "target": np.broadcast_to(np.array([0.25, -0.125, 0.0625], "f4"), (*shape, 3)),
        "weights": (1 + (x + y + z) % 3).astype("f4"),
        "observed": mask,
        "fixed": np.where((x == 0) | (x == 5), truth, np.nan),
    }
    for name, values in inputs.items():
        np.save(root / (name + ".npy"), values)

    # A difference across the two cores and a group with a common offset of 1.125.
    StencilConstraints(
        [[1, 4], [1, 1], [4, 4], [2, 2]],
        [[1, -1], [0.25, 0.75], [1, 0], [1, 0]],
        shape,
        weights=[3, 2, 5, 7],
        targets=[-1.5, 0.5, 2, 1],
        groups=[-1, 4, 4, 4],
    ).save(root / "stencils.npz")

    def artifact(name: str) -> dict:
        return {"path": name, "sha256": digest(root / name)}

    config = {
        "schema": "winding-field-run-v1",
        "frame": "synthetic/world",
        "voxel_um": 8.64,
        "sheet_step": 1.0,
        "calibration": "analytic",
        "grid": {
            "shape_zyx": shape,
            "origin_xyz": [11, -4, 19],
            "spacing_xyz": [2, 3, 5],
        },
        "observations": {
            key: artifact(key + ".npy") for key in ("target", "weights", "observed")
        },
        "fixed": artifact("fixed.npy"),
        "constraints": artifact("stencils.npz"),
        "execution": {
            "chunk": 3,
            "halo": 2,
            "sweeps": SWEEPS,
            "prepared_cache_bytes": 0,
        },
        "solver": {
            "device": "cpu",
            "dtype": "float64",
            "preconditioner": "jacobi",
            "kernel": "native",
            "rtol": 1e-7,
        },
    }
    recipe = root / "recipe.json"
    recipe.write_text(json.dumps(config))
    return recipe, truth, mask


def decoded(run: Path) -> tuple[np.ndarray, np.ndarray]:
    checkpoint = run / "CHECKPOINT.json"
    config = read(run / "RUN.json")
    geometry = dict(
        config["grid"],
        **{key: config[key] for key in ("frame", "voxel_um", "sheet_step")},
    )
    field = {
        "kind": "chunks",
        "path": str(checkpoint),
        "sha256": digest(checkpoint),
        "support_policy": "observed",
    }
    with FieldSource(field, geometry) as source:
        source.validate(hashes=True)
        return source.read((0, 0, 0), geometry["shape_zyx"])


class FieldPipeline(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def invoke(
        self, *args: str | Path, library: Path = LIBRARY
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", "-m", "winding_field", *args],
            cwd=self.root,
            check=False,
            env={**os.environ, "WF_SOLVER_LIBRARY": str(library)},
            capture_output=True,
            text=True,
        )

    def cli(self, *args: str | Path, expected: int = 0) -> dict:
        result = self.invoke(*args)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def check_solver(self, run: Path, result: dict, count: int) -> dict:
        manifest = read(run / "CHECKPOINT.json")
        identity = manifest["identity"]
        self.assertEqual(identity["kernel"], "native")
        self.assertEqual(identity["device"], "cpu")
        self.assertEqual(identity["dtype"], "float64")
        native = identity["native_solver"]
        self.assertEqual(native["backend"], "native")
        self.assertEqual(native["engine_sha256"], digest(LIBRARY))
        self.assertEqual(native["engine"], "native-blocks-v1")
        self.assertEqual(native["kernel"], KERNEL)
        self.assertEqual(native["library_sha256"], digest(LIBRARY))
        adapter = import_module("sprezzatura.field")
        self.assertEqual(native["adapter_sha256"], digest(Path(adapter.__file__)))
        for receipt in (result, read(run / "STATUS.json")):
            self.assertEqual(receipt["native_solver"], native)
            self.assertEqual(receipt["solver_kernels"], {KERNEL: count})
            self.assertTrue(receipt["local_solves_converged"])
            self.assertFalse(receipt["physical_acceptance"])
        solver = manifest["progress"]["solver"]
        self.assertEqual(solver["kernel"], KERNEL)
        self.assertEqual(solver["scope"], "pre_encoding_local_solve")
        self.assertTrue(solver["converged"])
        return manifest

    def test_verification_rebuilds_the_gauge_from_the_prepared_problem(self):
        recipe, truth, _ = fixture(self.root)
        config = read(recipe)
        config["execution"].update(chunk=6, sweeps=1)
        for boundary in (
            "caller-fixed",
            "natural-zero-gauge",
            "natural-constraint-offset",
        ):
            with self.subTest(boundary=boundary):
                if boundary != "caller-fixed":
                    config.pop("fixed", None)
                if boundary == "natural-constraint-offset":
                    rows = self.root / "absolute.npz"
                    StencilConstraints(
                        [[0]], [[1]], truth.shape, weights=[2], targets=[truth.flat[0]]
                    ).save(rows)
                    config["constraints"] = {"path": rows.name, "sha256": digest(rows)}
                recipe.write_text(json.dumps(config))
                run = self.root / boundary
                run_field(recipe, run)
                result = verify_field(recipe, run)
                pins = (
                    18
                    if boundary == "caller-fixed"
                    else int(boundary == "natural-zero-gauge")
                )
                self.assertEqual(result["free_nodes"], truth.size - pins)
                checkpoint = run / "CHECKPOINT.json"
                saved = read(checkpoint)
                self.assertEqual(saved["identity"]["boundary"], boundary)
                saved["identity"]["boundary"] = (
                    "natural-constraint-offset" if pins else "natural-zero-gauge"
                )
                checkpoint.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "verification boundary"):
                    verify_field(recipe, run)

    def test_synthetic_ct_through_atlas(self) -> None:
        run = self.root / "atlas"
        state = self.cli(
            "run",
            "--source",
            synthetic(self.root / "ct.zarr"),
            "--output",
            run,
            "--cache",
            self.root / "cache",
            "--offline",
            "--reserve-gib",
            "0",
            "--prediction",
            "classical",
            "--seed-stride",
            "4",
            "--device",
            "cpu",
            "--threads",
            "1",
            "--field-kernel",
            "native",
            "--preconditioner",
            "jacobi",
            "--prepared-cache-bytes",
            "0",
            "--field-chunk",
            "64",
            "--sweeps",
            "1",
            "--surface-output",
            "atlas",
            "--until",
            "fibres",
        )
        self.assertIn("fibres", state["stages"])
        self.assertFalse((run / "field").exists())
        auto = self.root / "verified"
        outcome = self.cli(
            "field-converge",
            run,
            "--output",
            auto,
            "--max-sweeps",
            "4",
            "--global-rtol",
            "0.001",
        )
        self.assertEqual(outcome["reason"], "VERIFIED_CONVERGED")
        checkpoint = auto / "field/CHECKPOINT.json"
        identity = read(checkpoint)["identity"]
        self.assertEqual(identity["kernel"], "native")
        self.assertEqual(identity["native_solver"]["library_sha256"], digest(LIBRARY))
        before = digest(checkpoint)
        self.assertEqual(
            self.cli("field-converge", auto, "--resume")["reason"], "VERIFIED_CONVERGED"
        )
        self.assertEqual(digest(checkpoint), before)
        self.assertFalse((run / "field").exists())
        self.cli("field", run, "--offline")
        files = [
            run / name for name in ("RUN.json", "FIELD.json", "field/CHECKPOINT.json")
        ]
        published = [path.read_bytes() for path in files]
        self.assertIn("field", read(files[0])["stages"])
        changed = self.root / "different.so"
        for library in (self.root / "missing.so", changed):
            if library == changed:
                changed.write_bytes(b"changed-library")
            result = self.invoke(
                "resume", run, "--field-sweeps", "3", "--offline", library=library
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual([path.read_bytes() for path in files], published)
        consumer = self.invoke(
            "resume", run, "--offline", library=self.root / "missing.so"
        )
        self.assertEqual(consumer.returncode, 0, consumer.stdout + consumer.stderr)
        state = json.loads(consumer.stdout)
        self.assertEqual(state["status"], "COMPLETE")
        self.assertEqual(state["config"]["field_kernel"], "native")
        self.assertEqual(
            state["stage_dependencies"]["field"]["native_solver"],
            identity["native_solver"],
        )
        receipt = read(run / "FIELD.json")
        self.assertEqual(receipt["status"], "FIELD_READY")
        self.assertGreater(receipt["fibre_constraint_rows"], 0)
        self.assertEqual(
            receipt["checkpoint_sha256"], digest(run / "field/CHECKPOINT.json")
        )
        self.check_solver(run / "field", receipt["solver"], 1)
        atlas = read(run / "FLAT.json")
        self.assertGreater(atlas["covered_faces"], 0)
        self.assertGreater(atlas["charts"], 0)
        self.assertTrue(any((run / "flat").glob("chart-*.png")))
        self.assertFalse(state["physical_acceptance"])

    def test_restart_and_verify(self) -> None:
        recipe, truth, mask = fixture(self.root)
        run = self.root / "resumed"
        whole = self.root / "continuous"
        reference = self.root / "eager"
        eager = self.root / "eager.json"
        config = read(recipe)
        config["solver"]["kernel"] = "eager"
        eager.write_text(json.dumps(config))

        def pause(path: Path, output: Path) -> dict:
            # Stop deterministically after the first core of the second sweep.
            def stop() -> bool:
                checkpoint = output / "CHECKPOINT.json"
                if not checkpoint.exists():
                    return False
                progress = read(checkpoint)["progress"]
                return (progress.get("sweep"), progress.get("next_block")) == (2, 1)

            return run_field(path, output, stop=stop)

        first = pause(recipe, run)
        self.assertEqual(first["status"], "CHECKPOINTED_STOP")
        self.assertEqual(
            (first["sweep"], first["next_block"], first["total_blocks"]), (2, 1, 2)
        )
        self.check_solver(run, first, 3)
        self.assertEqual(pause(eager, reference)["status"], "CHECKPOINTED_STOP")
        # Before convergence the coupling rows affect the field even when the
        # manufactured exact solution also satisfies the gradients alone.
        np.testing.assert_allclose(
            decoded(run)[0], decoded(reference)[0], rtol=0, atol=1e-6
        )
        prior = {
            name: (run / name).read_bytes()
            for name in ("CHECKPOINT.json", "RUN.json", "STATUS.json")
        }
        early = self.cli("prepared", "verify", "--output", run, expected=3)
        self.assertFalse(early["global_converged"])
        bad = self.invoke("prepared", "resume", "--output", run, "--kernel", "eager")
        self.assertEqual(bad.returncode, 2, bad.stderr)
        self.assertIn("differs", bad.stderr)
        for name, data in prior.items():
            self.assertEqual((run / name).read_bytes(), data)

        resumed = self.cli("prepared", "resume", "--output", run)
        complete = self.cli("prepared", "build", "--config", recipe, "--output", whole)
        for result in (resumed, complete):
            self.assertEqual(result["status"], "SWEEP_BUDGET_REACHED")
            self.assertEqual(len(result["completed_sweeps"]), SWEEPS)
        self.assertEqual(resumed["completed_sweeps"], complete["completed_sweeps"])
        saved = self.check_solver(run, resumed, 2 * SWEEPS - 3)
        uninterrupted = self.check_solver(whole, complete, 2 * SWEEPS)
        self.assertEqual(saved["identity"], uninterrupted["identity"])
        self.assertEqual(
            {k: v["sha256"] for k, v in saved["chunks"].items()},
            {k: v["sha256"] for k, v in uninterrupted["chunks"].items()},
        )
        values, observed = decoded(run)
        np.testing.assert_array_equal(values, decoded(whole)[0])
        np.testing.assert_array_equal(observed, mask)
        run_field(eager, reference, resume=True)
        # The checkpoint codec stores float32 deltas around a float64 offset.
        np.testing.assert_allclose(values, decoded(reference)[0], rtol=0, atol=1e-6)
        np.testing.assert_allclose(values, truth, rtol=0, atol=1e-6)
        before = digest(run / "CHECKPOINT.json")
        verified = self.cli("prepared", "verify", "--output", run)
        self.assertTrue(verified["global_converged"])
        self.assertEqual(verified["observed_nodes"], int(mask.sum()))
        self.assertEqual(verified["fixed_storage_max_error"], 0)
        self.assertEqual(verified["checkpoint_sha256"], before)
        self.assertEqual(digest(run / "CHECKPOINT.json"), before)

    def test_prepared_amg_cpu(self) -> None:
        recipe, truth, mask = fixture(self.root)
        config = read(recipe)
        config["solver"]["preconditioner"] = "amg"
        recipe.write_text(json.dumps(config))
        run = self.root / "amg"
        result = self.cli("prepared", "build", "--config", recipe, "--output", run)
        checkpoint = self.check_solver(run, result, 2 * SWEEPS)
        self.assertEqual(checkpoint["identity"]["preconditioner"], "amg")
        values, support = decoded(run)
        np.testing.assert_allclose(values, truth, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(support, mask)
        verified = self.cli("prepared", "verify", "--output", run)
        self.assertTrue(verified["global_converged"])

    def test_fp32_cli_solve_and_cache(self):
        recipe, truth, mask = fixture(self.root)
        config = read(recipe)
        config["solver"]["rtol"] = 2e-5
        recipe.write_text(json.dumps(config))
        fields = []
        for budget in (0, 65536):
            run = self.root / f"run-{budget}"
            result = self.cli(
                "prepared",
                "build",
                "--config",
                recipe,
                "--output",
                run,
                "--dtype",
                "float32",
                "--prepared-cache-bytes",
                str(budget),
            )
            self.assertEqual(
                read(run / "CHECKPOINT.json")["identity"]["dtype"], "float32"
            )
            self.assertTrue(result["local_solves_converged"])
            field, observed = decoded(run)
            np.testing.assert_array_equal(observed, mask)
            np.testing.assert_allclose(field, truth, atol=0.002, rtol=0)
            fields.append(field)
        np.testing.assert_array_equal(*fields)

    def test_explicit_native_never_falls_back(self) -> None:
        recipe, _, _ = fixture(self.root)
        for name, library, flags in (
            ("missing", self.root / "absent.so", []),
            ("float32-amg", LIBRARY, ["--dtype", "float32", "--preconditioner", "amg"]),
            ("cuda-amg", LIBRARY, ["--preconditioner", "amg", "--device", "cuda:0"]),
            (
                "unsupported",
                LIBRARY,
                ["--preconditioner", "amg", "--dtype", "float32", "--device", "cuda:0"],
            ),
        ):
            with self.subTest(name=name):
                run = self.root / name
                result = self.invoke(
                    "prepared",
                    "build",
                    "--config",
                    recipe,
                    "--output",
                    run,
                    *flags,
                    library=library,
                )
                self.assertIn(result.returncode, (1, 2), result.stdout + result.stderr)
                self.assertRegex(result.stderr.lower(), "native|library|wf_solver")
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse((run / "CHECKPOINT.json").exists())


class CheckpointMigration(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.recipe, self.truth, self.mask = fixture(self.root)
        self.old = self.root / "legacy"
        self.new = self.root / "replacement"
        self.checkpoint = self.old / "CHECKPOINT.json"
        self.config = read(self.recipe)
        self.config["solver"]["kernel"] = "eager"
        self.config["execution"]["sweeps"] = 1

    def legacy(self) -> dict:
        self.recipe.write_text(json.dumps(self.config))
        run_field(self.recipe, self.old)
        return read(self.checkpoint)

    def command(self, *args) -> dict:
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "from sprezzatura.cli import main; raise SystemExit(main())",
                *args,
            ],
            cwd=self.root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def test_native_blocks_resume_and_independent_restore(self):
        from sprezzatura.migration import migrate, rollback

        legacy = self.legacy()
        before = {p.name: digest(p) for p in self.old.iterdir()}
        sha = before["CHECKPOINT.json"]
        report = self.command(
            "migrate", self.recipe, self.old, self.new, "--checkpoint-sha256", sha
        )
        self.assertEqual(report, read(self.new / "MIGRATION.json"))
        self.assertEqual(report["source"]["sweeps_completed"], 1)
        self.assertEqual(report["destination"]["sweeps_completed"], 0)
        recipe, field = self.new / "recipe.json", self.new / "field"
        current = read(field / "CHECKPOINT.json")
        self.assertEqual(current["identity"]["kernel"], "native")
        self.assertEqual(current["progress"]["next_block"], 0)
        self.assertEqual(current["progress"]["completed_sweeps"], [])
        self.assertEqual(read(field / "RUN.json")["config_path"], str(recipe))
        self.assertEqual(
            read(field / "STATUS.json")["checkpoint"], str(field / "CHECKPOINT.json")
        )
        self.assertEqual(
            read(recipe)["source_identity"]["warm_start"]["checkpoint_sha256"], sha
        )
        np.testing.assert_array_equal(decoded(field)[0], decoded(self.old)[0])
        np.testing.assert_array_equal(decoded(field)[1], self.mask)
        self.assertEqual(
            verify_field(recipe, field), report["destination"]["verification"]
        )
        with self.assertRaises(FileExistsError):
            migrate(self.recipe, self.old, self.new)
        status = run_field(recipe, field, resume=True)
        self.assertEqual(len(status["completed_sweeps"]), 1)
        self.assertLess(
            verify_field(recipe, field)["residual_l2"],
            report["source"]["verification"]["residual_l2"],
        )
        self.assertEqual({p.name: digest(p) for p in self.old.iterdir()}, before)

        restored = self.root / "restored"
        with self.assertRaises(ValueError):
            rollback(self.new, restored, checkpoint_sha256="0" * 64)
        self.assertFalse(restored.exists())
        self.command("rollback", self.new, restored, "--checkpoint-sha256", sha)
        self.assertEqual(read(restored / "CHECKPOINT.json"), legacy)
        for path in restored.iterdir():
            self.assertEqual(digest(path), before[path.name])
            self.assertFalse(path.samefile(self.old / path.name))
        self.assertEqual(
            run_field(self.recipe, restored, resume=True)["status"],
            "SWEEP_BUDGET_REACHED",
        )
        # The rollback generation is private and pinned even after advancement.
        entry = legacy["chunks"]["0-0-0"]
        (self.new / "rollback" / entry["path"]).write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            rollback(self.new, self.root / "damaged", checkpoint_sha256=sha)
        self.assertFalse((self.root / "damaged").exists())
        self.assertEqual(digest(self.old / entry["path"]), entry["sha256"])

    def test_prepared_fresh_pcg_and_paged_schwarz(self):
        from sprezzatura import Session
        from sprezzatura.migration import migrate
        from sprezzatura.prepared import PreparedRun

        self.legacy()
        field, _ = decoded(self.old)
        for name, controls in (
            ("pcg", {}),
            ("schwarz", {"spill_rows": True, "block_size": 9, "workers": 2}),
        ):
            with self.subTest(name=name):
                root = self.root / name
                report = migrate(
                    self.recipe, self.old, root, target="prepared", **controls
                )
                generation = report["destination"]
                self.assertEqual(generation["iterations"], 0)
                self.assertEqual(
                    generation["problem_file_sha256"], digest(root / "problem.rows")
                )
                raw = Session(
                    root / "problem.rows",
                    root / "field/state",
                    backend="cpu",
                    **controls,
                )
                np.testing.assert_array_equal(raw.snapshot().field, field.ravel())
                self.assertEqual(
                    raw.snapshot().generation_sha256, generation["generation_sha256"]
                )
                runner = PreparedRun(root / "recipe.json", root / "field", **controls)
                self.assertEqual(
                    runner.execute("verify")["verification"], generation["verification"]
                )
                later = runner.execute("resume", 5)
                self.assertEqual(later["iterations"], 5)
                self.assertLess(later["residual_norm"], generation["residual_norm"])
                self.assertEqual(later, runner.execute("resume", 5))
                # The original rollback remains intact even if a native file is damaged.
                state = root / "field/state" / later["generation_sha256"]
                state.write_bytes(b"bad")
                from sprezzatura import EngineError

                with self.assertRaises(EngineError):
                    runner.execute("verify")
                self.assertEqual(
                    digest(root / "rollback/CHECKPOINT.json"), digest(self.checkpoint)
                )

    def test_converged_natural_gauge_publishes_verified_products(self):
        from sprezzatura.migration import migrate
        from sprezzatura.prepared import PreparedRun

        self.config.pop("fixed")
        self.config.pop("constraints")
        target = self.root / "target.npy"
        np.save(target, np.zeros((*self.mask.shape, 3), "f4"))
        self.config["observations"]["target"]["sha256"] = digest(target)
        self.legacy()
        report = migrate(self.recipe, self.old, self.new, target="prepared")
        self.assertTrue(report["destination"]["converged"])
        result = PreparedRun(self.new / "recipe.json", self.new / "field").execute(
            "verify"
        )
        np.testing.assert_array_equal(
            np.load(result["field"]["path"]), np.zeros_like(self.truth)
        )
        np.testing.assert_array_equal(
            np.load(result["field"]["mask"]["path"]), self.mask
        )

    def test_history_budget_and_older_implementation_are_retained(self):
        from field_store import BlockStore, effective_budget
        from sprezzatura.migration import migrate

        legacy = self.legacy()
        # Simulate a prior build with its own module set in both authentic
        # copies. Ordinary resume must continue to reject implementation drift.
        old = legacy["identity"]["source_identity"]
        old["library_sha256"].pop("field_prefetch.py")
        run = read(self.old / "RUN.json")
        run["identity"] = old
        self.checkpoint.write_text(json.dumps(legacy))
        (self.old / "RUN.json").write_text(json.dumps(run))
        with self.assertRaises(ValueError):
            run_field(self.recipe, self.old, resume=True)
        with BlockStore(
            self.old, legacy["shape"], legacy["chunk"], legacy["identity"], resume=True
        ) as store:
            self.assertEqual(store.extend_budget(3, 1), 3)
        report = migrate(self.recipe, self.old, self.new)
        self.assertEqual(report["source"]["sweeps_budget"], 3)
        self.assertEqual(report["destination"]["sweeps_budget"], 1)
        self.assertEqual(effective_budget(self.new / "rollback", 1), 3)
        self.assertEqual(read(self.new / "rollback/RUN.json"), run)
        self.assertNotEqual(
            read(self.new / "field/RUN.json")["identity"]["library_sha256"],
            old["library_sha256"],
        )

    def test_refuse_corruption_partial_sweep_or_wrong_problem(self):
        from sprezzatura.migration import migrate

        original = self.legacy()
        for section, name, value in (
            ("identity", "boundary", "natural-zero-gauge"),
            ("identity", "order_sha256", "0" * 64),
            ("identity", "constraints", "0" * 64),
            ("identity", "sweeps", 2),
            ("identity", "checkpoint_codec_revision", 42),
            ("progress", "next_block", 1),
            ("progress", "source_receipts", {}),
            ("progress", "completed_sweeps", []),
            (
                "progress",
                "completed_sweeps",
                [{"sweep": True, "cores": 2, "max_core_update": 0}],
            ),
            (
                "progress",
                "completed_sweeps",
                [{"sweep": 1, "cores": 2.0, "max_core_update": 0}],
            ),
            ("progress", "coarse", {}),
            ("chunks", "0-0-0", {"path": "../outside", "bytes": 1, "sha256": "a" * 64}),
        ):
            with self.subTest(name=name):
                changed = json.loads(json.dumps(original))
                changed[section][name] = value
                self.checkpoint.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    migrate(self.recipe, self.old, self.new)
                self.assertFalse(self.new.exists())
        self.checkpoint.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "digest"):
            migrate(self.recipe, self.old, self.new, checkpoint_sha256="0" * 64)
        run_path = self.old / "RUN.json"
        pristine = run_path.read_bytes()
        bad = read(run_path)
        bad["identity"]["execution"]["sweeps"] = True
        run_path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "saved run"):
            migrate(self.recipe, self.old, self.new)
        run_path.write_bytes(pristine)
        payload = self.old / original["chunks"]["0-0-0"]["path"]
        payload.write_bytes(b"x" * payload.stat().st_size)
        with self.assertRaisesRegex(ValueError, "digest"):
            migrate(self.recipe, self.old, self.new)
        self.assertFalse(self.new.exists())

    def test_rehashed_bad_anchor_or_mask_is_rejected(self):
        from field_store import BlockStore
        from sprezzatura.migration import migrate

        manifest = self.legacy()
        field, mask = decoded(self.old)
        for name in ("mask", "anchor"):
            invalid = field[:, :, :3].copy()
            support = mask[:, :, :3].copy()
            if name == "mask":
                support[0, 0, 0] = False
            else:
                invalid[0, 0, 0] += 0.5
            with BlockStore(
                self.old,
                manifest["shape"],
                manifest["chunk"],
                manifest["identity"],
                resume=True,
            ) as store:
                store.commit(
                    (0, 0, 0),
                    invalid,
                    manifest["progress"],
                    support,
                    exact_mask=np.ones_like(support),
                )
            with self.assertRaisesRegex(ValueError, "support|anchors"):
                migrate(self.recipe, self.old, self.new)
            self.assertFalse(self.new.exists())

    def test_exclusion_source_change_and_failed_publish(self):
        import fcntl
        from unittest.mock import patch

        from sprezzatura import migration

        self.legacy()
        with (self.old / ".writer.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "in use"):
                migration.migrate(self.recipe, self.old, self.new)
        with self.assertRaises(ValueError):
            migration.migrate(self.recipe, self.old, self.old / "nested")
        self.assertFalse((self.old / "nested").exists())
        with (
            patch(
                "sprezzatura.sweeps._publish", side_effect=OSError("injected failure")
            ),
            self.assertRaisesRegex(OSError, "injected"),
        ):
            migration.migrate(self.recipe, self.old, self.new)
        self.assertFalse(self.new.exists())
        original = self.checkpoint.read_bytes()
        compare = migration._compare

        def disturb(*args):
            compare(*args)
            self.checkpoint.write_bytes(original + b"\n")

        with (
            patch.object(migration, "_compare", side_effect=disturb),
            self.assertRaisesRegex(ValueError, "changed|digest"),
        ):
            migration.migrate(self.recipe, self.old, self.new)
        self.assertFalse(self.new.exists())
        self.assertFalse(list(self.root.glob(".migration-*")))


if __name__ == "__main__":
    unittest.main()
