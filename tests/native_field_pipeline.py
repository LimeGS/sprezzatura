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


if __name__ == "__main__":
    unittest.main()
