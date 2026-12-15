"""Check dependency receipts and the installed CUDA adapter in the CPU science lock."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ci import check_slim_cuda as cuda
from tools.qualification import golden_cpu as golden


class InstalledDependencies(unittest.TestCase):
    def test_graph_separates_source_extras_from_installed_distributions(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            manifest = work / "pyproject.toml"
            manifest.write_text(
                """[build-system]
requires = ["build-tool"]
[project]
name = "demo"
version = "2"
dependencies = ["zlib", "alpha @ file:///private/location"]
[project.optional-dependencies]
cpu = []
gpu = ["accelerator"]
"""
            )
            source = golden.declared_dependencies(work)
            self.assertEqual(
                source["pyproject_sha256"],
                hashlib.sha256(manifest.read_bytes()).hexdigest(),
            )
            self.assertEqual(source["optional"], {"cpu": [], "gpu": ["accelerator"]})
            self.assertEqual(source["build"], ["build-tool"])
            self.assertTrue(source["base"][0].startswith("alpha"))
            dist = SimpleNamespace(
                name="demo",
                version="3",
                requires=[
                    'accelerator; extra == "gpu"',
                    "lib @ https://user:secret@example.org/archive",
                ],
            )
            with patch.object(golden.metadata, "distributions", return_value=[dist]):
                summary = golden.dependency_graph(work, {"baseline": {"cli": source}})
                with self.assertRaises(FileExistsError):
                    golden.dependency_graph(work, {})
            self.assertEqual(summary["installed"], [("demo", "3")])
            info = summary["dependency_graph"]
            raw = (work / info["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), info["sha256"])
            self.assertEqual(info["requires_dist_entries"], 2)
            self.assertNotIn(b"secret", raw)
            self.assertNotIn(b"private/location", raw)
            graph = json.loads(raw)
            self.assertEqual(graph["declared"]["baseline"]["cli"]["version"], "2")
            self.assertIn('extra == "gpu"', graph["installed"][0]["requires_dist"][0])


class InstalledCudaAdapter(unittest.TestCase):
    """Exercise the candidate wheel without loading CuPy or the legacy solver."""

    def setUp(self):
        for name in ("winding_field.flattening.flatboi", "cupy"):
            self.assertNotIn(name, sys.modules)
            sys.modules[name] = None
            self.addCleanup(sys.modules.pop, name, None)

        import numpy as np
        from winding_field.flattening import slim_cuda

        self.enterContext(patch.dict(os.environ))
        os.environ.pop("WINDING_SLIM_BACKEND", None)
        self.admit = self.enterContext(
            patch("winding_field.native_patches.admit_memory")
        )
        self.runtime = {
            "backend": "cuda-resident",
            "precision": "float64",
            "recipe": "cuda-resident-fp64-v1",
        }
        self.enterContext(
            patch.object(slim_cuda, "identity", return_value=self.runtime)
        )
        self.solve = self.enterContext(patch.object(slim_cuda, "solve", autospec=True))
        self.solve.return_value = {
            "uv": np.array([[1, 1], [0, 1], [1, 0]], dtype=np.float64),
            "energies": np.array([17.0, 9.0, 8.0]),
            "iterations": 2,
            "converged": True,
            "setup_s": 0.1,
            "iteration_s": 0.2,
        }
        self.vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        self.faces = [[0, 1, 2]]
        self.seed = np.array([[9, -3.5], [7, -3.5], [9, -4]], dtype=np.float32)

    def solve_chart(self):
        solver, identity, _ = cuda.installed_backend()
        return cuda.solve_chart(
            solver,
            identity,
            self.vertices,
            self.faces,
            self.seed,
            iterations=7,
            tolerance=1e-8,
        )

    def test_direct_solve_uses_local_fp64_coordinates_and_restores_origin(self):
        import numpy as np

        original = self.seed.copy()
        uv, receipt = self.solve_chart()
        self.admit.assert_called_once_with(1920, phase="CUDA SLIM host topology")
        self.solve.assert_called_once()
        vertices, faces, seed = self.solve.call_args.args
        self.assertEqual(vertices, self.vertices)
        self.assertEqual(faces, self.faces)
        self.assertEqual(
            self.solve.call_args.kwargs, {"iterations": 7, "tolerance": 1e-8}
        )
        self.assertEqual(seed.dtype, np.float64)
        np.testing.assert_array_equal(seed, [[2, 0.5], [0, 0.5], [2, 0]])
        np.testing.assert_array_equal(self.seed, original)
        self.assertEqual(uv.dtype, np.float64)
        np.testing.assert_array_equal(uv, [[8, -3], [7, -3], [8, -4]])
        self.assertEqual(
            cuda.validate(original.tolist(), uv.tolist(), receipt)["final_energy"], 8
        )
        self.assertEqual(
            (receipt["steps"], receipt["faces"], receipt["charts"]), (2, 1, 1)
        )
        self.assertEqual(
            (receipt["setup_seconds"], receipt["iteration_seconds"]), (0.1, 0.2)
        )

    def test_rejects_unexpected_runtime_before_solving(self):
        for field, value in (
            ("backend", "cpu"),
            ("precision", "float32"),
            ("recipe", "other"),
        ):
            with (
                self.subTest(field=field),
                patch.dict(self.runtime, {field: value}),
                self.assertRaisesRegex(ValueError, "unexpected runtime identity"),
            ):
                self.solve_chart()
        self.solve.assert_not_called()

    def test_rejects_incomplete_or_nonfinite_energy_history(self):
        for energies in ([17, 8], [17, float("nan"), 8]):
            with self.subTest(energies=energies):
                self.solve.return_value["energies"] = energies
                with self.assertRaisesRegex(ValueError, "invalid CUDA energy history"):
                    self.solve_chart()

    def test_checks_native_uv_before_broadcast_or_dtype_promotion(self):
        uv = self.solve.return_value["uv"]
        for invalid in (uv.astype("float32"), uv[:, :1]):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                self.solve.return_value["uv"] = invalid
                with self.assertRaisesRegex(
                    ValueError, "CUDA output changed support or precision"
                ):
                    self.solve_chart()

    def test_solver_failure_propagates_without_fallback(self):
        self.solve.side_effect = RuntimeError("device lost")
        with self.assertRaisesRegex(RuntimeError, "device lost"):
            self.solve_chart()
        self.solve.assert_called_once()


if __name__ == "__main__":
    unittest.main()
