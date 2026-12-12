"""Check dependency receipts with the packaging version in the science lock."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import golden_cpu as golden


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


if __name__ == "__main__":
    unittest.main()
