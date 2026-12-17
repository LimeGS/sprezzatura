import tempfile
import unittest
from pathlib import Path

from tools.packaging.packages import prepare_cli
from tools.repo.check import plan, suites


class PilotChecks(unittest.TestCase):
    def test_affected_deduplicates(self):
        jobs = plan(["engine/one", "engine/two", "studio/client"])
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertTrue({"native", "oracle", "history", "catalog"} <= set(jobs))
        self.assertIn("oracle", plan(["unexpected"]))

    def test_component_suites_follow_changed_paths(self):
        self.assertEqual(suites(["engine/src/a.cpp", "docs/x.md"]), [])
        self.assertEqual(
            suites(["studio/services/api/a.py", "components/core/src/b.py"]),
            ["core", "lean", "studio"],
        )
        self.assertEqual(suites(["engine/src/solvers/amg.cpp"]), ["lean"])
        self.assertNotIn("native", plan(["docs/guides/operations/native-events.md"]))

    def test_build_rejects_drifted_requirement(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "pyproject.toml").write_text(
                ' [project]\ndependencies=["winding-field"]\n'
            )
            with self.assertRaises(ValueError):
                prepare_cli(p)
