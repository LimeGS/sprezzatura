import tempfile
import unittest
from pathlib import Path

from tools.check import plan
from tools.packages import prepare_cli


class PilotChecks(unittest.TestCase):
    def test_affected_deduplicates(self):
        jobs = plan(["engine/one", "engine/two", "studio/client"])
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertTrue({"native", "oracle", "host", "catalog"} <= set(jobs))
        self.assertIn("oracle", plan(["unexpected"]))

    def test_build_rejects_drifted_requirement(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "pyproject.toml").write_text(
                ' [project]\ndependencies=["winding-field"]\n'
            )
            with self.assertRaises(ValueError):
                prepare_cli(p)
