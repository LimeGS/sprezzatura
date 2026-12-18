import unittest

from tools.repo.check import GROUPS, commands, plan, suites


class PilotChecks(unittest.TestCase):
    def test_documentation_regressions_run_in_both_pilots(self):
        for group in ("check-fast", "verify-pilot"):
            self.assertIn("docs-audit-test", GROUPS[group])
        self.assertEqual(
            commands(None, None, None)["docs-audit-test"], ["make", "docs-audit-test"]
        )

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

    def test_oracle_inputs_also_build_the_solver(self):
        for path in ("tests/fixtures/oracle/coupled.rows", "components/core/test.py"):
            with self.subTest(path=path):
                self.assertTrue({"native", "oracle"} <= set(plan([path])))

    def test_deleted_cli_is_not_packaged(self):
        from tools.packaging.packages import ROOT

        self.assertFalse((ROOT / "components/cli").exists())
