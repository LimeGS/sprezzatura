import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.repo.sources import inspect


class SourceCounts(unittest.TestCase):
    def test_count_is_checked_against_the_selected_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", repo], check=True)
            for i in (1, 2):
                (repo / str(i)).write_text(str(i))
                subprocess.run(["git", "add", str(i)], cwd=repo, check=True)
                tree = subprocess.check_output(
                    ["git", "write-tree"], cwd=repo, text=True
                ).strip()
                self.assertEqual(len(inspect(repo, repo, tree, i)), i)
            with self.assertRaisesRegex(ValueError, "count"):
                inspect(repo, repo, tree, 1)
