import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from tools.qualification.isolated_products import installed_bytes


class InstalledBytes(unittest.TestCase):
    def test_installed_size_accounts_for_scripts_but_excludes_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp).resolve() / "env"
            site = prefix / "lib"
            site.mkdir(parents=True)
            (prefix / "bin").mkdir()
            (prefix / "bin/python").write_bytes(b"interpreter")
            (prefix / "bin/tool").write_bytes(b"run")
            (site / "module.py").write_bytes(b"pass")
            dist = Mock(files=["module.py", "../bin/tool"], locate_file=site.joinpath)
            self.assertEqual(installed_bytes(dist, prefix), 7)

    def test_reject_empty_duplicate_or_external_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp).resolve() / "env"
            prefix.mkdir()
            (prefix / "module.py").touch()
            (prefix.parent / "external").touch()
            (prefix / "link").symlink_to("module.py")
            for files in (
                None,
                [],
                ["module.py", "./module.py"],
                ["../external"],
                ["link"],
            ):
                with self.subTest(files=files), self.assertRaises(ValueError):
                    installed_bytes(
                        Mock(files=files, locate_file=prefix.joinpath), prefix
                    )
