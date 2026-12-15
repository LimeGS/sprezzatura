"""Check historical receipts and keep host-only differences separate from qualification."""

import copy
import csv
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.studio.studio_matrix import ROOT, historical, matrix

STUDIO = Path(os.environ.get("STUDIO_B_ROOT", ROOT / "studio"))


class MatrixTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        (self.path / "deploy").mkdir()
        for name in (
            "cli-contract.snapshot.json",
            "workflow-inventory.json",
            "coverage-matrix.csv",
            "runtime-capabilities.json",
            "deploy/cli-image.env",
        ):
            shutil.copy(STUDIO / name, self.path / name)

    def test_historical(self):
        snapshot, coverage = historical(self.path)
        self.assertEqual(55, len(coverage))
        self.assertEqual(len(snapshot["operations"]), len(coverage))

    def test_modified_parser(self):
        path = self.path / "cli-contract.snapshot.json"
        saved = json.loads(path.read_text())
        saved["capture"]["parsers"]["root"]["allow_abbrev"] = False
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "digest"):
            historical(self.path)

    def test_duplicate_coverage(self):
        path = self.path / "coverage-matrix.csv"
        rows = path.read_text().splitlines()
        rows[-1] = rows[1]
        path.write_text("\n".join(rows))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            historical(self.path)

    def test_wrong_image(self):
        path = self.path / "deploy/cli-image.env"
        path.write_text(
            path.read_text().replace("CLI_DIGEST=sha256:", "CLI_DIGEST=sha256:0")
        )
        with self.assertRaisesRegex(ValueError, "image"):
            historical(self.path)

    def test_drift_is_not_qualification(self):
        snapshot, coverage = historical(self.path)
        other = copy.deepcopy(snapshot["operations"])
        first, last = other[0], other[-1]
        old_id = last["operation_id"]
        last["operation_id"] = "wf.new"
        first["parameters"]["offline"]["default"] = True
        data = matrix(snapshot, coverage, {"digest": "test", "operations": other})
        rows = {row["operation_id"]: row for row in csv.DictReader(io.StringIO(data))}
        self.assertEqual(rows[old_id]["host_delta"], "removed")
        self.assertEqual(rows["wf.new"]["host_delta"], "added")
        self.assertEqual(
            rows[first["operation_id"]]["changed_parameters"], "offline(default)"
        )
        for row in rows.values():
            for key in ("C_contract", "C_UI_API_MCP", "C_execution", "C_science"):
                self.assertEqual(row[key], "NOT_RUN")
