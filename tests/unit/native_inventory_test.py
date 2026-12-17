"""Track native replacements without upgrading a spelling match to parity."""

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class NativeInventory(unittest.TestCase):
    def test_historical_operations_and_current_paths(self):
        with (ROOT / "records/compatibility.csv").open() as stream:
            original = {
                row["operation_id"]: row["host_path"] for row in csv.DictReader(stream)
            }
        with (ROOT / "records/native-operations.csv").open() as stream:
            review = list(csv.DictReader(stream))
        commands = json.loads((ROOT / "apps/native/catalogue.json").read_text())[
            "commands"
        ]
        native = {" ".join(record["command"]) for record in commands}
        self.assertEqual(len(native), len(commands))
        self.assertEqual(len(review), len(original))
        self.assertEqual(
            {row["historical_id"]: row["historical_path"] for row in review}, original
        )
        for row in review:
            with self.subTest(row=row["historical_id"]):
                proposed = row["native_path_to_review"]
                if proposed:
                    self.assertIn(proposed, native)
                exact = row["historical_path"] in native
                if exact:
                    self.assertEqual(proposed, row["historical_path"])
                self.assertEqual(row["path_match"], "yes" if exact else "no")
                self.assertTrue(row["review_note"].strip())
