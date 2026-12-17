"""Track native replacements without upgrading a spelling match to parity."""

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class NativeInventory(unittest.TestCase):
    def test_dispatch_and_historical_checks(self):
        from tools.qualification.native_routes import audit

        report = audit()
        self.assertEqual(
            report["counts"],
            {
                "retired": 4,
                "unmapped": 8,
                "alternative": 17,
                "same_path": 31,
            },
        )
        rows = report["operations"]
        self.assertEqual(sum(row["queue_start"] for row in rows.values()), 7)
        self.assertEqual(len({row["historical_check"] for row in rows.values()}), 60)
        self.assertFalse(rows["wf.prepared_verify"]["queue_start"])
        self.assertIn(
            ["prepared build", "verify"], rows["wf.prepared_verify"]["continuations"]
        )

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
