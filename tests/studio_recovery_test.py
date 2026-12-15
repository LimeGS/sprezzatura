"""No deployment or Postgres dependencies in the standalone contract checks."""

import copy
import unittest

from tools.studio_recovery import check_refusal


class RefusalTest(unittest.TestCase):
    def setUp(self):
        self.run = {
            "state": "EXITED_NO_RECEIPT",
            "attempt_count": 1,
            "operation_id": "wf.demo",
            "publication_state": "NONE",
            "physical_review": "UNVALIDATED",
            "latest_attempt": {
                "worker_id": "worker",
                "state": "EXITED",
                "exit_code": None,
                "process_identity": {},
                "observation": {"receipts": {}},
            },
        }

    def test_refused_launch(self):
        check_refusal(self.run, [])

    def test_wrong_state_or_publication(self):
        for key, value in (
            ("state", "COMPLETED"),
            ("publication_state", "PUBLISHED"),
            ("operation_id", "wf.run"),
            ("physical_review", "VALIDATED"),
            ("attempt_count", 2),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_refusal(self.run | {key: value}, [])
        with self.assertRaises(RuntimeError):
            check_refusal(self.run, [{"verified": False}])

    def test_launched_or_unclaimed(self):
        for key, value in (
            ("state", "QUEUED"),
            ("worker_id", None),
            ("process_identity", {"pid": 10}),
            ("exit_code", 0),
            ("observation", {"receipts": {"field": {}}}),
        ):
            run = copy.deepcopy(self.run)
            run["latest_attempt"][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_refusal(run, [])
