import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from studio.tools import operation_replay
from studio.tools.operation_replay import indexed, report, stable_preflight, web_routes


class ReplayTests(unittest.TestCase):
    def test_reviewed_routes_reject_drift_in_either_matrix(self):
        routes = operation_replay.reviewed_routes()
        self.assertEqual(len(routes), 60)
        self.assertEqual(routes["scroll surface"], "wf.scroll_surface")
        with TemporaryDirectory() as tmp:
            altered = Path(tmp) / "altered.csv"
            altered.write_bytes(operation_replay.BASE_MATRIX.read_bytes() + b"\n")
            with (
                patch.object(operation_replay, "BASE_MATRIX", altered),
                self.assertRaisesRegex(ValueError, "historical"),
            ):
                operation_replay.reviewed_routes()
            for name in (b"wf.scroll_surface", b"wf.scroll_plan"):
                altered.write_bytes(operation_replay.MATRIX.read_bytes().replace(name, b"wf.unreviewed"))
                with patch.object(operation_replay, "MATRIX", altered), self.assertRaisesRegex(ValueError, "candidate"):
                    operation_replay.reviewed_routes()

    def test_duplicate_or_empty_id(self):
        for names in [["a", "a"], [""]]:
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                indexed([{"id": name} for name in names], "id")

    def test_web_binding_is_required(self):
        tools = {"operations": {"description": "GET /v1/operations"}}
        schema = 'list: { method: "get", path: "/v1/operations" }'
        with self.assertRaisesRegex(ValueError, "generated client route"):
            web_routes(tools, schema, {"Catalog": '"other"'})
        with self.assertRaisesRegex(ValueError, "generated client route"):
            web_routes(tools, schema.replace("get", "post"), {"Catalog": '"list"'})
        with self.assertRaisesRegex(ValueError, "wrong MCP path"):
            web_routes(
                {"operations": {"description": "GET /v1/other"}},
                schema,
                {"Catalog": '"list"'},
            )

    def test_preflight_keeps_storage_policy(self):
        def storage(free, required):
            return stable_preflight(
                {
                    "errors": [
                        {
                            "code": "INSUFFICIENT_STORAGE",
                            "reason_details": {
                                "free_bytes": free,
                                "required_bytes": required,
                            },
                        }
                    ]
                }
            )

        self.assertEqual(storage(101, 200), storage(102, 200))
        self.assertNotEqual(storage(101, 200), storage(101, 201))
        with self.assertRaises(ValueError):
            storage(-1, 200)

    def fixture(self):
        ops = {i: {"invocation": [str(i)], "module": None} for i in range(59)}
        rows = {i: {"rejections": {}, "dispatch": {}} for i in ops}
        for i, outcome in enumerate(
            ["INVALID_PLAN"] * 45 + ["INPUT_REQUIRED"] * 25 + ["MESH_SOURCE_REQUIRED"] + ["QUEUED_AND_REPLAYED"] * 12
        ):
            row = rows[i % 59]
            row["dispatch"][str(i)] = outcome
            row["rejections"][str(i)] = "REJECTED"
        ops["wf.scroll_surface"] = {"invocation": ["scroll", "surface"], "module": None}
        rows["wf.scroll_surface"] = {
            "dispatch": {"stage:wf.scroll_plan": "QUEUED_AND_REPLAYED"},
            "rejections": {"stage:wf.scroll_plan": "STAGE_PARAMETER_NOT_ALLOWED"},
        }
        return ops, rows

    def test_host_coverage_cannot_qualify(self):
        ops, rows = self.fixture()
        data = report("digest", ops, rows)
        self.assertFalse(data["qualified"])
        for key in ["science", "container_execution", "browser"]:
            self.assertEqual(data[key], "NOT_RUN")

    def test_extension_cannot_substitute_for_historical_operation(self):
        ops, rows = self.fixture()
        result = report("digest", ops, rows)
        self.assertEqual(len(result["operations"]), 59)
        self.assertEqual(set(result["extensions"]), {"wf.scroll_surface"})
        rows["wf.scroll_surface"]["dispatch"].clear()
        with self.assertRaisesRegex(ValueError, "stage replay"):
            report("digest", ops, rows)
        del ops["wf.scroll_surface"], rows["wf.scroll_surface"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report("digest", ops, rows)

    def test_incomplete_replay(self):
        ops, rows = self.fixture()
        del rows[0]["rejections"]["0"]
        with self.assertRaisesRegex(ValueError, "no dispatch"):
            report("digest", ops, rows)
        del rows[0]["dispatch"]["0"]
        with self.assertRaisesRegex(ValueError, "route count"):
            report("digest", ops, rows)
        del rows[0]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report("digest", ops, rows)
