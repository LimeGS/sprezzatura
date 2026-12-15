"""In-process workflow from Python through libsprezzatura (SPREZZATURA_LIBRARY).

Usage: python3 tests/integration/workflow_sdk.py SCRATCH_DIR
Needs only the standard library and the sprezzatura package on the path.
"""

import json
import os
import shutil
import sys
import threading
import time
import unittest
from pathlib import Path

from sprezzatura import EngineError, commands, workflow

SCRATCH = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else Path("workflow-sdk")


class WorkflowSdk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)
        os.chdir(SCRATCH)

    def test_catalogue_and_typed_commands_agree(self):
        # SDK-104: one typed function per catalogue command, with every option.
        import inspect

        listed = workflow.catalogue()["commands"]
        self.assertGreaterEqual(len(listed), 60)
        for entry in listed:
            name = "_".join(entry["command"]).replace("-", "_")
            name = name + "_" if name in ("import", "global") else name
            function = getattr(commands, name)
            if name == "wfrows":
                continue
            params = inspect.signature(function).parameters
            for option, spec in entry["options"].items():
                key = option.replace("-", "_")
                self.assertIn(key, params, f"{name} lacks {option}")
                required = params[key].default is inspect.Parameter.empty
                self.assertEqual(required, spec["required"], f"{name} {option}")
        self.assertRegex(workflow.identity(), "^[0-9a-f]{64}$")

    def test_demo_run_status_and_mapping_config(self):
        # SDK-105: a run in process with a mapping configuration and the executable's codes.
        demo = commands.demo(output="demo")
        self.assertEqual(demo.code, 0)
        self.assertEqual(demo.data["status"], "COMPLETE")
        self.assertEqual(commands.status(output="demo/run").data["status"], "COMPLETE")
        recipe = json.loads(Path("demo/recipe.json").read_text())
        recipe["ct"] = "demo/ct.npy"
        first = commands.run(config=recipe, output="field-only", until="field")
        self.assertEqual((first.code, first.data["last_stage"]), (0, "field"))
        written = sorted(Path(".").glob("sprezzatura-run-*.json"))
        self.assertEqual(len(written), 1)
        self.assertEqual(json.loads(written[0].read_text()), recipe)
        resumed = commands.resume(output="field-only")
        self.assertEqual(resumed.data["status"], "COMPLETE")
        self.assertEqual(commands.verify(output="field-only").code, 0)
        with self.assertRaises(workflow.WorkflowError) as failure:
            commands.status(output="missing")
        self.assertTrue(failure.exception.result.error.startswith("failure error:"))
        refused = workflow.run("mcp", root=".", check=False)
        self.assertEqual(refused.code, 1)
        self.assertIn("stdio server", refused.error)
        with self.assertRaises(TypeError):
            commands.monitor(log="x", once="yes")

    def test_cancel_and_exclusion(self):
        # SDK-103 from Python: cancel() pauses the active command, a second caller is refused.
        log = Path("open.events.jsonl")
        start = {
            "v": 1,
            "seq": 0,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
            "elapsed_s": 0,
            "run_id": "0" * 32,
            "attempt": 1,
            "event": "run.start",
            "schema": "sprezzatura-events-v1",
            "command": "demo",
            "host": "test",
            "pid": os.getpid(),
            "binary_sha256": "0" * 64,
            "output": str(SCRATCH / "open"),
            "watchdog": "warn",
            "heartbeat_seconds": 30,
            "stall_seconds": 900,
            "disk_free_min": 0.1,
            "memory_used_max": 0.9,
            "residual_rising": 5,
            "gpu_idle_seconds": 600,
        }
        log.write_text(json.dumps(start) + "\n")
        codes = []
        follower = threading.Thread(
            target=lambda: codes.append(commands.monitor(log=log, interval=0.05).code)
        )
        follower.start()
        busy = False
        for _ in range(400):
            time.sleep(0.01)
            try:
                commands.doctor()
            except EngineError:
                busy = True
                break
        self.assertTrue(busy)
        workflow.cancel()
        follower.join(10)
        self.assertEqual(codes, [130])
        self.assertEqual(commands.doctor().code, 0)


if __name__ == "__main__":
    unittest.main()
