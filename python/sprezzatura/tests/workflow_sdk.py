"""In-process workflow from Python through libsprezzatura (SPREZZATURA_LIBRARY).

Usage: python3 python/sprezzatura/tests/workflow_sdk.py SCRATCH_DIR
Needs only the standard library and the sprezzatura package on the path.
"""

import json
import os
import select
import shutil
import signal
import subprocess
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

    def test_bounded_crop_abi(self):
        import ctypes as ct

        example = SCRATCH / "crop-input"
        commands.demo(output=example)
        name = os.fsencode(example / "ct.npy")
        crop = workflow._library().sz_read_crop_f64_v1
        bounds = ct.c_size_t * 3
        crop.argtypes = [
            ct.c_char_p,
            ct.POINTER(ct.c_size_t),
            ct.POINTER(ct.c_size_t),
            ct.POINTER(ct.c_double),
            ct.c_size_t,
        ]
        crop.restype = ct.c_int
        data = (ct.c_double * 4)(-1, -1, -1, -1)
        for lo, hi, count in [
            (None, bounds(1, 1, 4), 4),
            (bounds(0, 0, 0), bounds(1, 1, 4), 3),
            (bounds(0, 0, 0), bounds(1, 1, 0), 4),
            (bounds(0, 0, 30), bounds(1, 1, 34), 4),
            (bounds(0, 0, 0), bounds(1, 4, -1), 4),
        ]:
            self.assertEqual(crop(name, lo, hi, data, count), -1)
            self.assertEqual(list(data), [-1] * 4)
        self.assertEqual(crop(name, bounds(0, 0, 0), bounds(1, 1, 4), data, 4), 0)
        self.assertEqual(list(data), [255, 255, 0, 0])

    def test_scientific_handles_without_a_cli_installation(self):
        from sprezzatura import (
            GlobalField,
            PreparedRun,
            Reconstruction,
            scroll,
            surfaces,
        )

        self.assertIs(scroll.scroll_verify, commands.scroll_verify)
        self.assertIs(surfaces.export_sheets, commands.export_sheets)
        example = SCRATCH / "native-input"
        commands.demo(output=example)
        path = example / "recipe.json"
        job = Reconstruction(path, SCRATCH / "native-run")
        self.assertEqual(job.plan()["shape_zyx"], [6, 8, 32])
        self.assertEqual(job.prepare()["status"], "PAUSED")
        loaded = Reconstruction.load(job.workspace)
        self.assertEqual(loaded.config, job.config)
        self.assertEqual(loaded.run(resume=True)["last_stage"], "render")
        self.assertTrue(job.verify(chunk=4)["streamed"]["global_converged"])
        original = job.workspace / "field/data/field.npy"
        self.assertEqual(
            original.read_bytes(), (example / "run/field/data/field.npy").read_bytes()
        )
        with self.assertRaises(ValueError):
            Reconstruction.from_options(
                {"source": path, "output": SCRATCH, "field_kernl": "native"}
            )
        config = job.config
        del config["ct"], config["surface"]
        config["observations"] = {
            name: str(job.workspace / "prepare/data" / (name + ".npy"))
            for name in ("target", "observed", "weights")
        }
        prepared = SCRATCH / "observations.json"
        prepared.write_text(json.dumps(config))
        session = PreparedRun(prepared, SCRATCH / "native-session")
        self.assertEqual(session.execute("build", 0)["status"], "PAUSED")
        self.assertEqual(session.execute("resume", 1000)["status"], "COMPLETE")
        self.assertEqual(session.execute("verify")["status"], "COMPLETE")
        self.assertEqual(
            (session.workspace / "field/data/field.npy").read_bytes(),
            original.read_bytes(),
        )
        with self.assertRaises(ValueError):
            session.execute("verify", 1)
        config["grid"]["origin_xyz"] = [0, 0, 0]
        config["solver"] = {"method": "schwarz", "maxiter": 1000}
        prepared.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "different recipe"):
            session.execute("verify")
        field = GlobalField(SCRATCH / "native-sweeps")
        self.assertEqual(field.solve(prepared, max_sweeps=0)["status"], "PAUSED")
        self.assertEqual(field.resume(max_sweeps=1)["status"], "COMPLETE")
        self.assertTrue(field.verify()["global_converged"])
        original.write_bytes(original.read_bytes()[:-1])
        with self.assertRaises(EngineError):
            job.verify()
        self.assertNotIn("winding_field", sys.modules)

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

    def test_wfrows_failure_and_broken_event_pipe(self):
        with self.assertRaisesRegex(workflow.WorkflowError, "^io error: open"):
            commands.wfrows("solve", "missing.rows", "broken", "8")

        # Exercise default SIGPIPE in a separate host. The SDK must return
        # the failed notification and keep the first checkpoint readable.
        Path("ramp.rows").write_text("WFROWS1 1 1 2 1 1\n0 2\n1 1 2 0 -1 1 1\n")
        script = """
import signal
from sprezzatura import commands
signal.signal(signal.SIGPIPE, signal.SIG_DFL)
run = commands.wfrows("--events", "solve", "ramp.rows", "broken", "8", check=False)
print(run.code, run.error)
print(commands.wfrows("snapshot", "ramp.rows", "broken").data["iterations"])
"""
        reader, writer = os.pipe()
        os.close(reader)
        with os.fdopen(writer, "wb") as pipe:
            result = subprocess.run(
                [sys.executable, "-c", script],
                stdout=subprocess.PIPE,
                stderr=pipe,
                text=True,
                check=True,
                timeout=30,
            )
        self.assertEqual(
            result.stdout, "1 failure error: committed step notification failed\n1\n"
        )

    def test_wfrows_keyboard_interrupt(self):
        # As in native.sh, the first durable event establishes readiness.
        # A Ctrl-C during the wait must not release result slots too soon.
        with Path("chain.rows").open("w") as rows:
            print("WFROWS1 1 1 2048 1 2047\n0 2", file=rows)
            for i in range(2047):
                print(1, 1, 2, i, -1, i + 1, 1, file=rows)
        script = """
from sprezzatura import commands
run = commands.wfrows("--events", "solve", "chain.rows", "interrupt", "256")
print(run.code, run.data["iterations"])
print(commands.wfrows("snapshot", "chain.rows", "interrupt").data["iterations"])
"""
        with subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as child:
            try:
                ready, _, _ = select.select([child.stderr], [], [], 30)
                self.assertTrue(ready, "no committed event from wfrows")
                first = json.loads(child.stderr.readline())
                self.assertEqual(
                    (first["event"], first["iterations"]), ("IterationCommitted", 1)
                )
                child.send_signal(signal.SIGINT)
                output, errors = child.communicate(timeout=30)
            finally:
                if child.poll() is None:
                    child.kill()
        self.assertEqual(child.returncode, 0, errors[:2048])
        code, cursor, saved = map(int, output.split())
        self.assertEqual(code, 130)
        self.assertEqual(cursor, saved)
        self.assertGreaterEqual(cursor, 1)
        self.assertLess(cursor, 256)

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
