"""In-process workflow from Python through libsprezzatura (SPREZZATURA_LIBRARY).

Usage: python3 python/sprezzatura/tests/workflow_sdk.py SCRATCH_DIR
Needs only the standard library and the sprezzatura package on the path.
"""

import hashlib
import json
import os
import select
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from sprezzatura import EngineError, commands, workflow

SCRATCH = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else Path("workflow-sdk")


def save_doubles(name, shape, values):
    header = f"{{'descr': '<f8', 'fortran_order': False, 'shape': {shape}, }}"
    prefix = b"\x93NUMPY\x01\x00\x76\x00" + header.encode().ljust(117) + b"\n"
    Path(name).write_bytes(prefix + struct.pack(f"<{len(values)}d", *values))


def samples(name, fmt):
    data = Path(name).read_bytes()
    return struct.unpack("<" + fmt, data[10 + int.from_bytes(data[8:10], "little") :])


class WorkflowSdk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)
        os.chdir(SCRATCH)

    def test_predicate_batch(self):
        rows = [0.0] * 72
        rows[6] = rows[15] = rows[30] = rows[39] = 1
        rows[31] = rows[34] = 4
        self.assertEqual(workflow.classify_predicates("coverage", rows), [1, 0, -1])
        for bad in ([], rows[:-1], [2**53 + 1] * 24):
            with self.assertRaises(ValueError):
                workflow.classify_predicates("coverage", bad)

    def test_predicate_recipes_match_cpu_filter(self):
        face = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0]
        pair = face[:9] + [0, 0, 1, 1, 0, 1, 0, 1, 1] + [0] * 6
        for mode, row, index, changed, expected in (
            ("orientation", face, 3, -1, [1, 0]),
            ("contact", pair, 18, 1, [0, -1]),
        ):
            rows = row + row
            rows[24 + index] = changed
            self.assertEqual(workflow.classify_predicates(mode, rows), expected)
            path = SCRATCH / f"{mode}.npy"
            save_doubles(path, (2, 24), rows)
            recipe = {"schema": "predicates-v1", "rows": path.name, "mode": mode}
            out = SCRATCH / mode
            result = commands.classify_predicates(config=recipe, output=out).data
            self.assertEqual(result["rows"], 2)
            codes = (out / "codes.npy").read_bytes()
            self.assertEqual(codes[-2:], struct.pack("bb", *expected))
            with self.assertRaises(workflow.WorkflowError):
                commands.classify_predicates(
                    config={**recipe, "mode": "invalid"}, output="bad-mode"
                )
            self.assertFalse(Path("bad-mode").exists())

    def test_patch_topology_and_repeatability(self):
        charts = []
        for i in range(2):
            mesh = SCRATCH / f"patch{i}.obj"
            mesh.write_text(
                "".join(
                    f"v {x + i} {y} 0\nvt {x} {y}\n" for y in range(2) for x in range(2)
                )
                + "f 1/1 2/2 3/3\nf 3/3 2/2 4/4\n"
            )
            charts.append({"mesh": mesh.name, "source_ids": [i, i + 1, i + 3, i + 4]})
        recipe = {"schema": "patch-assembly-v1", "charts": charts, "world_unit_um": 9.6}
        for out in ("weld", "repeat"):
            result = commands.assemble_patches(config=recipe, output=out).data
            self.assertEqual(result["shared_edges"], 1)
            self.assertEqual(result["unmatched_edges"], 6)
            self.assertEqual(result["ambiguous_edges"], 0)
            assembly = json.loads((Path(out) / "assembly.json").read_bytes())
            self.assertEqual(assembly["links"][0]["vertices"], [[1, 0], [3, 2]])
            self.assertTrue(assembly["registrations"][0]["converged"])
        for name in ("assembly.json", "chart-0.obj", "chart-1.obj", "EVALUATION.json"):
            self.assertEqual(
                (Path("weld") / name).read_bytes(), (Path("repeat") / name).read_bytes()
            )
        charts[1]["source_ids"].pop()
        with self.assertRaises(workflow.WorkflowError):
            commands.assemble_patches(config=recipe, output="bad-chart")
        self.assertFalse(Path("bad-chart").exists())

    def test_physical_geometry(self):
        Path("square.obj").write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nf 3 2 4\n"
        )
        commands.micrometre_mesh(
            config={
                "schema": "micrometre-mesh-v1",
                "mesh": "square.obj",
                "origin_xyz": [1, 0, 0],
                "spacing_xyz": [1, 2, 3],
                "umbilicus": [[1, 2, 3]],
                "voxel_um": 2,
            },
            output="physical",
        )
        self.assertEqual(
            json.loads(Path("physical/geometry.json").read_bytes()),
            {
                "origin_xyz": [2, 0, 0],
                "spacing_xyz": [2, 4, 6],
                "umbilicus": [[2, 4, 6]],
            },
        )
        frame = {"origin_xyz": [0] * 3, "spacing_xyz": [1] * 3}
        commands.mesh_ct_chunks(
            config={
                **frame,
                "schema": "mesh-ct-chunks-v1",
                "mesh": "physical/mesh.obj",
                "shape_zyx": [5] * 3,
                "chunk_zyx": [2] * 3,
                "margin": 0,
            },
            output="chunks",
        )
        self.assertEqual(
            samples("chunks/chunks.npy", "12Q"), (0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1)
        )
        cuts = {
            "schema": "save-cuts-v1",
            "mesh": "square.obj",
            "owners": [0, 1],
            "directories": ["a", "b"],
        }
        commands.save_cuts(config=cuts, output="atlas")
        doc = json.loads(Path("atlas/cuts/CUTS.json").read_bytes())
        self.assertEqual(doc["global_edges"], [[1, 2]])
        self.assertEqual(doc["chart_pairs"], [[1, 0]])
        Path("linked.obj").symlink_to("square.obj")
        for bad in (
            {"owners": [0, 2]},
            {"mesh": "linked.obj"},
            {"mesh": "physical/../square.obj"},
            {"mesh": str(SCRATCH / "square.obj")},
            {"argv": []},
        ):
            with self.assertRaises(workflow.WorkflowError):
                commands.save_cuts(config={**cuts, **bad}, output="bad-cuts")
            self.assertFalse(Path("bad-cuts").exists())
        points = [-1] * 147
        points[69:72] = [19, 20, 20]
        points[75:78] = [21, 20, 20]
        save_doubles("points.npy", (7, 7, 3), points)
        seed = commands.choose_human_seed(
            config={
                **frame,
                "schema": "choose-human-seed-v1",
                "shape_zyx": [41] * 3,
                "xyz": "points.npy",
            },
            output="seed",
        ).data
        self.assertEqual(seed["row_column"], [3, 2])
        self.assertEqual(seed["xyz"], [19, 20, 20])
        self.assertEqual(sum(samples("seed/excluded.npy", "49?")), 25)

    def test_mesh_store_batches(self):
        tiles = []
        for i, (keys, vertices) in enumerate(
            (
                ("abc", "v 0 0 0\nv 1 0 0\nv 0 1 0\n"),
                ("cbd", "v 0 1 0\nv 1 0 0\nv 1 1 0\n"),
            )
        ):
            path = Path(f"part{i}.obj")
            path.write_text(vertices + "f 1 2 3\n")
            tiles.append({"mesh": path.name, "keys": list(keys)})
        store = commands.mesh_store(
            config={"schema": "mesh-store-v1", "tiles": tiles}, output="level"
        ).data
        recipe = {
            "schema": "stream-triangles-v1",
            "store": "level/store",
            "receipt_sha256": store["receipt_sha256"],
            "batch": 1,
        }
        result = commands.stream_triangles(config=recipe, output="stream").data
        directory = Path("stream/batches")
        manifest = (directory / "BATCHES.json").read_bytes()
        self.assertEqual(result["batches_sha256"], hashlib.sha256(manifest).hexdigest())
        hashes = json.loads(manifest)["sha256"]
        self.assertEqual(len(hashes), 2)
        for i, expected in enumerate(hashes):
            path = directory / f"{i}.npy"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
            self.assertEqual(samples(path, "9d")[1], i)
        # The first block reaches the callback before the missing block is detected.
        receipt = Path("level/store/MESH.json")
        original = receipt.read_bytes()
        broken = json.loads(original)
        broken["blocks"].append("a" * 64)
        receipt.write_text(json.dumps(broken))
        changed = hashlib.sha256(receipt.read_bytes()).hexdigest()
        with self.assertRaises(workflow.WorkflowError):
            commands.stream_triangles(
                config={**recipe, "receipt_sha256": changed}, output="incomplete-store"
            )
        self.assertFalse(Path("incomplete-store").exists())
        receipt.write_bytes(original)
        with Path("level/store/0.npy").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaises(workflow.WorkflowError):
            commands.stream_triangles(config=recipe, output="bad-store")
        self.assertFalse(Path("bad-store").exists())

    def test_supported_maps_and_ranges(self):
        save_doubles("probs.npy", (1, 1, 2, 2), [0.25, 0.75, 0.125, 0.5])
        save_doubles("support.npy", (1, 1, 2), [0, 1])
        tile = {
            "offset_zyx": [0, 0, 0],
            "probabilities": "probs.npy",
            "support": "support.npy",
        }
        recipe = {
            "schema": "materialize-predictions-v1",
            "tiles": [tile],
            "shape_zyx": [1, 1, 2],
        }
        commands.materialize_predictions(config=recipe, output="predicted")
        self.assertEqual(
            samples("predicted/maps/probabilities.npy", "4f"), (0, 0.125, 0, 0.5)
        )
        with self.assertRaises(workflow.WorkflowError):
            commands.materialize_predictions(
                config={**recipe, "tiles": [tile, tile]}, output="overlap"
            )
        self.assertFalse(Path("overlap").exists())
        save_doubles("values.npy", (1, 1, 2), [7, 9])
        inputs = {"field": "values.npy", "mask": "support.npy"}
        index = commands.build_ranges(
            config={**inputs, "schema": "build-ranges-v1", "chunk_zyx": [1] * 3},
            output="indexed",
        ).data
        query = {
            **inputs,
            "schema": "query-ranges-v1",
            "index": "indexed/index",
            "receipt_sha256": index["receipt_sha256"],
            "lower_zyx": [0] * 3,
            "upper_zyx": [1] * 3,
        }
        empty = commands.query_ranges(config=query, output="empty-crop").data
        self.assertIsNone(empty["bounds"])
        query["upper_zyx"] = [1, 1, 2]
        full = commands.query_ranges(config=query, output="full-crop").data
        self.assertEqual(full["bounds"], [9, 9])
        save_doubles("values.npy", (1, 1, 2), [7, 10])
        with self.assertRaises(workflow.WorkflowError):
            commands.query_ranges(config=query, output="stale")
        self.assertFalse(Path("stale").exists())

    def test_catalogue_and_typed_commands_agree(self):
        # SDK-104: one typed function per catalogue command, with every option.
        import inspect

        listed = workflow.catalogue()["commands"]
        self.assertGreaterEqual(len(listed), 60)
        global_help = workflow.run_words(["--help"]).output
        self.assertEqual(global_help, workflow.run_words(["-h"]).output)
        self.assertIn(
            "sprezzatura-sdk-catalogue-v1", workflow.run_words(["--version"]).output
        )
        for entry in listed:
            words = entry["command"]
            command = " ".join(words)
            self.assertIn("sprezzatura " + command, global_help)
            if command in ("prepared build", "scroll merge"):
                self.assertTrue(entry["options"]["config"]["required"])
                allowed = {"config", "output"}
                if command == "prepared build":
                    allowed.add("iterations")
                self.assertEqual(set(entry["options"]), allowed)
            if command != "wfrows":
                help_text = workflow.run_words([*words, "--help"]).output
                self.assertIn(entry["summary"], help_text)
                for key in entry["options"]:
                    self.assertIn("--" + key, help_text)
                    self.assertIn("--" + key, global_help)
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

    def test_remote_is_not_a_worker_operation(self):
        catalogue = workflow.catalogue()
        for key in ("queue", "project_files"):
            self.assertFalse(any(name.startswith("remote ") for name in catalogue[key]))
        if "online fetch: no" in workflow.run_words(["--help"]).output:
            result = commands.remote_list(check=False)
            self.assertEqual(result.code, 1)
            self.assertIn("WF_CURL=ON", result.error)

    def test_config_only_routes(self):
        root = SCRATCH / "config-only"
        commands.demo(output=root)
        output = root / "refused"
        for words in (["prepared", "build"], ["scroll", "merge"]):
            for args in (
                ["--source", str(root / "ct.npy")],
                ["--config", str(root / "recipe.json")],
            ):
                result = workflow.run_words(
                    [*words, "--output", str(output), *args], check=False
                )
                self.assertEqual(result.code, 1)
                self.assertFalse(output.exists())
        config = json.loads((root / "recipe.json").read_bytes())
        del config["ct"], config["surface"]
        config["observations"] = {
            key: f"run/prepare/data/{key}.npy"
            for key in ("target", "weights", "observed")
        }
        path = root / "prepared.json"
        path.write_text(json.dumps(config))
        prepared = commands.prepared_build(
            config=path, output=root / "prepared", iterations=0
        )
        self.assertEqual(prepared.data["status"], "PAUSED")
        del config["observations"], config["solver"]
        field = root / "run/field/data/field.npy"
        config["merge"] = {
            "overlap": 1,
            "join": "none",
            "tiles": [{"lo": [0, 0, 0], "field": str(field)}],
        }
        path = root / "merge.json"
        path.write_text(json.dumps(config))
        refused = workflow.run(
            "scroll merge", config=path, output=output, iterations=0, check=False
        )
        self.assertEqual(refused.code, 1)
        self.assertFalse(output.exists())
        merged = commands.scroll_merge(config=path, output=root / "merged")
        self.assertEqual(merged.data["last_stage"], "field")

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
        inline = example / "inline.json"
        options = {
            "schema": "sprezzatura-inline-v1",
            "source": "ct.npy",
            "voxel-um": 1,
            "sheet-step": 1,
            "frame": "test",
            "calibration": "synthetic",
            "mode": "session",
        }
        inline.write_text(json.dumps(options))
        from_options = Reconstruction(inline, SCRATCH / "inline-run")
        self.assertEqual(from_options.prepare()["status"], "PAUSED")
        self.assertEqual(from_options.run(resume=True)["last_stage"], "field")
        self.assertEqual(from_options.verify()["status"], "COMPLETE")
        inline.write_text(json.dumps({**options, "calibration": "changed"}))
        with self.assertRaisesRegex(ValueError, "different recipe"):
            from_options.run(resume=True)
        with self.assertRaisesRegex(ValueError, "different recipe"):
            from_options.verify()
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
        for invalid in (
            {"action": "verify", "chunk": 0},
            {"action": "build", "until": "mesh"},
            {"action": "resume", "chunk": 3},
            {"action": "resume", "until": "invalid"},
        ):
            with self.assertRaises(ValueError):
                session.execute(**invalid)
            self.assertFalse(session.workspace.exists())
        self.assertEqual(session.execute("build", 0)["status"], "PAUSED")
        self.assertEqual(
            session.execute("resume", 1000, until="field")["status"], "COMPLETE"
        )
        self.assertEqual(session.execute("verify")["status"], "COMPLETE")
        streamed = session.execute("verify", chunk=4)
        self.assertEqual(streamed["status"], "COMPLETE")
        self.assertEqual(streamed["streamed"]["chunk"], 4)
        self.assertTrue(streamed["streamed"]["global_converged"])
        self.assertEqual(
            (session.workspace / "field/data/field.npy").read_bytes(),
            original.read_bytes(),
        )
        with self.assertRaises(ValueError):
            session.execute("verify", 1)
        resident = PreparedRun(SCRATCH / "resident.json", SCRATCH / "resident")
        resident.config.write_text(
            json.dumps({**config, "solver": {"mode": "resident"}})
        )
        log = SCRATCH / "resident.events.jsonl"
        with self.assertRaisesRegex(ValueError, "CPU session"):
            resident.execute("build", 0)
        self.assertFalse(log.exists() or resident.workspace.exists())
        self.assertEqual(resident.execute("build")["status"], "COMPLETE")
        staging = resident.workspace / ".flow-ABCDEF"
        staging.mkdir()
        before = log.read_bytes()
        with self.assertRaisesRegex(ValueError, "CPU session"):
            resident.execute("resume", 0)
        with self.assertRaisesRegex(ValueError, "stage|Stage"):
            resident.execute("resume", until="mesh")
        self.assertTrue(staging.exists())
        self.assertEqual(log.read_bytes(), before)
        self.assertEqual(resident.execute("verify")["status"], "COMPLETE")
        config["grid"]["origin_xyz"] = [0, 0, 0]
        config["solver"] = {"method": "schwarz", "maxiter": 1000}
        prepared.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "different recipe"):
            session.execute("verify")
        field = GlobalField(SCRATCH / "native-sweeps")
        self.assertEqual(field.solve(prepared, max_sweeps=0)["status"], "PAUSED")
        with self.assertRaisesRegex(EngineError, "keep"):
            field.resume(max_sweeps=1000, keep_sweeps=0)
        self.assertEqual(
            field.resume(max_sweeps=1, keep_sweeps=1)["status"], "COMPLETE"
        )
        self.assertTrue(field.verify()["global_converged"])
        original.write_bytes(original.read_bytes()[:-1])
        with self.assertRaises(EngineError):
            job.verify()
        self.assertNotIn("winding_field", sys.modules)

    def test_inline_flags_and_file_share_the_effective_recipe(self):
        from sprezzatura import Reconstruction

        root = SCRATCH / "inline-case"
        commands.demo(output=root)
        opts = {
            "source": "inline-case/ct.npy",
            "voxel_um": 1,
            "sheet_step": 1,
            "frame": "test",
            "calibration": "synthetic",
            "mode": "session",
        }
        path = SCRATCH / "inline.json"
        inline = {key.replace("_", "-"): value for key, value in opts.items()}
        path.write_text(json.dumps({"schema": "sprezzatura-inline-v1", **inline}))
        job = Reconstruction(path, root / "flags")
        self.assertEqual(commands.plan(**opts).data, job.plan())
        commands.run(**opts, output=job.workspace, iterations=0)
        self.assertEqual(job.verify()["status"], "PAUSED")
        expanded = json.loads((job.workspace / "RUN.json").read_bytes())["recipe"]
        path.write_text(json.dumps({**expanded, "sheet_step": True}))
        with self.assertRaises(EngineError):
            job.verify()
        with self.assertRaises(EngineError):
            job.run(resume=True)
        path.write_text(json.dumps(expanded))
        self.assertEqual(job.run(resume=True)["status"], "COMPLETE")

    def test_prepared_resume_checks_identity_and_cursor_before_writes(self):
        from sprezzatura import PreparedRun

        root = SCRATCH / "cursor-case"
        commands.demo(output=root)
        path = root / "prepared.json"
        config = json.loads((root / "recipe.json").read_bytes())
        config["observations"] = {
            key: f"run/prepare/data/{key}.npy"
            for key in ("target", "observed", "weights")
        }
        path.write_text(json.dumps(config))
        session = PreparedRun(path, root / "session")
        log = root / "session.events.jsonl"
        self.assertEqual(session.execute("build", 0)["session_cursor"]["iterations"], 0)
        before = log.read_bytes()
        path.write_text(json.dumps({**config, "sheet_step": True}))
        for action in ("resume", "verify"):
            with self.assertRaises(EngineError):
                session.execute(action)
            self.assertEqual(log.read_bytes(), before)
        path.write_text(json.dumps(config))
        step = session.execute("resume", 3)
        self.assertEqual(step["session_cursor"]["iterations"], 3)
        staging = session.workspace / ".flow-ABCDEF"
        staging.mkdir()
        before = log.read_bytes()
        with self.assertRaisesRegex(ValueError, "rewind"):
            session.execute("resume", 1, until="field")
        self.assertTrue(staging.is_dir())
        self.assertEqual(log.read_bytes(), before)
        step = session.execute("resume", 5, until="field")
        self.assertEqual(step["session_cursor"]["iterations"], 5)
        step = session.execute("resume", 1000, until="field")
        self.assertEqual((step["status"], step["last_stage"]), ("PAUSED", "field"))
        self.assertFalse((session.workspace / "mesh").exists())
        self.assertEqual(session.execute("resume")["last_stage"], "render")
        self.assertEqual(session.execute("verify")["status"], "COMPLETE")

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
