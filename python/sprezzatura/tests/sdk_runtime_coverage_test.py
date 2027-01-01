"""Comprehensive coverage for sprezzatura runtime, CLI, session, sweeps, prepared,
migration, workflow, science, commands, _engine, and worker queue modules.

Runs deterministically under stdlib + numpy + built native libs (no scipy or torch).
"""

from __future__ import annotations

import contextlib
import ctypes as ct
import fcntl
import hashlib
import inspect
import io
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

try:
    import numpy as np
except ImportError as _exc:
    raise unittest.SkipTest("numpy is not installed") from _exc

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python/sprezzatura/src"))

import sprezzatura as sdk
from sprezzatura import (
    AMGPlan,
    AMGReport,
    AMGSnapshot,
    EngineError,
    FieldProblem,
    GlobalField,
    PreparedRun,
    Reconstruction,
    SchwarzPlan,
    Session,
    Snapshot,
    SolvePlan,
    SweepResult,
    VerificationReport,
    _engine,
    checkpoint,
    cli,
    commands,
    migration,
    prepared,
    science,
    scroll,
    surfaces,
    sweeps,
    worker,
    workflow,
)
from sprezzatura._queue_catalogue import CATALOGUE_SHA256


def _find_artifact(env_name: str, filename: str, *, allow_path: bool = False) -> Path:
    configured = os.environ.get(env_name)
    if configured:
        return Path(configured)
    for rel in ("build/live_curl", "build/release", "build/cpp", "build/pilot"):
        cand = ROOT / rel / filename
        if cand.is_file():
            return cand
    if allow_path:
        found = shutil.which(filename)
        if found:
            return Path(found)
    return ROOT / "build/live_curl" / filename


SOLVER_LIB = _find_artifact("WF_SOLVER_LIBRARY", "libwf_solver.so")
SPREZZ_LIB = _find_artifact("SPREZZATURA_LIBRARY", "libsprezzatura.so")
NATIVE_BIN = _find_artifact(
    "SPREZZATURA_NATIVE_BIN", "sprezzatura-native", allow_path=True
)
BUILD_DIR = NATIVE_BIN.parent


def _make_problem(shape=(2, 2, 2)) -> FieldProblem:
    n = math.prod(shape)
    return FieldProblem.from_observations(
        tuple((1.0, 0.0, 0.0) for _ in range(n)),
        tuple(1.0 for _ in range(n)),
        shape_zyx=shape,
        spacing_xyz_um=(1.0, 1.0, 1.0),
        anchors=[(0, 0.0)],
    )


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_legacy_v1_checkpoint(
    root: Path, *, with_coarse: bool = True, with_supervisor: bool = True
) -> dict:
    """Create a valid winding-block-solve-v1 directory readable by migration.archive."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Use a temporary Writer in a separate dir to encode a genuine native chunk NPZ
    with tempfile.TemporaryDirectory() as enc_tmp:
        w = checkpoint.Writer(Path(enc_tmp) / "enc", False, RuntimeError)
        try:
            vals = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
            delta, offset, _ = w.encode(vals, None)
            packed = w.pack(np.ones((2, 2, 2), dtype=np.bool_))
        finally:
            w.close()
    buf = io.BytesIO()
    np.savez(buf, delta=delta, offset=np.float64(offset), observed=packed)
    chunk_raw = buf.getvalue()
    chunk_sha = _sha_bytes(chunk_raw)
    (root / "0-0-0.g1.npz").write_bytes(chunk_raw)
    (root / ".writer.lock").write_bytes(b"")
    if with_supervisor:
        (root / ".supervisor.lock").write_bytes(b"")

    source_identity = {
        "grid": {
            "shape_zyx": [2, 2, 2],
            "origin_xyz": [0.0, 0.0, 0.0],
            "spacing_xyz": [1.0, 1.0, 1.0],
        },
        "frame": "scroll-1",
        "voxel_um": 2.0,
        "sheet_step": 1.0,
    }
    order_arr = np.array([[0, 0, 0]], dtype="<i8")
    order_sha = _sha_bytes(order_arr.tobytes())
    progress: dict = {
        "sweep": 1,
        "next_block": 1,
        "completed_sweeps": [{"sweep": 1, "cores": 1}],
    }
    if with_coarse:
        co_raw = b"coarse-op-payload"
        cc_raw = b"coarse-corr-payload"
        co_sha = _sha_bytes(co_raw)
        cc_sha = _sha_bytes(cc_raw)
        (root / "COARSE_OPERATOR.npz").write_bytes(co_raw)
        cc_name = f"COARSE_CORRECTION.{cc_sha}.npy"
        (root / cc_name).write_bytes(cc_raw)
        progress["coarse_operator"] = {"sha256": co_sha}
        progress["coarse"] = {"correction_sha256": cc_sha, "correction_file": cc_name}

    manifest = {
        "shape": [2, 2, 2],
        "chunk": 2,
        "identity": {
            "schema": "winding-block-solve-v1",
            "shape": [2, 2, 2],
            "chunk": 2,
            "halo": 1,
            "sweeps": 1,
            "colours": 0,
            "order_sha256": order_sha,
            "source_identity": source_identity,
        },
        "progress": progress,
        "chunks": {
            "0-0-0": {
                "path": "0-0-0.g1.npz",
                "bytes": len(chunk_raw),
                "sha256": chunk_sha,
                "quantization_max": 0.0,
            }
        },
    }
    run_doc = {"identity": source_identity}
    ckpt_raw = json.dumps(manifest, sort_keys=True).encode()
    run_raw = json.dumps(run_doc, sort_keys=True).encode()
    (root / "CHECKPOINT.json").write_bytes(ckpt_raw)
    (root / "RUN.json").write_bytes(run_raw)
    return {
        "checkpoint_sha256": _sha_bytes(ckpt_raw),
        "run_sha256": _sha_bytes(run_raw),
        "manifest": manifest,
        "run_doc": run_doc,
        "order_arr": order_arr,
    }


class CommandsAndExportsTests(unittest.TestCase):
    def test_scroll_surfaces_and_all_commands_wrappers(self) -> None:
        self.assertTrue(all(hasattr(scroll, n) for n in scroll.__all__))
        self.assertTrue(all(hasattr(surfaces, n) for n in surfaces.__all__))

        dummy_result = workflow.Result(0, "{}", None)
        with (
            patch.object(commands, "_run", return_value=dummy_result) as m_run,
            patch.object(commands, "_wfrows", return_value=dummy_result) as m_wf,
        ):
            invoked = 0
            for name in commands.__all__:
                fn = getattr(commands, name)
                sig = inspect.signature(fn)
                args = []
                kwargs = {}
                for pname, param in sig.parameters.items():
                    if param.default is inspect.Parameter.empty:
                        val = (
                            1
                            if pname in ("iterations", "target", "factor")
                            else ["a"]
                            if param.kind == inspect.Parameter.VAR_POSITIONAL
                            else "dummy"
                        )
                        if param.kind == inspect.Parameter.VAR_POSITIONAL:
                            args.extend(["arg1"])
                        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
                            kwargs[pname] = val
                        else:
                            args.append(val)
                res = fn(*args, **kwargs)
                self.assertEqual(res.code, 0)
                invoked += 1
            self.assertEqual(invoked, len(commands.__all__))
            self.assertGreater(m_run.call_count, 70)
            self.assertGreater(m_wf.call_count, 5)


class EngineWorkflowAndScienceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {
                "WF_SOLVER_LIBRARY": str(SOLVER_LIB),
                "SPREZZATURA_LIBRARY": str(SPREZZ_LIB),
            },
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_engine_identity_session_and_error_paths(self) -> None:
        id_probe = _engine.identity(probe=True)
        id_noprobe = _engine.identity(probe=False)
        self.assertEqual(id_probe, id_noprobe)
        self.assertEqual(id_probe["engine"], "native-blocks-v1")

        # session context manager: nested same digest ok, mixing raises EngineError
        dig = id_probe["engine_sha256"]
        with _engine.session(dig):
            with _engine.session(dig):
                self.assertIsNotNone(_engine.library())
            with (
                self.assertRaisesRegex(EngineError, "cannot mix host engines"),
                _engine.session("0" * 64),
            ):
                pass

        # _path directory rejection, missing env var, OSError, changed stamp, bad ABI
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(EngineError):
                _engine._path(td)
            with (
                patch.dict(
                    os.environ, {"WF_SOLVER_LIBRARY": str(Path(td) / "nope.so")}
                ),
                self.assertRaises(EngineError),
            ):
                _engine._host(False)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WF_SOLVER_LIBRARY", None)
            with self.assertRaises(EngineError):
                _engine._host(False)

        with (
            patch.object(_engine, "_stamp", return_value=(0, 0, 0, 0, 0)),
            self.assertRaisesRegex(EngineError, "changed, restart"),
        ):
            _engine._host(False)

        # Active session detects different digest via _host
        with _engine.session("a" * 64) if False else contextlib.nullcontext():
            with _engine._lock:
                _engine._active["a" * 64] = 1
            try:
                with self.assertRaisesRegex(
                    EngineError, "changed during a native session"
                ):
                    _engine._host(False)
            finally:
                with _engine._lock:
                    _engine._active.pop("a" * 64, None)

        # Incompatible ABI and missing ABI symbol
        class _BadAbi:
            def wf_engine_abi_v1(self):
                return 99

        def _bad_abi_fn():
            return 99

        bad_abi_lib = SimpleNamespace(wf_engine_abi_v1=_bad_abi_fn)
        with (
            patch.object(_engine, "_host", return_value=(bad_abi_lib, dig)),
            self.assertRaisesRegex(EngineError, "incompatible native engine ABI"),
        ):
            _engine.identity(probe=True)
        with (
            patch.object(_engine, "_host", return_value=(SimpleNamespace(), dig)),
            self.assertRaisesRegex(EngineError, "lacks native block engine"),
        ):
            _engine.identity(probe=True)

    @unittest.skipUnless(SPREZZ_LIB.is_file(), "libsprezzatura.so not built")
    def test_workflow_real_and_error_paths(self) -> None:
        self.assertTrue(workflow.Result(0, '{"a":1}', None).ok)
        self.assertEqual(workflow.Result(0, '{"a":1}', None).data, {"a": 1})
        self.assertIsNone(workflow.Result(0, "   ", None).data)
        self.assertIsNone(workflow.Result(0, "not-json", None).data)
        self.assertIn(
            "boom", str(workflow.WorkflowError(workflow.Result(1, "", "boom")))
        )

        cat = workflow.catalogue()
        self.assertIn("commands", cat)
        self.assertEqual(len(workflow.identity()), 64)
        workflow.cancel()

        # classify_predicates real native call + validation errors
        row = [0.0] * 24
        codes = workflow.classify_predicates("coverage", row)
        self.assertEqual(len(codes), 1)
        with self.assertRaises(ValueError):
            workflow.classify_predicates("bad", row)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            workflow.classify_predicates("coverage", [0.0] * 23)

        # library_path & _load errors
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPREZZATURA_LIBRARY", None)
            with self.assertRaises(EngineError):
                workflow.library_path()
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, {"SPREZZATURA_LIBRARY": td}),
            self.assertRaises(EngineError),
        ):
            workflow.library_path()

        workflow._load.cache_clear()
        try:
            bad_abi = SimpleNamespace(sz_abi_version_v1=SimpleNamespace(restype=None))

            # Make callable returning 2
            def _ver2():
                return 2

            bad_abi = SimpleNamespace(sz_abi_version_v1=_ver2)
            with (
                patch.object(ct, "CDLL", return_value=bad_abi),
                self.assertRaisesRegex(EngineError, "incompatible libsprezzatura ABI"),
            ):
                workflow._load(SPREZZ_LIB)
            with (
                patch.object(ct, "CDLL", return_value=SimpleNamespace()),
                self.assertRaisesRegex(EngineError, "not libsprezzatura v1"),
            ):
                workflow._load(SPREZZ_LIB)
        finally:
            workflow._load.cache_clear()

        # run_words NUL error & mocked BUSY/INVALID/NO_MEMORY/KeyboardInterrupt/exception
        with self.assertRaises(ValueError):
            workflow.run_words(["bad\0word"])

        cancelled = []

        def _make_fake_lib(rc: int, *, raise_exc=None):
            return SimpleNamespace(
                sz_run_v1=(lambda *_a: (_ for _ in ()).throw(raise_exc))
                if raise_exc
                else (lambda *_a: rc),
                sz_free_v1=lambda _p: None,
                sz_cancel_v1=lambda: cancelled.append(1),
                sz_identity_v1=lambda _buf: 1,
                sz_classify_predicates_v1=lambda *_a: 1,
            )

        with patch.object(workflow, "_library", return_value=_make_fake_lib(-2)):
            with self.assertRaisesRegex(EngineError, "another command"):
                workflow.run_words(["doctor"])
            with self.assertRaises(EngineError):
                workflow.identity()
            with self.assertRaises(EngineError):
                workflow.classify_predicates("coverage", row)
        with (
            patch.object(workflow, "_library", return_value=_make_fake_lib(-1)),
            self.assertRaisesRegex(EngineError, "call failed"),
        ):
            workflow.run_words(["doctor"])
        with patch.object(workflow, "_library", return_value=_make_fake_lib(1)):
            res_unchecked = workflow.run_words(["doctor"], check=False)
            self.assertEqual(res_unchecked.code, 1)
            with self.assertRaises(workflow.WorkflowError):
                workflow.run_words(["doctor"], check=True)
        with (
            patch.object(
                workflow,
                "_library",
                return_value=_make_fake_lib(0, raise_exc=OSError("io fail")),
            ),
            self.assertRaises(OSError),
        ):
            workflow.run_words(["doctor"])

        # KeyboardInterrupt triggers sz_cancel_v1
        fake_kbi = _make_fake_lib(0)
        wait_calls = [0]
        orig_event = workflow.threading.Event

        class _KbiEvent(orig_event):
            def wait(self, timeout=None):
                if timeout == 0.1:
                    wait_calls[0] += 1
                    if wait_calls[0] == 1:
                        raise KeyboardInterrupt()
                return super().wait(timeout)

        with (
            patch.object(workflow, "_library", return_value=fake_kbi),
            patch.object(workflow.threading, "Event", _KbiEvent),
        ):
            workflow.run_words(["doctor"])
        self.assertTrue(cancelled)

        # _config_file, _value, _wfrows, run
        with tempfile.TemporaryDirectory() as td:
            p = workflow._config_file({"a": 1}, "scroll solve", td)
            self.assertTrue(Path(p).is_file())
            # Same content idempotent
            self.assertEqual(workflow._config_file({"a": 1}, "scroll solve", td), p)
            # scroll verify finds existing recipe
            self.assertEqual(workflow._config_file({"a": 1}, "scroll verify", td), p)
            # scroll verify missing recipe raises EngineError
            with self.assertRaisesRegex(EngineError, "missing original sweep recipe"):
                workflow._config_file({"b": 2}, "scroll verify", td)
            # Conflicting content raises EngineError
            Path(p).write_text('{"a":99}\n')
            with self.assertRaisesRegex(EngineError, "different content"):
                workflow._config_file({"a": 1}, "scroll solve", td)

        with self.assertRaises(TypeError):
            workflow._value(True)
        self.assertEqual(workflow._value(Path("/x")), "/x")
        self.assertEqual(workflow._value(["a", "b"]), "a,b")
        self.assertEqual(workflow._value(1.5), "1.5")

        with patch.object(
            workflow, "run_words", return_value=workflow.Result(0, "{}", None)
        ) as rw:
            workflow._wfrows(
                "solve", "in.txt", "ws", 5, check=True, spill_rows=True, block_size=4
            )
            self.assertIn("--spill-rows", rw.call_args.args[0])
            self.assertIn("--block-size", rw.call_args.args[0])
            with self.assertRaises(TypeError):
                workflow._wfrows("solve", "in.txt", "ws", 5, check=True, amg="yes")
            with self.assertRaises(TypeError):
                workflow._wfrows("solve", "in.txt", "ws", 5, check=True, block_size="4")
            with self.assertRaises(TypeError):
                workflow._wfrows("solve", "in.txt", "ws", "5", check=True)

            workflow.run(
                "remote call",
                arguments={"k": 1},
                once=True,
                keep=False,
                output=None,
            )
            with tempfile.TemporaryDirectory() as td:
                workflow.run("scroll solve", config={"x": 1}, config_dir=td)
            with self.assertRaises(ValueError):
                workflow.run([])
            with self.assertRaises(TypeError):
                workflow.run("doctor", once="yes")

    def test_science_reconstruction_and_global_field(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            recipe = t / "recipe.json"
            recipe.write_text(json.dumps({"grid": {"shape_zyx": [2, 2, 2]}}))
            ws = t / "ws"
            ws.mkdir()
            (ws / "RUN.json").write_text(
                json.dumps(
                    {
                        "schema": "sprezzatura-workspace-v1",
                        "base": str(recipe.parent.resolve()),
                        "recipe_sha256": "a" * 64,
                        "recipe": {"loaded": True},
                    }
                )
            )
            (ws / "state").mkdir()

            ok_plan = workflow.Result(
                0,
                json.dumps({"recipe_sha256": "a" * 64, "stages": ["prepare", "field"]}),
                None,
            )
            ok_ver = workflow.Result(
                0,
                json.dumps(
                    {"session_cursor": {"iterations": 10, "default_iterations": 20}}
                ),
                None,
            )
            ok_run = workflow.Result(0, json.dumps({"status": "DONE"}), None)

            with (
                patch.object(commands, "plan", return_value=ok_plan),
                patch.object(commands, "verify", return_value=ok_ver),
                patch.object(commands, "run", return_value=ok_run),
                patch.object(commands, "resume", return_value=ok_run),
            ):
                rec = Reconstruction.from_options({"source": recipe, "output": ws})
                self.assertEqual(rec.workspace, ws.resolve())
                self.assertEqual(rec.config, {"grid": {"shape_zyx": [2, 2, 2]}})
                self.assertEqual(rec.plan()["recipe_sha256"], "a" * 64)
                self.assertEqual(rec.prepare()["status"], "DONE")
                self.assertEqual(rec.run(resume=True, iterations=15)["status"], "DONE")
                self.assertIn("session_cursor", rec.verify(chunk=8))

                # Rewind refused
                with self.assertRaisesRegex(ValueError, "Cannot rewind"):
                    rec.run(resume=True, iterations=5)

                # Load existing workspace without recipe file
                loaded = Reconstruction.load(ws)
                self.assertEqual(loaded.config, {"loaded": True})
                with self.assertRaises(ValueError):
                    loaded.plan()
                with self.assertRaises(ValueError):
                    loaded.run(resume=False)
                self.assertEqual(
                    loaded.run(resume=True, until="prepare")["status"], "DONE"
                )

            # Validation errors in science.py
            with self.assertRaises(ValueError):
                Reconstruction.from_options({"source": recipe})  # type: ignore[typeddict-item]
            with self.assertRaises(EngineError):
                science._receipt(workflow.Result(1, "{}", "failed"))
            sym = t / "sym_ws"
            sym.symlink_to(ws)
            with self.assertRaises(ValueError):
                science._directory(sym)

            # _confirm mismatches
            (ws / "RUN.json").write_text(json.dumps({"schema": "wrong"}))
            with self.assertRaises(ValueError):
                science._confirm(recipe, ws)
            (ws / "RUN.json").write_text(
                json.dumps(
                    {
                        "schema": "sprezzatura-workspace-v1",
                        "base": str(recipe.parent.resolve()),
                        "recipe_sha256": "b" * 64,
                    }
                )
            )
            with (
                patch.object(commands, "plan", return_value=ok_plan),
                self.assertRaises(ValueError),
            ):
                science._confirm(recipe, ws)

            # GlobalField
            obs_file = t / "obs.json"
            obs_file.write_text("{}")
            gws = t / "gws"
            gws.mkdir()
            (gws / "receipt.json").write_text(
                json.dumps(
                    {"schema": "sprezzatura-sweep-run-v1", "config": str(obs_file)}
                )
            )
            gf = GlobalField(gws)
            with (
                patch.object(commands, "scroll_solve", return_value=ok_run),
                patch.object(commands, "scroll_verify", return_value=ok_run),
            ):
                self.assertEqual(
                    gf.solve(obs_file, max_sweeps=2, keep_sweeps=1)["status"], "DONE"
                )
                self.assertEqual(gf.resume(max_sweeps=4)["status"], "DONE")
                self.assertEqual(gf.verify()["status"], "DONE")
            (gws / "receipt.json").write_text(json.dumps({"schema": "bad"}))
            with self.assertRaises(ValueError):
                gf.verify()


class SessionAndSweepsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {"PATH": f"{BUILD_DIR}:{os.environ.get('PATH', '')}"},
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()

    @unittest.skipUnless(NATIVE_BIN.is_file(), "sprezzatura-native not built")
    def test_dataclasses_inspect_session_and_error_paths(self) -> None:
        sha = "a" * 64
        # SolvePlan & _ReportSummary & VerificationReport & AMGPlan & SchwarzPlan & Snapshot validations
        plan = SolvePlan("cpu", "float64", "jacobi-pcg", sha, 4, 3, 1e-12)
        self.assertEqual(plan.nodes, 4)
        with self.assertRaises(ValueError):
            SolvePlan("gpu", "float64", "jacobi-pcg", sha, 4, 3, 1e-12)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            VerificationReport(
                "cpu",
                "float64",
                "jacobi-pcg",
                sha,
                2,
                1,
                1e-12,
                1,
                0.0,
                0.0,
                0.0,
                True,
                "maxiter",
                "unassessed",
                (0.0, 1.0),
            )  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            VerificationReport(
                "cpu",
                "float64",
                "jacobi-pcg",
                sha,
                2,
                1,
                1e-12,
                1,
                1.0,
                1.0,
                0.0,
                True,
                "converged",
                "unassessed",
                (0.0, 1.0),
            )
        with self.assertRaises(ValueError):
            VerificationReport(
                "cpu",
                "float64",
                "jacobi-pcg",
                sha,
                2,
                1,
                1e-12,
                1,
                0.0,
                0.0,
                0.0,
                True,
                "converged",
                "unassessed",
                (0.0,),
            )
        AMGPlan("cpu", "float64", "amg-pcg", sha, 100, 100, 1e-12, 2)
        with self.assertRaises(ValueError):
            AMGPlan("cpu", "float64", "jacobi-pcg", sha, 100, 100, 1e-12, 1)
        with self.assertRaises(ValueError):
            AMGPlan("cpu", "float64", "amg-pcg", sha, 10, 10, 1e-12, 2)
        SchwarzPlan(
            "cpu",
            "float64",
            "multiplicative-schwarz",
            sha,
            4,
            3,
            1e-12,
            2,
            2,
            coarse_factor=2,
        )
        with self.assertRaises(ValueError):
            SchwarzPlan(
                "cpu", "float64", "multiplicative-schwarz", sha, 4, 3, 1e-12, 2, 99
            )
        with self.assertRaises(ValueError):
            Snapshot(
                "cpu",
                "float64",
                "jacobi-pcg",
                sha,
                2,
                1,
                1e-12,
                0,
                0.0,
                0.0,
                0.0,
                True,
                "converged",
                "unassessed",
                (0.0, 1.0),
                "bad",
            )
        with self.assertRaises(ValueError):
            sdk._unique([("a", 1), ("a", 2)])

        # _resolve and _call option errors
        with self.assertRaises(ValueError):
            sdk._resolve(NATIVE_BIN, "cuda")
        with self.assertRaises(EngineError):
            sdk._resolve("definitely-no-such-binary-xyz", "cpu")
        with self.assertRaises(ValueError):
            sdk._call(NATIVE_BIN, "inspect", Path("x"), coarse_factor=2)
        with self.assertRaises(ValueError):
            sdk._call(NATIVE_BIN, "inspect", Path("x"), workers=0)
        with self.assertRaises(ValueError):
            sdk._call(NATIVE_BIN, "inspect", Path("x"), workers=2)
        with self.assertRaises(TypeError):
            sdk._call(NATIVE_BIN, "inspect", Path("x"), spill_rows="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sdk._call(NATIVE_BIN, "inspect", Path("x"), amg=True, block_size=2)

        # _response edge cases: cooperative stop 128+15, verify mismatch, non-dict, error exit
        stopped = sdk._response(
            SimpleNamespace(returncode=143, stderr=""), "solve", lambda: {"ok": 1}
        )
        self.assertEqual(stopped["stopped_by_signal"], 15)
        with self.assertRaises(EngineError):
            sdk._response(SimpleNamespace(returncode=1, stderr="err"), "solve", dict)
        with self.assertRaises(EngineError):
            sdk._response(
                SimpleNamespace(returncode=0, stderr=""), "solve", lambda: [1, 2]
            )
        with self.assertRaises(EngineError):
            sdk._response(
                SimpleNamespace(returncode=2, stderr=""),
                "verify",
                lambda: {"converged": True},
            )

        # Real sprezzatura-native inspect + Session lifecycle (Jacobi, Schwarz, AMG)
        prob = _make_problem()
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            pfile = prob.write(t / "prob.wfrows")

            p_jac = sdk.inspect(pfile, backend="cpu", executable=NATIVE_BIN)
            self.assertEqual(p_jac.method, "jacobi-pcg")
            p_sch = sdk.inspect(
                pfile,
                backend="cpu",
                executable=NATIVE_BIN,
                block_size=4,
                workers=2,
                coarse_factor=2,
            )
            self.assertIsInstance(p_sch, SchwarzPlan)
            p_amg = sdk.inspect(pfile, backend="cpu", executable=NATIVE_BIN, amg=True)
            self.assertIsInstance(p_amg, AMGPlan)

            with self.assertRaises(EngineError):
                sdk.inspect(pfile, backend="cpu", executable=NATIVE_BIN, block_size=0)
            with (
                patch.object(
                    sdk, "_call", return_value={**vars(p_jac), "nodes": 99999}
                ),
                self.assertRaises(EngineError),
            ):
                sdk.inspect(pfile, backend="cpu", executable=NATIVE_BIN)
            with (
                patch.object(
                    sdk, "_call", return_value={**vars(p_jac), "method": "amg-pcg"}
                ),
                self.assertRaises(EngineError),
            ):
                sdk.inspect(pfile, backend="cpu", executable=NATIVE_BIN)
            with (
                patch.object(
                    sdk, "_call", return_value={**vars(p_sch), "coarse_factor": None}
                ),
                self.assertRaises(EngineError),
            ):
                sdk.inspect(
                    pfile,
                    backend="cpu",
                    executable=NATIVE_BIN,
                    block_size=4,
                    coarse_factor=2,
                )

            # Session Jacobi
            sess = Session(pfile, t / "ws_jac", backend="cpu", executable=NATIVE_BIN)
            self.assertEqual(sess.plan, p_jac)
            self.assertEqual(len(sess.binary_sha256), 64)
            r0 = sess.solve(0)
            self.assertFalse(r0.converged)
            self.assertFalse(sess.verify().converged)
            r1 = sess.resume(2)
            self.assertGreaterEqual(r1.iterations, 1)
            r2 = sess.extend_budget(50)
            self.assertTrue(r2.converged)
            snap = sess.snapshot()
            self.assertIsInstance(snap, Snapshot)
            self.assertTrue(sess.verify().converged)

            # Session AMG
            sess_amg = Session(
                pfile, t / "ws_amg", backend="cpu", executable=NATIVE_BIN, amg=True
            )
            self.assertIsInstance(sess_amg.solve(20), AMGReport)
            self.assertIsInstance(sess_amg.snapshot(), AMGSnapshot)

            # Session validation & error paths
            with self.assertRaises(ValueError):
                sess.solve(-1)
            with self.assertRaises(TypeError):
                sess.run_policy(5, policy_sha256="b" * 64, decide=lambda _c: False)
            with (
                patch.object(
                    sess, "_request", return_value={**vars(p_jac), "field": "bad"}
                ),
                self.assertRaises(EngineError),
            ):
                sess.verify()
            with (
                patch.object(sdk, "_call", return_value={**vars(p_jac), "nodes": 99}),
                self.assertRaisesRegex(EngineError, "receipt differs from plan"),
            ):
                sess._request("verify")
            with (
                patch.object(sess, "_execute", return_value=r2),
                self.assertRaisesRegex(EngineError, "invalid snapshot"),
            ):
                sess.snapshot()

            # Mutating problem file after inspection fails closed
            pfile2 = prob.write(t / "prob2.wfrows")
            sess2 = Session(pfile2, t / "ws2", backend="cpu", executable=NATIVE_BIN)
            pfile2.write_bytes(pfile2.read_bytes() + b"\n")
            with self.assertRaisesRegex(EngineError, "changed after inspection"):
                sess2.solve(1)

    @unittest.skipUnless(NATIVE_BIN.is_file(), "sprezzatura-native not built")
    def test_sweeps_run_policy_and_durability_branches(self) -> None:
        prob = _make_problem((2, 2, 4))
        pol = "c" * 64
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            pfile = prob.write(t / "prob.wfrows")

            # 1) Policy stop, budget stop, extend, cancel, converge
            s1 = Session(
                pfile, t / "ws_pol", backend="cpu", executable=NATIVE_BIN, block_size=4
            )
            # Validation errors in run_policy
            with self.assertRaises(ValueError):
                s1.run_policy(2, policy_sha256="short", decide=lambda _c: False)
            with self.assertRaises(TypeError):
                s1.run_policy(2, policy_sha256=pol, decide="nope")  # type: ignore[arg-type]

            # Budget stop at 1, then extend budget to 2 with cancel, then run to policy_stop
            seen: list[int] = []
            res_b = s1.run_policy(
                1,
                policy_sha256=pol,
                decide=lambda c: (seen.append(c.snapshot.iterations), False)[1],
            )
            self.assertEqual(res_b.reason, "budget")
            self.assertIsInstance(res_b, SweepResult)
            self.assertEqual(seen, [0, 1])

            # Unmanaged writer refuses managed workspace!
            with self.assertRaisesRegex(
                EngineError, "managed session requires run_policy"
            ):
                s1.resume(1)

            # Reduce budget raises ValueError
            with self.assertRaisesRegex(ValueError, "cannot reduce"):
                s1.run_policy(0, policy_sha256=pol, decide=lambda _c: False)

            # Policy mismatch raises EngineError
            with self.assertRaisesRegex(EngineError, "policy identity mismatch"):
                s1.run_policy(2, policy_sha256="d" * 64, decide=lambda _c: False)

            # Cancel after extending budget
            res_c = s1.run_policy(
                3,
                policy_sha256=pol,
                decide=lambda _c: False,
                cancelled=lambda: True,
            )
            self.assertEqual(res_c.reason, "cancelled")

            # Policy stop on next sweep
            res_p = s1.run_policy(
                5,
                policy_sha256=pol,
                decide=lambda c: c.snapshot.iterations >= 2,
            )
            self.assertEqual(res_p.reason, "policy_stop")
            # Re-entering after permanent policy_stop returns policy_stop immediately
            self.assertEqual(
                s1.run_policy(5, policy_sha256=pol, decide=lambda _c: False).reason,
                "policy_stop",
            )

            # Converged run on a fresh workspace (1-block problem converges in 1 sweep)
            pfile_fast = _make_problem((1, 1, 2)).write(t / "prob_fast.wfrows")
            s2 = Session(
                pfile_fast,
                t / "ws_conv",
                backend="cpu",
                executable=NATIVE_BIN,
                block_size=2,
            )
            res_conv = s2.run_policy(5, policy_sha256=pol, decide=lambda _c: False)
            self.assertEqual(res_conv.reason, "converged")

            # Non-bool callback raises TypeError
            s3 = Session(
                pfile,
                t / "ws_badcb",
                backend="cpu",
                executable=NATIVE_BIN,
                block_size=4,
            )
            with self.assertRaises(TypeError):
                s3.run_policy(1, policy_sha256=pol, decide=lambda _c: 1)  # type: ignore[arg-type,return-value]

            # Existing workspace without sweep journal cannot be adopted
            s_exist = Session(
                pfile,
                t / "ws_exist",
                backend="cpu",
                executable=NATIVE_BIN,
                block_size=4,
            )
            s_exist.solve(0)
            with self.assertRaisesRegex(EngineError, "cannot adopt"):
                s_exist.run_policy(1, policy_sha256=pol, decide=lambda _c: False)

            # Foreign journal directory marker refused
            s_for = Session(
                pfile, t / "ws_for", backend="cpu", executable=NATIVE_BIN, block_size=4
            )
            s_for._journal.mkdir()
            (s_for._journal / "managed").write_bytes(b"FOREIGN-1234")
            with self.assertRaisesRegex(EngineError, "foreign sweep journal"):
                s_for.run_policy(1, policy_sha256=pol, decide=lambda _c: False)

            # Missing history.sqlite
            (s_for._journal / "managed").write_bytes(b"WF-SWEEPS-2\n")
            with self.assertRaisesRegex(
                EngineError, "missing or invalid sweep journal"
            ):
                s_for.run_policy(1, policy_sha256=pol, decide=lambda _c: False)

            # Tampered sqlite digest / empty history / missing workspace / lock contention
            s_tamp = Session(
                pfile, t / "ws_tamp", backend="cpu", executable=NATIVE_BIN, block_size=4
            )
            s_tamp.run_policy(0, policy_sha256=pol, decide=lambda _c: False)
            with (
                sweeps._lock(s_tamp._journal, fcntl.LOCK_EX),
                self.assertRaisesRegex(EngineError, "another sweep consumer"),
            ):
                s_tamp.run_policy(1, policy_sha256=pol, decide=lambda _c: False)
            db_path = s_tamp._journal / "history.sqlite"
            with sqlite3.connect(db_path) as db:
                db.execute("UPDATE history SET digest = X'00' WHERE id = 1")
            with self.assertRaisesRegex(EngineError, "digest|mismatch"):
                s_tamp.run_policy(1, policy_sha256=pol, decide=lambda _c: False)

            # Legacy WF-SWEEPS-1 marker bootstrap with missing workspace
            s_v1 = Session(
                pfile, t / "ws_v1", backend="cpu", executable=NATIVE_BIN, block_size=4
            )
            s_v1._journal.mkdir(mode=0o700)
            (s_v1._journal / "managed").write_bytes(b"WF-SWEEPS-1\n")
            binding_v1 = {
                "version": 1,
                "plan": vars(s_v1.plan),
                "policy": pol,
                "binary": s_v1.binary_sha256,
            }
            with sqlite3.connect(s_v1._journal / "history.sqlite") as db:
                sweeps._Journal(db, binding_v1, 1, True)
            res_v1 = s_v1.run_policy(1, policy_sha256=pol, decide=lambda _c: False)
            self.assertEqual(res_v1.reason, "budget")

            # Pending advance revoked on cancel
            s_rev = Session(
                pfile, t / "ws_rev", backend="cpu", executable=NATIVE_BIN, block_size=4
            )
            s_rev.run_policy(0, policy_sha256=pol, decide=lambda _c: False)
            with sqlite3.connect(s_rev._journal / "history.sqlite") as db:
                binding2 = {
                    "version": 2,
                    "plan": vars(s_rev.plan),
                    "policy": pol,
                    "binary": s_rev.binary_sha256,
                }
                j = sweeps._Journal(db, binding2, 0, False)
                j.append(
                    "advance", sweeps._State(0, 0, j.state.generation, False, True)
                )
            res_rev = s_rev.run_policy(
                2, policy_sha256=pol, decide=lambda _c: False, cancelled=lambda: True
            )
            self.assertEqual(res_rev.reason, "cancelled")


class CliCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {
                "PATH": f"{BUILD_DIR}:{os.environ.get('PATH', '')}",
                "WF_SOLVER_LIBRARY": str(SOLVER_LIB),
                "SPREZZATURA_LIBRARY": str(SPREZZ_LIB),
            },
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()

    def _run_cli(self, argv: list[str]) -> tuple[int, bytes, str]:
        out_buf = io.BytesIO()
        out_text = io.TextIOWrapper(out_buf, encoding="utf-8")
        err_text = io.StringIO()
        with (
            patch.object(sys, "argv", ["sprezzatura-sdk", *argv]),
            patch.object(sys, "stdout", out_text),
            patch.object(sys, "stderr", err_text),
        ):
            rc = cli.main()
            out_text.flush()
            return rc, out_buf.getvalue(), err_text.getvalue()

    @unittest.skipUnless(
        SOLVER_LIB.is_file() and NATIVE_BIN.is_file(),
        "libwf_solver.so and sprezzatura-native not built",
    )
    def test_cli_version_help_doctor_and_solve_lifecycle(self) -> None:
        rc, out, _ = self._run_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(out, b"sprezzatura-sdk-console-v1\n")

        rc, out, _ = self._run_cli(["--help"])
        self.assertEqual(rc, 0)
        self.assertTrue(out.startswith(b"usage: sprezzatura-sdk "))

        # Doctor plain, with library, with profile=solver, with profile=prepared/ct
        rc, out, _ = self._run_cli(["doctor"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["executable"], "PASS")

        rc, out, _ = self._run_cli(["doctor", "--library", str(SOLVER_LIB), "--"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["shared_solver"], "PASS")

        rc, out, _ = self._run_cli(["doctor", "--profile", "solver"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["profiles"]["solver"]["status"], "PASS")

        rc, out, _ = self._run_cli(
            ["doctor", "--profile", "prepared", "--library", str(SOLVER_LIB)]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["profiles"]["prepared"]["status"], "DETECTED")

        # Doctor with forbidden solver option returns 1 with JSON error
        rc, out, _ = self._run_cli(
            ["--block-size", "2", "doctor", "--profile", "prepared"]
        )
        self.assertEqual(rc, 1)
        self.assertIn("error", json.loads(out))

        # Full WFROWS CLI flow: inspect, plan, solve, resume, resume-to, snapshot, verify
        prob = _make_problem()
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            pfile = str(prob.write(t / "prob.wfrows"))
            ws = str(t / "ws")

            rc, out, _ = self._run_cli(["inspect", pfile])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["method"], "jacobi-pcg")

            rc, out, _ = self._run_cli(["--", "plan", pfile])
            self.assertEqual(rc, 0)

            rc, out, _ = self._run_cli(["solve", pfile, ws, "0"])
            self.assertEqual(rc, 0)
            rc, _, _ = self._run_cli(["verify", pfile, ws])
            self.assertEqual(rc, 2)  # Unconverged verify!
            rc, out, _ = self._run_cli(["resume", pfile, ws, "2"])
            self.assertEqual(rc, 0)
            rc, out, _ = self._run_cli(["resume-to", pfile, ws, "50"])
            self.assertEqual(rc, 0)
            rc, out, _ = self._run_cli(["snapshot", pfile, ws])
            self.assertEqual(rc, 0)
            self.assertIn("generation_sha256", json.loads(out))
            rc, _, _ = self._run_cli(["verify", pfile, ws])
            self.assertEqual(rc, 0)

            # Schwarz + coarse-factor + workers & AMG CLI flows
            rc, out, _ = self._run_cli(
                [
                    "--block-size",
                    "4",
                    "--workers",
                    "2",
                    "--coarse-factor",
                    "2",
                    "inspect",
                    pfile,
                ]
            )
            self.assertEqual(rc, 0)
            rc, out, _ = self._run_cli(["--amg", "inspect", pfile])
            self.assertEqual(rc, 0)
            rc, out, _ = self._run_cli(["--spill-rows", "inspect", pfile])
            self.assertEqual(rc, 0)

            # Incompatible options -> rc 1
            rc, _, err = self._run_cli(["--workers", "2", "inspect", pfile])
            self.assertEqual(rc, 1)
            self.assertIn("incompatible", err)
            rc, _, _ = self._run_cli(["--amg", "--spill-rows", "inspect", pfile])
            self.assertEqual(rc, 1)

            # archive & rollback via CLI
            ckpt = t / "legacy"
            info = _make_legacy_v1_checkpoint(ckpt)
            arch = t / "arch"
            rest = t / "rest"
            rc, out, _ = self._run_cli(
                [
                    "archive",
                    str(ckpt),
                    str(arch),
                    "--checkpoint-sha256",
                    info["checkpoint_sha256"],
                    "--run-sha256",
                    info["run_sha256"],
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["mode"], "archive-only")

            rc, out, _ = self._run_cli(
                [
                    "rollback",
                    str(arch),
                    str(rest),
                    "--checkpoint-sha256",
                    info["checkpoint_sha256"],
                    "--run-sha256",
                    info["run_sha256"],
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["run_sha256"], info["run_sha256"])

            # archive error branches (amg or solver controls)
            rc, _, err = self._run_cli(
                [
                    "--amg",
                    "archive",
                    str(ckpt),
                    str(t / "arch2"),
                    "--checkpoint-sha256",
                    info["checkpoint_sha256"],
                    "--run-sha256",
                    info["run_sha256"],
                ]
            )
            self.assertEqual(rc, 1)
            self.assertIn("recipe preconditioner", err)
            rc, _, err = self._run_cli(
                [
                    "--block-size",
                    "2",
                    "archive",
                    str(ckpt),
                    str(t / "arch3"),
                    "--checkpoint-sha256",
                    info["checkpoint_sha256"],
                    "--run-sha256",
                    info["run_sha256"],
                ]
            )
            self.assertEqual(rc, 1)
            self.assertIn("no solver controls", err)

    def test_cli_internal_error_branches(self) -> None:
        # _frontend missing & incompatible version
        with (
            patch("shutil.which", return_value=None),
            self.assertRaises(EngineError),
        ):
            cli._frontend("missing")
        with (
            patch("shutil.which", return_value="/bin/true"),
            patch(
                "subprocess.run", return_value=SimpleNamespace(returncode=1, stdout=b"")
            ),
            self.assertRaises(EngineError),
        ):
            cli._frontend("/bin/true")

        # _tokens size mismatch & oversized token spanning chunk boundary
        with self.assertRaises(ValueError):
            list(cli._tokens(io.BytesIO(b"abc"), 10))
        with self.assertRaises(ValueError):
            list(cli._tokens(io.BytesIO(b"a" * 65540), 65540))

        # _check_problem validation branches
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            for name, content in (
                ("bad_hdr", b"BAD 1 1 2 1 1\n"),
                ("bad_cnt", b"WFROWS1 x 1 2 1 1\n"),
                ("bad_dim", b"WFROWS1 1 1 3 1 1\n"),
                ("dup_anc", b"WFROWS1 1 1 2 2 1\n0 0\n0 1\n1 0 2 0 -1 1 1\n"),
                ("bad_dec", b"WFROWS1 1 1 2 1 1\n0 +1.0\n1 0 2 0 -1 1 1\n"),
                ("underflow", b"WFROWS1 1 1 2 1 1\n0 1e-999\n1 0 2 0 -1 1 1\n"),
                ("bad_wt", b"WFROWS1 1 1 2 1 1\n0 0\n0 0 2 0 -1 1 1\n"),
                ("dup_col", b"WFROWS1 1 1 2 1 1\n0 0\n1 0 2 0 -1 0 1\n"),
                ("uncov", b"WFROWS1 1 1 2 1 1\n0 0\n1 0 1 0 1\n"),
                ("bad_sha", b"WFROWS1 1 1 2 1 1\n0 0\n1 0 2 0 -1 1 1\n"),
            ):
                p = t / name
                p.write_bytes(content)
                with self.assertRaises((ValueError, StopIteration)):
                    cli._check_problem(
                        str(p),
                        {"nodes": 2, "rows": 1, "problem_sha256": "0" * 64},
                        False,
                    )

        # _receipt error branches
        bad_args = SimpleNamespace(
            profile=None,
            executable=str(NATIVE_BIN),
            library=None,
            spill_rows=False,
            amg=0,
            block_size=None,
            coarse_factor=[],
            problem="missing",
        )
        # Non-zero returncode with valid JSON diagnostic passes through
        cli._receipt(
            bad_args, "solve", subprocess.CompletedProcess([], 1, b'{"error":"x"}')
        )
        # Invalid command
        with self.assertRaises(EngineError):
            cli._receipt(
                bad_args,
                "unknown",
                subprocess.CompletedProcess(
                    [], 0, b'{"nodes":2,"rows":1,"method":"jacobi-pcg"}'
                ),
            )
        # Oversized resident
        with self.assertRaises(EngineError):
            cli._receipt(
                bad_args,
                "inspect",
                subprocess.CompletedProcess([], 0, b'{"nodes":70000,"rows":1}'),
            )
        # Doctor profile bad status
        doc_args = SimpleNamespace(**vars(bad_args))
        doc_args.profile = ["solver"]
        with self.assertRaises(EngineError):
            cli._receipt(
                doc_args,
                "doctor",
                subprocess.CompletedProcess(
                    [], 0, b'{"profiles":{"solver":{"status":"FAIL"}}}'
                ),
            )


class PreparedAndMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {
                "PATH": f"{BUILD_DIR}:{os.environ.get('PATH', '')}",
                "WF_SOLVER_LIBRARY": str(SOLVER_LIB),
                "SPREZZATURA_LIBRARY": str(SPREZZ_LIB),
            },
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()

    def test_prepared_batch_io_hashing_and_single_anchor_scan(self) -> None:
        shape = (2, 3, 4)
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            target = np.zeros((*shape, 3), dtype=np.float32)
            target[..., 0] = 1.0
            target[..., 1] = 0.5
            weights = np.ones(shape, dtype=np.float32)
            observed = np.ones(shape, dtype=np.bool_)
            fixed = np.full(shape, np.nan, dtype=np.float64)
            fixed[0, 0, 0] = 0.0
            fixed[1, 2, 3] = 2.5

            def _save_npy(name, arr):
                p = t / name
                np.save(p, arr)
                return {"path": str(p), "sha256": prepared._digest(p)}

            t_ent = _save_npy("target.npy", target)
            w_ent = _save_npy("weights.npy", weights)
            o_ent = _save_npy("observed.npy", observed)
            f_ent = _save_npy("fixed.npy", fixed)
            cfg = {
                "grid": {"shape_zyx": list(shape)},
                "solver": {
                    "device": "cpu",
                    "dtype": "float64",
                    "preconditioner": "jacobi",
                },
                "execution": {},
                "observations": {"target": t_ent, "weights": w_ent, "observed": o_ent},
                "fixed": f_ent,
            }

            inputs = prepared._load(cfg, spill=True)
            _, loader, _, _ = inputs

            # Default loader(lo, hi) still produces receipts for global_residual.verify
            _, _, _, receipts_default = loader((0, 0, 0), (1, 1, 2))
            self.assertGreaterEqual(len(receipts_default), 6)
            # include_receipts=False skips SHA-256 crop hashing
            with patch.object(
                prepared.hashlib,
                "sha256",
                side_effect=AssertionError("unexpected sha256"),
            ):
                _, _, _, receipts_omitted = loader(
                    (0, 0, 0), (1, 1, 2), include_receipts=False
                )
            self.assertEqual(receipts_omitted, {})

            # _crop_reader.read avoids per-batch file opens (uses os.stat) and detects changes
            reader = prepared._crop_reader(w_ent, shape, "weights")
            orig_open = Path.open
            open_calls = 0

            def _counting_open(self_path, *args, **kwargs):
                nonlocal open_calls
                open_calls += 1
                return orig_open(self_path, *args, **kwargs)

            with patch.object(Path, "open", _counting_open):
                crop = reader((0, 0, 0), (1, 2, 2))
            self.assertEqual(open_calls, 0)
            self.assertEqual(crop.shape, (1, 2, 2))

            # File modification is still detected via os.stat
            w_path = Path(w_ent["path"])
            st = w_path.stat()
            os.utime(w_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            with self.assertRaisesRegex(ValueError, "source changed"):
                reader((0, 0, 0), (1, 2, 2))
            # Restore original mtime so subsequent _write works
            os.utime(w_path, ns=(st.st_atime_ns, st.st_mtime_ns))

            # _write invokes _anchors once, _observations skips SHA-256 hashing, and writes per batch
            class _CountingBytesIO(io.BytesIO):
                def __init__(self) -> None:
                    super().__init__()
                    self.write_calls = 0

                def write(self, b):
                    self.write_calls += 1
                    return super().write(b)

            anchor_calls = 0
            orig_anchors = prepared._anchors

            def _counting_anchors(*args, **kwargs):
                nonlocal anchor_calls
                anchor_calls += 1
                return orig_anchors(*args, **kwargs)

            with (
                patch.object(prepared, "_CROP_NODES", 4),
                patch.object(prepared, "_anchors", _counting_anchors),
                patch.object(
                    prepared.hashlib,
                    "sha256",
                    side_effect=AssertionError("unexpected sha256"),
                ),
            ):
                stream = _CountingBytesIO()
                obs_out = prepared._write(stream, inputs, (1.0, 1.0, 1.0), spill=True)
            self.assertEqual(anchor_calls, 1)
            self.assertTrue(obs_out.all())
            # 1 header + 1 batched anchor write + 6 observation batches (24/4) = 8 writes
            # (far fewer than the 50+ per-edge writes before batching)
            self.assertLessEqual(stream.write_calls, 8)
            self.assertTrue(stream.getvalue().startswith(b"WFROWS1 2 3 4 2 "))

            # Custom 2-arg loader without include_receipts still works with _observations
            def _legacy_loader(lo, hi):
                sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
                return target[sl], weights[sl], observed[sl], {}

            legacy_stream = _CountingBytesIO()
            legacy_obs = prepared._observations(
                legacy_stream, _legacy_loader, shape, (1.0, 1.0, 1.0), spill=False
            )
            self.assertTrue(legacy_obs.all())
            self.assertEqual(legacy_stream.write_calls, 1)

    @unittest.skipUnless(
        SOLVER_LIB.is_file() and NATIVE_BIN.is_file(),
        "libwf_solver.so and sprezzatura-native not built",
    )
    def test_prepared_helpers_load_write_decode_initialize_and_run(self) -> None:
        shape = (2, 2, 2)
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            # Create observation NPYs + fixed NPY + constraint NPZ
            target = np.zeros((*shape, 3), dtype=np.float32)
            target[..., 0] = 1.0
            weights = np.ones(shape, dtype=np.float32)
            observed = np.ones(shape, dtype=np.bool_)
            fixed = np.full(shape, np.nan, dtype=np.float64)
            fixed[0, 0, 0] = 0.0

            def _save_npy(name, arr):
                p = t / name
                np.save(p, arr)
                return {"path": str(p), "sha256": prepared._digest(p)}

            t_ent = _save_npy("target.npy", target)
            w_ent = _save_npy("weights.npy", weights)
            o_ent = _save_npy("observed.npy", observed)
            f_ent = _save_npy("fixed.npy", fixed)

            c_path = t / "constraints.npz"
            np.savez(
                c_path,
                nodes=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64),
                coefficients=np.array(
                    [[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]], dtype=np.float64
                ),
                shape_zyx=np.array(shape, dtype=np.int64),
                weights=np.array([1.0, 2.0, 3.0], dtype=np.float64),
                targets=np.array([0.0, 0.5, 1.0], dtype=np.float64),
                groups=np.array([-1, 0, 0], dtype=np.int64),
            )
            c_ent = {"path": str(c_path), "sha256": prepared._digest(c_path)}

            cfg = {
                "grid": {"shape_zyx": list(shape)},
                "solver": {
                    "device": "cpu",
                    "dtype": "float64",
                    "preconditioner": "jacobi",
                },
                "execution": {},
                "observations": {"target": t_ent, "weights": w_ent, "observed": o_ent},
                "fixed": f_ent,
                "constraints": c_ent,
            }

            # Exercise both spill=False and spill=True in _load, _write, _stencils, _storage, and SpillConstraints.verifier!
            for spill in (False, True):
                inputs = prepared._load(cfg, spill=spill)
                if not spill and inputs[3] is not None:
                    vfn = inputs[3].verifier(
                        np.zeros(shape, dtype=np.float64), [(0, 0.0)], 2
                    )
                    lo0, hi0 = np.array([0, 0, 0], np.int64), np.array(shape, np.int64)
                    self.assertEqual(vfn(lo0, hi0, lo0, hi0, False).shape, shape)
                    self.assertEqual(vfn(lo0, hi0, lo0, hi0, True).shape, shape)
                buf = io.BytesIO()
                obs_out = prepared._write(buf, inputs, (1.0, 1.0, 1.0), spill=spill)
                self.assertTrue(obs_out.all())
                self.assertTrue(buf.getvalue().startswith(b"WFROWS1 2 2 2 1 "))

            # Unpinned constant-gauge constraints path in _load (no fixed, absolute stencil)
            c_gauge = t / "cgauge.npz"
            np.savez(
                c_gauge,
                nodes=np.array([[0]], dtype=np.int64),
                coefficients=np.array([[1.0]], dtype=np.float64),
                shape_zyx=np.array(shape, dtype=np.int64),
                weights=np.array([1.0], dtype=np.float64),
                targets=np.array([5.0], dtype=np.float64),
                groups=np.array([-1], dtype=np.int64),
            )
            cfg_g = {
                **cfg,
                "constraints": {
                    "path": str(c_gauge),
                    "sha256": prepared._digest(c_gauge),
                },
            }
            del cfg_g["fixed"]
            _, _, g_fixed, _ = prepared._load(cfg_g, spill=False)
            self.assertIsNotNone(g_fixed)
            self.assertTrue(np.isnan(g_fixed((0, 0, 0), shape)).all())

            # _load validation errors
            for bad_cfg in (
                {**cfg, "solver": {"device": "cuda", "dtype": "float64"}},
                {**cfg, "order": "x"},
                {**cfg, "observations": {"target": t_ent}},
                {**cfg, "constraints": {"path": str(c_path), "sha256": "0" * 64}},
            ):
                with self.assertRaises(ValueError):
                    prepared._load(bad_cfg, False)

            # _crop_reader error branches (hash mismatch, non-NPY, wrong shape, mutated file, invalid crop, inf fixed)
            with self.assertRaises(ValueError):
                prepared._crop_reader(
                    {"path": t_ent["path"], "sha256": "0" * 64}, (*shape, 3), "target"
                )
            non_npy = t / "raw.bin"
            non_npy.write_bytes(b"NOTNUMPY123")
            with self.assertRaises(ValueError):
                prepared._crop_reader(
                    {"path": str(non_npy), "sha256": prepared._digest(non_npy)},
                    shape,
                    "weights",
                )
            with self.assertRaises(ValueError):
                prepared._crop_reader(w_ent, (1, 1, 1), "weights")
            reader = prepared._crop_reader(w_ent, shape, "weights")
            with self.assertRaises(ValueError):
                reader((0, 0, 0), (5, 2, 2))
            inf_fixed = np.full(shape, np.inf)
            inf_ent = _save_npy("inf_fixed.npy", inf_fixed)
            with self.assertRaises(ValueError):
                prepared._crop_reader(inf_ent, shape, "fixed")((0, 0, 0), shape)

            # _admit_constraints error branches
            with self.assertRaises(ValueError):
                prepared._admit_constraints(io.BytesIO(b"notzip"), False)
            bad_z = io.BytesIO()
            with ZipFile(bad_z, "w", compression=ZIP_DEFLATED) as zf:
                zf.writestr("only.npy", b"x")
            bad_z.seek(0)
            with self.assertRaises(ValueError):
                prepared._admit_constraints(bad_z, False)

            # _array_header error branches (bad version, oversized header, bad dtype kind)
            with self.assertRaises(ValueError):
                prepared._array_header(io.BytesIO(b"\x93NUMPY\x03\x00"), 10, "test")
            with self.assertRaises(ValueError):
                prepared._array_header(
                    io.BytesIO(b"\x93NUMPY\x01\x00\xff\xff"), 10, "test"
                )
            b_str = io.BytesIO()
            np.save(b_str, np.array(["a", "b"]))
            b_str.seek(0)
            with self.assertRaises(ValueError):
                prepared._array_header(b_str, len(b_str.getvalue()), "test")

            # _publish_array (normal, idempotent, read_only, mismatch)
            pub_p = t / "pub.npy"
            res_p = prepared._publish_array(
                pub_p, np.arange(4, dtype=np.float64), False
            )
            self.assertEqual(res_p["path"], str(pub_p))
            prepared._publish_array(pub_p, np.arange(4, dtype=np.float64), True)
            with self.assertRaisesRegex(ValueError, "differs"):
                prepared._publish_array(pub_p, np.zeros(4, dtype=np.float64), True)

            # _decode_report (multi-batch, compare=False/True, errors)
            payload = b'{"nodes":4,"field":[1.0,2.0,3.0,4.0]}\n'
            out_vals = np.empty(4, dtype=np.float64)
            with patch.object(prepared, "_FIELD_BATCH_BYTES", 6):
                hdr = prepared._decode_report(io.BytesIO(payload), out_vals, False)
                self.assertEqual(hdr["nodes"], 4)
                np.testing.assert_array_equal(out_vals, [1, 2, 3, 4])
                prepared._decode_report(io.BytesIO(payload), out_vals, True)
                out_vals[0] = 99.0
                with self.assertRaises(EngineError):
                    prepared._decode_report(io.BytesIO(payload), out_vals, True)
            for bad_stream in (
                b'{"nodes":4}\n',
                b'{"nodes":4,"field":[]}\n',
                b'{"nodes":4,"field":[1.0]XXX',
                b'{"nodes":4,"field":[1.0,2.0]}\n',
            ):
                with self.assertRaises(ValueError):
                    prepared._decode_report(io.BytesIO(bad_stream), np.empty(4), False)

            # _initialize & _spilled_receipt against real sprezzatura-native (resident, spilled, warm seed, snapshot)
            prob = _make_problem()
            pfile = prob.write(t / "init.wfrows")
            s_res = Session(
                pfile, t / "run_res/state", backend="cpu", executable=NATIVE_BIN
            )
            rep_res = prepared._initialize(s_res, b'{"k":1}', None)
            self.assertEqual(rep_res["iterations"], 0)
            with self.assertRaises(FileExistsError):
                prepared._initialize(s_res, b'{"k":1}', None)

            s_sp = Session(
                pfile, t / "run_sp/state", backend="cpu", executable=NATIVE_BIN
            )
            fld = np.empty(8, dtype=np.float64)
            rep_sp = prepared._initialize(s_sp, b'{"k":1}', fld)
            self.assertEqual(rep_sp["nodes"], 8)
            snap_sp = prepared._spilled_receipt(s_sp, "snapshot", fld)
            self.assertIn("generation_sha256", snap_sp)

            s_warm = Session(
                pfile, t / "run_warm/state", backend="cpu", executable=NATIVE_BIN
            )
            rep_w = prepared._initialize(s_warm, b'{"k":1}', None, initial=np.zeros(8))
            self.assertEqual(rep_w["nodes"], 8)
            s_warm2 = Session(
                pfile, t / "run_warm2/state", backend="cpu", executable=NATIVE_BIN
            )
            rep_w2 = prepared._initialize(
                s_warm2, b'{"k":1}', np.empty(8), initial=np.zeros(8)
            )
            self.assertEqual(rep_w2["nodes"], 8)

            # PreparedRun.execute validation & command delegation
            rec_file = t / "r.json"
            rec_file.write_text("{}")
            ws_p = t / "prep_ws"
            ws_p.mkdir()
            (ws_p / "RUN.json").write_text(
                json.dumps(
                    {
                        "schema": "sprezzatura-workspace-v1",
                        "base": str(rec_file.parent.resolve()),
                        "recipe_sha256": "a" * 64,
                    }
                )
            )
            pr = PreparedRun(rec_file, ws_p)
            ok_plan = workflow.Result(
                0,
                json.dumps(
                    {
                        "recipe_sha256": "a" * 64,
                        "solver": {"mode": "session"},
                        "stages": ["prepare", "field"],
                    }
                ),
                None,
            )
            ok_out = workflow.Result(0, json.dumps({"status": "OK"}), None)
            with (
                patch.object(commands, "plan", return_value=ok_plan),
                patch.object(commands, "prepared_build", return_value=ok_out),
                patch.object(commands, "prepared_resume", return_value=ok_out),
                patch.object(commands, "prepared_verify", return_value=ok_out),
            ):
                self.assertEqual(pr.execute("build", 10)["status"], "OK")
                self.assertEqual(
                    pr.execute("resume", 20, until="field")["status"], "OK"
                )
                self.assertEqual(pr.execute("verify", chunk=4)["status"], "OK")
                with self.assertRaises(ValueError):
                    pr.execute("resume", until="render")
            for args_kw in (
                ("bad", None, {}),
                ("build", None, {"until": "field"}),
                ("build", None, {"chunk": 4}),
                ("verify", 10, {}),
                ("build", -1, {}),
            ):
                with self.assertRaises(ValueError):
                    pr.execute(args_kw[0], args_kw[1], **args_kw[2])  # type: ignore[arg-type]

    @unittest.skipUnless(SOLVER_LIB.is_file(), "libwf_solver.so not built")
    def test_migration_archive_rollback_and_errors(self) -> None:
        with self.assertRaises(EngineError):
            migration.migrate("r.json", "src", "dst")

        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            src = t / "legacy"
            info = _make_legacy_v1_checkpoint(
                src, with_coarse=True, with_supervisor=True
            )
            order_npy = t / "order.npy"
            np.save(order_npy, info["order_arr"])

            arch = t / "archived"
            rep = migration.archive(
                src,
                arch,
                checkpoint_sha256=info["checkpoint_sha256"],
                run_sha256=info["run_sha256"],
                order=order_npy,
            )
            self.assertEqual(rep["mode"], "archive-only")

            restored = t / "restored"
            rb = migration.rollback(
                arch,
                restored,
                checkpoint_sha256=info["checkpoint_sha256"],
                run_sha256=info["run_sha256"],
                order=order_npy,
            )
            self.assertEqual(rb["checkpoint_sha256"], info["checkpoint_sha256"])

            # Legacy report without "mode" key supports trust_legacy_report=True
            legacy_arch = t / "legacy_arch"
            migration.archive(
                src,
                legacy_arch,
                checkpoint_sha256=info["checkpoint_sha256"],
                run_sha256=info["run_sha256"],
            )
            mig_json = json.loads((legacy_arch / "MIGRATION.json").read_text())
            del mig_json["mode"]
            (legacy_arch / "MIGRATION.json").write_text(json.dumps(mig_json))
            rb_legacy = migration.rollback(
                legacy_arch,
                t / "restored_legacy",
                checkpoint_sha256=info["checkpoint_sha256"],
                trust_legacy_report=True,
            )
            self.assertEqual(rb_legacy["run_sha256"], info["run_sha256"])

            # Error branches
            with self.assertRaises(ValueError):
                migration.archive(
                    src,
                    t / "e1",
                    checkpoint_sha256="bad",
                    run_sha256=info["run_sha256"],
                )
            with self.assertRaises(FileExistsError):
                migration.archive(
                    src,
                    arch,
                    checkpoint_sha256=info["checkpoint_sha256"],
                    run_sha256=info["run_sha256"],
                )
            with self.assertRaises(ValueError):
                migration.archive(
                    src,
                    src / "inside",
                    checkpoint_sha256=info["checkpoint_sha256"],
                    run_sha256=info["run_sha256"],
                )
            with self.assertRaises(ValueError):
                migration.archive(
                    src,
                    t / "e2",
                    checkpoint_sha256="0" * 64,
                    run_sha256=info["run_sha256"],
                )
            with self.assertRaises(ValueError):
                migration.rollback(
                    arch,
                    t / "e3",
                    checkpoint_sha256=info["checkpoint_sha256"],
                    run_sha256=info["run_sha256"],
                    trust_legacy_report=True,
                )
            with self.assertRaises(ValueError):
                migration.rollback(
                    arch,
                    t / "e4",
                    checkpoint_sha256=info["checkpoint_sha256"],
                    run_sha256="bad",
                )
            with self.assertRaises(ValueError):
                migration.rollback(
                    arch,
                    t / "e5",
                    checkpoint_sha256=info["checkpoint_sha256"],
                    trust_legacy_report=True,
                )

            # Lock contention on _lease
            fd = os.open(src / ".writer.lock", os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "in use"):
                    migration.archive(
                        src,
                        t / "e_lock",
                        checkpoint_sha256=info["checkpoint_sha256"],
                        run_sha256=info["run_sha256"],
                    )
            finally:
                os.close(fd)

            # _record non-finite / non-dict
            with self.assertRaises(ValueError):
                migration._record(b'{"a": NaN}')
            with self.assertRaises(ValueError):
                migration._record(b"[1, 2]")

            # _geometry and _check_inventory error branches
            bad_m = json.loads(json.dumps(info["manifest"]))
            bad_m["identity"]["schema"] = "wrong"
            with self.assertRaises(ValueError):
                migration._geometry(bad_m, info["run_doc"])
            bad_m2 = json.loads(json.dumps(info["manifest"]))
            bad_m2["identity"]["source_identity"]["voxel_um"] = -1
            with self.assertRaises(ValueError):
                migration._geometry(bad_m2, info["run_doc"])
            bad_inv = json.loads(json.dumps(info["manifest"]))
            bad_inv["identity"]["colours"] = 3
            with self.assertRaises(ValueError):
                migration._check_inventory(bad_inv, None)
            bad_inv2 = json.loads(json.dumps(info["manifest"]))
            bad_inv2["progress"]["sweep"] = 99
            with self.assertRaises(ValueError):
                migration._check_inventory(bad_inv2, None)


class WorkerQueueCoverageTests(unittest.TestCase):
    def _make_queue(self, root: Path, **kwargs) -> worker.WorkerQueue:
        bin_sha = kwargs.pop("binary_sha256", "b" * 64)
        pending = root / "pending"
        for sub in ("", "inbox", "claimed", "results", "events", "rejected"):
            d = pending / sub if sub else pending
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(d, 0o700)
        os.chmod(root, 0o700)
        rt = {
            "schema": "sprezzatura-queue-runtime-v1",
            "binary_sha256": bin_sha,
            "catalogue_sha256": CATALOGUE_SHA256,
            "online_fetch_compiled": True,
            "cuda_probe_sha256": kwargs.get("cuda_sha256"),
            "surface_cuda_probe_sha256": kwargs.get("surface_cuda_sha256"),
            "policy": {
                "provider_sha256": kwargs.get("provider_sha256"),
                "checkpoints": kwargs.pop("policy_checkpoints", []),
                "inference_cuda": kwargs.get("inference_cuda", False),
                "inference_cuda_count": kwargs.pop("inference_cuda_count", 2),
                "online_fetch": kwargs.get("online_fetch", False),
                "surface_cuda_sha256": kwargs.get("surface_cuda_sha256"),
                "cudss_sha256": kwargs.get("cudss_sha256"),
            },
        }
        # Strip None optional fields where worker._runtime expects omitted or valid sha
        if rt["cuda_probe_sha256"] is None:
            del rt["cuda_probe_sha256"]
        if rt["surface_cuda_probe_sha256"] is None:
            del rt["surface_cuda_probe_sha256"]
        (pending / "runtime.json").write_bytes(worker.encode(rt))
        return worker.WorkerQueue(root, bin_sha, **kwargs)

    def test_worker_validation_surface_pins_products_and_diagnostics(self) -> None:
        caps = worker.capabilities()
        self.assertTrue(any(c["invocation"] == "run" for c in caps))

        # Controls.arguments error branches
        with self.assertRaises(worker.QueueError):
            worker.Controls().arguments("no-such-op")
        with self.assertRaises(worker.QueueError):
            worker.Controls(until="bad").arguments("run")
        with self.assertRaises(worker.QueueError):
            worker.Controls(iterations=-1).arguments("run")
        with self.assertRaises(worker.QueueError):
            worker.Controls(chunk=4).arguments("run")
        with self.assertRaises(worker.QueueError):
            worker.Controls(keep_sweeps=0).arguments("scroll solve")

        # _inline_options & _workflow_controls
        inline_ok = {
            "schema": "sprezzatura-inline-v1",
            "source": "rev1/vol",
            "voxel-um": 4.0,
            "sheet-step": 1.0,
            "frame": "f1",
            "calibration": "c1",
            "level": 1.0,
            "sheet-lock": True,
            "maxiter": 10,
            "fibres": "rev2/f",
            "fibres-geometry": "rev3/g",
            "surface-cuda": "a" * 64,
            "surface-precision": "fp64",
        }
        expanded = worker._inline_options(inline_ok)
        self.assertEqual(expanded["surface"]["surface_cuda"], "a" * 64)
        for bad_inline in (
            {"schema": "sprezzatura-inline-v1"},
            {**inline_ok, "level": None},
            {k: v for k, v in inline_ok.items() if k != "level"},
            {k: v for k, v in inline_ok.items() if k != "fibres"},
            {**inline_ok, "sheet-lock": 1},
            {**inline_ok, "frame": "--bad"},
            {**inline_ok, "maxiter": -1},
            {**inline_ok, "unknown-key": 1},
        ):
            with self.assertRaises(worker.QueueError):
                worker._inline_options(bad_inline)

        # _workflow_controls branches
        worker._workflow_controls(
            {"mesh": "m", "ct": "c"}, worker.Controls(until="render")
        )
        worker._workflow_controls({"tifxyz": "t"}, worker.Controls(until="render"))
        with self.assertRaises(worker.QueueError):
            worker._workflow_controls({"mesh": "m"}, worker.Controls(chunk=4))
        with self.assertRaises(worker.QueueError):
            worker._workflow_controls(
                {"solver": {"mode": "resident"}}, worker.Controls(iterations=5)
            )
        with self.assertRaises(worker.QueueError):
            worker._workflow_controls(
                {"surface": "not-dict"}, worker.Controls(until="prepare")
            )
        with self.assertRaises(worker.QueueError):
            worker._workflow_controls(
                {"field": "f", "surface": {"slab_cells": 2}},
                worker.Controls(until="field"),
            )

        # _rows_options valid & invalid
        worker._rows_options(
            {
                "schema": "wfrows-v1",
                "action": "solve",
                "input": "r1/p",
                "iterations": 5,
                "events": True,
            }
        )
        worker._rows_options(
            {
                "schema": "wfrows-v1",
                "action": "restart",
                "input": "r1/p",
                "session": "r1/s",
                "generation": "a" * 64,
            }
        )
        worker._rows_options(
            {"schema": "wfrows-v1", "action": "seed", "input": "r1/p", "seed": "r1/sd"}
        )
        with self.assertRaises(worker.QueueError):
            worker._rows_options(
                {"schema": "wfrows-v1", "action": "schedule", "input": "r1/p"}
            )

        # _geometry_inputs valid & errors (including mesh-store & non-mesh tiles)
        self.assertEqual(
            worker.project_inputs(
                "micrometre-mesh",
                {
                    "schema": "micrometre-mesh-v1",
                    "mesh": "r1/m.obj",
                    "origin_xyz": [0, 0, 0],
                    "spacing_xyz": [1, 1, 1],
                    "umbilicus": [[0, 0, 0]],
                    "voxel_um": 4.0,
                },
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "mesh-store",
                {
                    "schema": "mesh-store-v1",
                    "tiles": [{"mesh": "r1/m.obj", "keys": ["0-0-0"]}],
                },
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "materialize-predictions",
                {
                    "schema": "materialize-predictions-v1",
                    "shape_zyx": [4, 4, 4],
                    "tiles": [
                        {
                            "offset_zyx": [0, 0, 0],
                            "probabilities": "r1/p",
                            "support": "r2/s",
                        }
                    ],
                },
            ),
            {"r1", "r2"},
        )
        for op_bad, rec_bad in (
            ("micrometre-mesh", {"schema": "wrong"}),
            (
                "mesh-ct-chunks",
                {
                    "schema": "mesh-ct-chunks-v1",
                    "mesh": "r1/m",
                    "origin_xyz": [0, 0, 0],
                    "spacing_xyz": [0, 1, 1],
                    "shape_zyx": [2, 2, 2],
                    "chunk_zyx": [1, 1, 1],
                },
            ),
            (
                "save-cuts",
                {
                    "schema": "save-cuts-v1",
                    "mesh": "r1/m",
                    "owners": [-1],
                    "directories": ["a"],
                },
            ),
            ("mesh-store", {"schema": "mesh-store-v1", "tiles": []}),
        ):
            with self.assertRaises(worker.QueueError):
                worker.project_inputs(op_bad, rec_bad)

        # surface_plugin_pins all branches
        pin_s, pin_c = "a" * 64, "c" * 64
        self.assertEqual(
            worker.surface_plugin_pins(
                "run",
                {
                    "surface": {
                        "surface_cuda": pin_s,
                        "cudss": pin_c,
                        "flattening": "cuda-slim",
                    }
                },
                None,
                surface_cuda_sha256=pin_s,
                cudss_sha256=pin_c,
            ),
            (pin_s, pin_c),
        )
        for bad_doc, s_pin, c_pin in (
            ({"cudss": pin_c}, None, None),
            ({"cudss": "BAD"}, None, pin_c),
            ({"cudss": "f" * 64}, None, pin_c),
            ({"surface_cuda": pin_s}, None, None),
            ({"surface_cuda": "BAD"}, pin_s, None),
            ({"surface_cuda": "f" * 64}, pin_s, None),
            ({"flattening": "cuda-slim"}, None, None),
            ({"flattening": "cuda-slim"}, pin_s, None),
        ):
            with self.assertRaises(worker.QueueError):
                worker.surface_plugin_pins(
                    "run", bad_doc, None, surface_cuda_sha256=s_pin, cudss_sha256=c_pin
                )

        # project_inputs & _terminal_inputs across diverse operations
        self.assertEqual(
            worker.project_inputs(
                "multi-turn",
                {
                    "schema": "sprezzatura-multi-turn-v1",
                    "action": "hybrid",
                    "manifest": "r1/m.json",
                },
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "reconstruct",
                {
                    "schema": "sprezzatura-reconstruct-v1",
                    "ct": "r1/ct",
                    "voxel_um": 7.91,
                },
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "benchmark",
                {
                    "schema": "sprezzatura-benchmark-v1",
                    "mode": "synthetic",
                    "seconds": 10,
                },
            ),
            set(),
        )
        self.assertEqual(
            worker.project_inputs("fetch-zarr", {"config": {}, "online": True}),
            set(),
        )
        self.assertEqual(
            worker.project_inputs("decimate-obj", {"input": "r1/m.obj", "factor": 0.5}),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "extract-sheet",
                {
                    "ct": {
                        "url": "https://example.org/z",
                        "cache_dir": "r1/cache",
                        "online": False,
                    },
                    "field": "r2/f",
                },
            ),
            {"r1", "r2"},
        )
        self.assertTrue(
            worker._volume_online_requested(
                "extract-sheet", {"ct": {"url": "https://e/z", "online": True}}
            )
        )
        self.assertEqual(worker.project_inputs("scroll plan", {}), set())
        self.assertEqual(worker.project_inputs("hash", {"source": "r1/a"}), {"r1"})
        self.assertEqual(
            worker.project_inputs(
                "classify-predicates",
                {"schema": "predicates-v1", "mode": "contact", "rows": "r1/r.npy"},
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "orient-grid",
                {
                    "schema": "grid-orientation-v1",
                    "grid": "r1/g.npz",
                    "spiral_outward_sense": "CW",
                    "column_ranges": [[0, 10]],
                },
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "scroll site",
                {"schema": "scroll-site-v1", "renders": "r1/r", "title": "T"},
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "assemble-patches",
                {
                    "schema": "patch-assembly-v1",
                    "charts": [{"mesh": "r1/c.obj", "source_ids": [0, 1]}],
                },
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs(
                "consensus",
                {"schema": "consensus-v1", "field": "r1/f", "constraints": "r2/c"},
            ),
            {"r1", "r2"},
        )
        self.assertEqual(
            worker.project_inputs(
                "export-uvw", {"reference": {"original": "r1/orig"}, "mesh": "r2/m"}
            ),
            {"r1", "r2"},
        )
        self.assertEqual(
            worker.project_inputs(
                "recover-field",
                {"inputs": {"target": "r1/f"}, "restart_solver": {"device": "cpu"}},
            ),
            {"r1"},
        )
        self.assertEqual(
            worker.project_inputs("spiral-quality", {"turns": [{"tifxyz": "r1/t"}]}),
            {"r1"},
        )
        with self.assertRaises(worker.QueueError):
            worker.project_inputs("run", {"args": []})
        with self.assertRaises(worker.QueueError):
            worker.project_inputs("demo", {"extra": 1})
        with self.assertRaises(worker.QueueError):
            worker._relative_cache_dir("/abs/path")

        # _product_name & _product_stage
        self.assertEqual(
            worker._product_name("consensus", "residual.npy"), "residual.npy"
        )
        self.assertEqual(
            worker._product_name("classify-predicates", "codes.npy"), "codes.npy"
        )
        self.assertEqual(worker._product_name("orient-grid", "grid.npy"), "grid.npy")
        self.assertEqual(
            worker._product_name("assemble-patches", "chart-0.obj"), "chart-0.obj"
        )
        self.assertEqual(
            worker._product_name("scroll site", "site/index.html"), "site~index.html"
        )
        self.assertEqual(
            worker._product_name("scroll prepare", "complete/target.npy"),
            "complete~target.npy",
        )
        self.assertEqual(
            worker._product_name("scroll solve", "sweep-1/field.npy"),
            "sweep-1~field.npy",
        )
        self.assertEqual(
            worker._product_name("scroll tiles", "merged/mesh/data/mesh.obj"),
            "merged~mesh~data~mesh.obj",
        )
        self.assertEqual(
            worker._product_name("sheets", "complete/stitched/mesh.obj"),
            "complete~stitched~mesh.obj",
        )
        self.assertEqual(
            worker._product_name(
                "scroll run", "products/sheet-0001/render/data/tifxyz/meta.json"
            ),
            "products~sheet-0001~render~data~tifxyz~meta.json",
        )
        self.assertEqual(worker._product_stage("extract-range", "x"), "extract-range")
        self.assertEqual(
            worker._product_stage("sheets", "complete/stitched/mesh.obj"), "stitch"
        )
        self.assertEqual(
            worker._product_stage("scroll solve", "sweep-1/field.npy"), "solve"
        )
        self.assertEqual(
            worker._product_stage("scroll prepare", "complete/target.npy"), "prepare"
        )
        self.assertEqual(
            worker._product_stage("consensus", "residual.npy"), "consensus"
        )
        with self.assertRaises(ValueError):
            worker._product_name("consensus", "secret.txt")
        with self.assertRaises(ValueError):
            worker._product_name("sheets", "mesh/data/mesh.obj")

        # _diagnostic every category
        for res_doc, expected_cat in (
            (
                {
                    "verification_refused": True,
                    "error": "worker: workspace digest mismatch",
                },
                "manifest_mismatch",
            ),
            (
                {"verification_refused": True, "error": "chunk error"},
                "verification_refused",
            ),
            ({"status": "RECONCILIATION_REQUIRED", "error": "lost"}, "interrupted"),
            (
                {
                    "status": "FAILED",
                    "error": "field failed convergence or independent verification: 1e-2",
                },
                "convergence",
            ),
            (
                {"status": "FAILED", "error": "CT differs from Original reference"},
                "input",
            ),
            ({"status": "FAILED", "error": "missing JSON member voxel_um"}, "input"),
            ({"status": "FAILED", "error": "expected JSON array"}, "input"),
            (
                {"status": "FAILED", "error": "surface.width must be at least 2"},
                "input",
            ),
            ({"status": "FAILED", "error": "expected pages array"}, "input"),
            (
                {"status": "FAILED", "error": "count: expected nonnegative integer"},
                "input",
            ),
            ({"status": "FAILED", "error": "bad solver.dtype value"}, "input"),
            ({"status": "FAILED", "error": "invalid winding pages[0]"}, "input"),
            ({"status": "FAILED", "error": "bad csr offsets"}, "input"),
            (
                {"status": "FAILED", "error": "completely unknown internal crash"},
                "failure",
            ),
        ):
            self.assertEqual(worker._diagnostic(res_doc)["category"], expected_cat)

        # _public_event & _sanitize_public_text
        ev = worker._public_event(
            json.dumps(
                {
                    "event": "log",
                    "stage": "field",
                    "seq": 1,
                    "elapsed_s": 0.5,
                    "ts": "2026-12-29T00:00:00Z",
                    "level": "INFO",
                    "component": "solver/core",
                    "message": "read /secret/path/file.npy ok",
                }
            ).encode()
        )
        self.assertEqual(ev["event"], "log")
        self.assertNotIn("/secret/path", ev["message"])
        ev_unk = worker._public_event(b'{"event":"mystery"}')
        self.assertEqual(ev_unk["event"], "other")

        # encode size limit
        with self.assertRaises(worker.QueueError):
            worker.encode({"big": "x" * ((1 << 20) + 10)})

    def test_worker_queue_full_lifecycle_events_logs_report_products_and_recovery(
        self,
    ) -> None:
        pin_cuda = "1" * 64
        pin_surf = "2" * 64
        pin_cudss = "3" * 64
        pin_prov = "4" * 64
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            # Pre-stage a checkpoint file to get its sha for policy_checkpoints
            job = root / "job1"
            work = job / "work"
            work.mkdir(mode=0o700, parents=True)
            os.chmod(job, 0o700)
            ckpt_file = work / "model.pt"
            ckpt_file.write_bytes(b"fake-checkpoint")
            ckpt_sha = _sha_bytes(b"fake-checkpoint")

            q = self._make_queue(
                root,
                cuda_sha256=pin_cuda,
                surface_cuda_sha256=pin_surf,
                cudss_sha256=pin_cudss,
                provider_sha256=pin_prov,
                inference_cuda=True,
                online_fetch=True,
                policy_checkpoints=[ckpt_sha],
            )
            rt = q.check_runtime()
            self.assertTrue(rt["online_fetch_authorized"])
            self.assertTrue(rt["inference_cuda_authorized"])
            self.assertTrue(rt["cuda_slim_authorized"])

            # 1) Prepare & submit via commit_intent + recover + request_stop
            recipe = {
                "solver": {"mode": "session", "maxiter": 100},
                "surface": {
                    "surface_cuda": pin_surf,
                    "cudss": pin_cudss,
                    "flattening": "cuda-slim",
                },
            }
            meta = q.prepare(job, "run", recipe, None, worker.Controls(iterations=10))
            self.assertEqual(meta["surface_cuda_sha256"], pin_surf)

            intents = []
            resp = q.submit(
                job,
                meta,
                commit_intent=lambda intent, r: intents.append((intent, r)),
            )
            self.assertEqual(resp["status"], "QUEUED")
            attempt = resp["attempt_id"]

            # Idempotent recover after delivery (staged gone, inbox visible)
            q.recover(job, intents[0][0])

            # Status QUEUED + request_stop
            st_q = q.status(job)
            self.assertEqual(st_q["status"], "QUEUED")
            stop_r = q.request_stop(job, attempt)
            self.assertEqual(stop_r["status"], "STOP_REQUESTED")
            # Idempotent second request_stop
            self.assertEqual(q.request_stop(job, attempt)["status"], "STOP_REQUESTED")
            self.assertTrue(q.status(job)["stop_requested"])

            # Move from inbox -> claimed => RUNNING
            inbox_f = root / "pending/inbox" / f"{attempt}.json"
            claimed_f = root / "pending/claimed" / f"{attempt}.json"
            inbox_f.rename(claimed_f)
            self.assertEqual(q.status(job)["status"], "RUNNING")

            # Write structured events log and exercise attempt_events, attempt_logs, attempt_report
            assign_sha = st_q["assignment_sha256"]
            ev_log = work / f".events-{assign_sha}.jsonl"
            ev_lines = [
                json.dumps(
                    {
                        "event": "run.start",
                        "stage": "prepare",
                        "ts": "2026-12-29T00:00:01Z",
                        "level": "INFO",
                        "component": "engine",
                    }
                ),
                json.dumps({"event": "heartbeat", "elapsed_s": 0.1}),
                json.dumps(
                    {
                        "event": "log",
                        "stage": "field",
                        "level": "WARN",
                        "component": "pcg",
                        "message": "slow /tmp/a/b",
                        "elapsed_s": 0.5,
                    }
                ),
                json.dumps({"event": "warning", "stage": "field", "component": "pcg"}),
                json.dumps(
                    {
                        "event": "error",
                        "stage": "field",
                        "component": "pcg",
                        "exit_code": 0,
                    }
                ),
            ]
            ev_log.write_bytes(("\n".join(ev_lines) + "\n").encode())

            evs = q.attempt_events(job, st_q, cursor=0, limit=2)
            self.assertEqual(len(evs["events"]), 2)
            self.assertIsNotNone(evs["next_cursor"])
            evs2 = q.attempt_events(job, st_q, cursor=evs["next_cursor"], limit=10)
            self.assertEqual(len(evs2["events"]), 3)

            logs = q.attempt_logs(
                job,
                st_q,
                level="WARN",
                stage="field",
                component="pcg",
                heartbeats=False,
            )
            self.assertEqual(len(logs["logs"]), 3)
            logs_hb = q.attempt_logs(job, st_q, heartbeats=True)
            self.assertEqual(len(logs_hb["logs"]), 5)

            rep = q.attempt_report(job, st_q)
            self.assertEqual(rep["event_count"], 5)
            self.assertEqual(rep["stages"], ["prepare", "field"])
            self.assertEqual(len(rep["warnings"]), 1)
            self.assertEqual(len(rep["errors"]), 1)

            # Publish SUCCEEDED result + products -> list_products, product, open_product!
            prod_dir = work / "product/field/data"
            prod_dir.mkdir(parents=True)
            prod_bytes = b"fake-field-npy"
            (prod_dir / "field.npy").write_bytes(prod_bytes)
            prod_sha = _sha_bytes(prod_bytes)
            (work / "product/RUN.json").write_bytes(b'{"manifest":1}')
            manifest_sha = _sha_bytes(b'{"manifest":1}')

            res_dir = root / "pending/results" / attempt
            res_dir.mkdir(mode=0o700)
            completion = {
                "schema": "sprezzatura-completion-v1",
                "attempt_id": attempt,
                "assignment_sha256": assign_sha,
                "exit_code": 0,
                "manifest_sha256": manifest_sha,
                "surface_cuda_sha256": pin_surf,
                "cudss_sha256": pin_cudss,
                "process_identity": {
                    "binary_sha256": q.binary_sha256,
                    "argv_sha256": st_q["argv_sha256"],
                },
                "products": {"field/data/field.npy": prod_sha},
                "result": {"ok": True},
            }
            comp_raw = worker.encode(completion)
            (res_dir / "result.json").write_bytes(comp_raw)
            (res_dir / "event.json").write_bytes(
                worker.encode(
                    {
                        "schema": "sprezzatura-queue-event-v1",
                        "attempt_id": attempt,
                        "assignment_sha256": assign_sha,
                        "status": "SUCCEEDED",
                        "exit_code": 0,
                        "result_sha256": _sha_bytes(comp_raw),
                    }
                )
            )
            st_ok = q.status(job)
            self.assertEqual(st_ok["status"], "SUCCEEDED")
            # request_stop on terminal state returns state directly
            self.assertEqual(q.request_stop(job, attempt)["status"], "SUCCEEDED")

            lp = q.list_products(job, limit=1)
            self.assertEqual(len(lp["items"]), 1)
            self.assertEqual(lp["items"][0]["name"], "field.npy")
            ppath, psha = q.product(job, "field.npy")
            self.assertEqual(psha, prod_sha)
            self.assertTrue(ppath.is_file())
            # Cached hit in _verified_products on second open
            with q.open_product(job, "field.npy")[0] as stream:
                self.assertEqual(stream.read(), prod_bytes)

            # Submit action="verify" -> then simulate verification_refused FAILED restoring verified_base!
            v_resp = q.submit(job, st_ok, worker.Controls(chunk=4), action="verify")
            v_att = v_resp["attempt_id"]
            v_inbox = root / "pending/inbox" / f"{v_att}.json"
            v_claimed = root / "pending/claimed" / f"{v_att}.json"
            v_inbox.rename(v_claimed)
            v_st = q.status(job)
            v_res = root / "pending/results" / v_att
            v_res.mkdir(mode=0o700)
            v_fail = {
                "schema": "sprezzatura-queue-event-v1",
                "attempt_id": v_att,
                "assignment_sha256": v_st["assignment_sha256"],
                "status": "FAILED",
                "exit_code": 1,
                "error": "resident verification refuses chunk override",
                "verification_refused": True,
            }
            vf_raw = worker.encode(v_fail)
            (v_res / "result.json").write_bytes(vf_raw)
            (v_res / "event.json").write_bytes(
                worker.encode({**v_fail, "result_sha256": _sha_bytes(vf_raw)})
            )
            st_refused = q.status(job)
            self.assertTrue(st_refused["verification_refused"])
            self.assertEqual(st_refused["publication_attempt_id"], attempt)
            self.assertEqual(st_refused["products"], {"field.npy": prod_sha})

            # 2) Prepare inference job + export-afv with recipe_bytes + scroll run with source
            job_inf = root / "job_inf"
            (job_inf / "work").mkdir(mode=0o700, parents=True)
            os.chmod(job_inf, 0o700)
            (job_inf / "work/ckpt.pt").write_bytes(b"fake-checkpoint")
            meta_inf = q.prepare(
                job_inf,
                "infer",
                {
                    "checkpoint": "ckpt.pt",
                    "model": "sd2",
                    "device": "cuda:0",
                    "config": {"ct": "r1/ct"},
                },
                None,
                worker.Controls(),
            )
            self.assertEqual(meta_inf["checkpoint_sha256"], ckpt_sha)

            job_afv = root / "job_afv"
            (job_afv / "work").mkdir(mode=0o700, parents=True)
            os.chmod(job_afv, 0o700)
            afv_rec = {"afv": "r1/a"}
            afv_bytes = b'{"afv": "r1/a"}'
            q.prepare(
                job_afv,
                "export-afv",
                afv_rec,
                None,
                worker.Controls(),
                recipe_bytes=afv_bytes,
            )

            job_sr = root / "job_sr"
            (job_sr / "work").mkdir(mode=0o700, parents=True)
            os.chmod(job_sr, 0o700)
            meta_sr = q.prepare(
                job_sr,
                "scroll run",
                {"source": "source.json"},
                {"solver": {"device": "cpu"}},
                worker.Controls(),
            )
            self.assertIn("source_sha256", meta_sr)
            # Submit with before_publish callback
            bp = []
            r_sr = q.submit(
                job_sr, meta_sr, before_publish=lambda m, r: bp.append(r["attempt_id"])
            )
            self.assertEqual(bp, [r_sr["attempt_id"]])

            # Simulate REJECTED entry
            att_sr = r_sr["attempt_id"]
            q.status(job_sr)
            rej_dir = root / "pending/rejected" / att_sr
            rej_dir.mkdir(mode=0o700)
            (root / "pending/inbox" / f"{att_sr}.json").rename(rej_dir / "entry")
            (rej_dir / "event.json").write_bytes(
                worker.encode(
                    {
                        "schema": "sprezzatura-queue-event-v1",
                        "status": "REJECTED",
                        "exit_code": 6,
                        "entry": f"{att_sr}.json",
                        "error": "missing JSON member grid",
                    }
                )
            )
            self.assertEqual(q.status(job_sr)["status"], "REJECTED")

            # Missing folder -> ENGINE_NOT_FOUND
            with self.assertRaises(worker.QueueError):
                q.status(root / "no_such_job")
            # Invalid event cursor / log level / product limit
            with self.assertRaises(worker.QueueError):
                q.attempt_events(job, st_q, cursor=-1)
            with self.assertRaises(worker.QueueError):
                q.attempt_logs(job, st_q, level="NOPE")
            with self.assertRaises(worker.QueueError):
                q.list_products(job, limit=0)
            with self.assertRaises(worker.QueueError):
                q.list_products(job, cursor="bad:cursor")
            with self.assertRaises(worker.QueueError):
                q.open_product(job, "nonexistent.npy")

    def test_worker_extra_branches_and_edge_cases(self) -> None:
        # Extra _geometry_inputs, _volume_online_requested, project_inputs, validate branches
        self.assertTrue(worker._volume_online_requested("fetch-zarr", {"online": True}))
        self.assertFalse(worker._volume_online_requested("run", {}))
        self.assertFalse(worker._volume_online_requested("fibres", {"config": "bad"}))

        for op_bad, rec_bad in (
            (
                "mesh-ct-chunks",
                {
                    "schema": "mesh-ct-chunks-v1",
                    "mesh": "r1/m",
                    "origin_xyz": [0, 0, 0],
                    "spacing_xyz": [1, 1, 1],
                    "shape_zyx": [0, 2, 2],
                    "chunk_zyx": [1, 1, 1],
                },
            ),
            (
                "micrometre-mesh",
                {
                    "schema": "micrometre-mesh-v1",
                    "mesh": "r1/m",
                    "origin_xyz": [0, 0],
                    "spacing_xyz": [1, 1, 1],
                    "umbilicus": [],
                    "voxel_um": 1.0,
                },
            ),
            (
                "micrometre-mesh",
                {
                    "schema": "micrometre-mesh-v1",
                    "mesh": "r1/m",
                    "origin_xyz": [0, 0, 0],
                    "spacing_xyz": [1, 1, 1],
                    "umbilicus": [],
                    "voxel_um": 0,
                },
            ),
            (
                "micrometre-mesh",
                {
                    "schema": "micrometre-mesh-v1",
                    "mesh": "r1/m",
                    "origin_xyz": [0, 0, 0],
                    "spacing_xyz": [1, 1, 1],
                    "umbilicus": ["bad"],
                    "voxel_um": 1.0,
                },
            ),
            (
                "save-cuts",
                {
                    "schema": "save-cuts-v1",
                    "mesh": "r1/m",
                    "owners": [0],
                    "directories": [123],
                },
            ),
            (
                "mesh-ct-chunks",
                {
                    "schema": "mesh-ct-chunks-v1",
                    "mesh": "r1/m",
                    "origin_xyz": [0, 0, 0],
                    "spacing_xyz": [1, 1, 1],
                    "shape_zyx": [2, 2, 2],
                    "chunk_zyx": [1, 1, 1],
                    "margin": -1,
                },
            ),
            (
                "stream-triangles",
                {
                    "schema": "stream-triangles-v1",
                    "store": "r1/s",
                    "receipt_sha256": "a" * 64,
                    "batch": 0,
                },
            ),
            (
                "stream-triangles",
                {
                    "schema": "stream-triangles-v1",
                    "store": "r1/s",
                    "receipt_sha256": "BAD",
                    "batch": 1,
                },
            ),
            ("multi-turn", {"schema": "bad"}),
            ("reconstruct", {"schema": "bad"}),
            ("benchmark", {"schema": "sprezzatura-benchmark-v1", "seconds": 9999}),
            ("fetch-zarr", {"config": {}, "online": True, "cache": "r1/c"}),
            ("decimate-obj", {"input": "r1/m"}),
            ("infer", {"checkpoint": "c", "config": {"ct": "r1/c"}, "model": "bad"}),
            ("query-uvw", {"reference": "bad"}),
            (
                "recover-field",
                {"inputs": {"target": "r1/t"}, "restart_solver": {"device": "cuda:0"}},
            ),
            ("spiral-quality", {"turns": "not-list"}),
            ("extract-sheet", {"online": "yes", "field": "r1/f"}),
            ("extract-sheet", {"ct": {"url": ""}, "field": "r1/f"}),
            (
                "extract-sheet",
                {"ct": {"url": "https://e/z", "online": "yes"}, "field": "r1/f"},
            ),
            ("extract-sheet", {"ct": {"url": "https://e/z"}, "field": "r1/f"}),
            ("recover-tiles", {"tiles": "r1"}),
            ("hash", {"source": "r1/a", "extra": 1}),
            ("classify-predicates", {"schema": "bad"}),
            ("orient-grid", {"schema": "bad"}),
            ("scroll site", {"schema": "bad"}),
            ("assemble-patches", {"schema": "bad"}),
            ("consensus", {"schema": "bad"}),
        ):
            with self.assertRaises(worker.QueueError):
                worker.project_inputs(op_bad, rec_bad)

        # validate reconstruct/benchmark solver_device and bad CUDA run
        self.assertTrue(
            worker.validate(
                "reconstruct",
                {
                    "schema": "sprezzatura-reconstruct-v1",
                    "ct": "r1/ct",
                    "voxel_um": 4.0,
                    "solver_device": "cuda:0",
                },
                None,
                worker.Controls(),
            )
        )
        with self.assertRaises(worker.QueueError):
            worker.validate(
                "benchmark",
                {"schema": "sprezzatura-benchmark-v1", "solver_device": "cuda:1"},
                None,
                worker.Controls(),
            )
        with self.assertRaises(worker.QueueError):
            worker.validate(
                "run",
                {"solver": {"device": "cuda:0", "mode": "session"}},
                None,
                worker.Controls(),
            )
        with self.assertRaises(worker.QueueError):
            worker.validate("unknown", {}, None, worker.Controls())  # type: ignore[arg-type]

        # Queue runtime / admit / attempt / events / logs / report edge cases
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            os.chmod(root, 0o700)
            with self.assertRaises(worker.QueueError):
                worker.WorkerQueue(root, "bad-sha")

            q = self._make_queue(root, cuda_sha256="1" * 64)
            # Draining queue STOP marker blocks submission
            job = root / "j_drain"
            (job / "work").mkdir(mode=0o700, parents=True)
            os.chmod(job, 0o700)
            m = q.prepare(job, "scroll solve", {}, None, worker.Controls(iterations=2))
            (root / "pending/STOP").write_bytes(b"")
            with self.assertRaisesRegex(worker.QueueError, "draining"):
                q.submit(job, m)
            (root / "pending/STOP").unlink()

            # Submit scroll solve, then simulate PAUSED with sweep_cursor, then rewind error, then AUDIT_FAILED
            r_ss = q.submit(job, m)
            att = r_ss["attempt_id"]
            st0 = q.status(job)
            (root / "pending/inbox" / f"{att}.json").rename(
                root / "pending/claimed" / f"{att}.json"
            )
            res_d = root / "pending/results" / att
            res_d.mkdir(mode=0o700)
            paused_comp = {
                "schema": "sprezzatura-completion-v1",
                "attempt_id": att,
                "assignment_sha256": st0["assignment_sha256"],
                "exit_code": 3,
                "manifest_sha256": "e" * 64,
                "process_identity": {
                    "binary_sha256": q.binary_sha256,
                    "argv_sha256": st0["argv_sha256"],
                },
                "products": {"sweep-2/field.npy": "f" * 64},
                "result": {
                    "sweeps": 2,
                    "session_cursor": {"iterations": 2, "default_iterations": 4},
                },
            }
            pc_raw = worker.encode(paused_comp)
            (res_d / "result.json").write_bytes(pc_raw)
            (res_d / "event.json").write_bytes(
                worker.encode(
                    {
                        "schema": "sprezzatura-queue-event-v1",
                        "attempt_id": att,
                        "assignment_sha256": st0["assignment_sha256"],
                        "status": "PAUSED",
                        "exit_code": 3,
                        "result_sha256": _sha_bytes(pc_raw),
                    }
                )
            )
            st_paused = q.status(job)
            self.assertEqual(st_paused["status"], "PAUSED")
            self.assertEqual(st_paused["sweep_cursor"], 2)
            self.assertEqual(st_paused["session_cursor"]["iterations"], 2)

            # Rewind sweep_cursor refused & scroll solve verify with chunk refused
            with self.assertRaisesRegex(worker.QueueError, "Cannot rewind"):
                q.submit(job, st_paused, worker.Controls(iterations=1), action="resume")
            with self.assertRaisesRegex(worker.QueueError, "saved chunk size"):
                q.submit(job, st_paused, worker.Controls(chunk=4), action="verify")
            # Both commit_intent and before_publish refused
            with self.assertRaisesRegex(worker.QueueError, "one publication callback"):
                q.submit(
                    job,
                    st_paused,
                    worker.Controls(iterations=3),
                    action="resume",
                    before_publish=lambda *_: None,
                    commit_intent=lambda *_: None,
                )

            # Switch to AUDIT_FAILED status (exit_code 4)
            audit_comp = {**paused_comp, "exit_code": 4}
            ac_raw = worker.encode(audit_comp)
            (res_d / "result.json").write_bytes(ac_raw)
            (res_d / "event.json").write_bytes(
                worker.encode(
                    {
                        "schema": "sprezzatura-queue-event-v1",
                        "attempt_id": att,
                        "assignment_sha256": st0["assignment_sha256"],
                        "status": "AUDIT_FAILED",
                        "exit_code": 4,
                        "result_sha256": _sha_bytes(ac_raw),
                    }
                )
            )
            st_af = q.status(job)
            self.assertEqual(st_af["status"], "AUDIT_FAILED")
            self.assertEqual(st_af["diagnostic"]["category"], "audit_failed")

            # attempt_events / attempt_logs / attempt_report error branches (missing log cursor>0, truncated terminal event, bad cursor)
            with self.assertRaises(worker.QueueError):
                q.attempt_events(job, st0, cursor=5)
            with self.assertRaises(worker.QueueError):
                q.attempt_logs(job, st0, cursor=5)

            ev_log = job / "work" / f".events-{st0['assignment_sha256']}.jsonl"
            ev_log.write_bytes(
                b'{"event":"warning","stage":"field"}\n'
                b'{"event":"error","stage":"field"}\n'
                b'{"event":"progress","stage":"field"}\n'
            )
            # Implicit log-level ranking filter in attempt_logs (no explicit "level" field)
            self.assertEqual(len(q.attempt_logs(job, st0, level="ERROR")["logs"]), 1)
            self.assertEqual(len(q.attempt_logs(job, st0, level="WARN")["logs"]), 2)
            # Cursor not immediately following newline
            with self.assertRaises(worker.QueueError):
                q.attempt_events(job, st0, cursor=3)
            with self.assertRaises(worker.QueueError):
                q.attempt_logs(job, st0, cursor=3)
            # Truncated event on terminal attempt fails closed
            ev_log.write_bytes(b'{"event":"log"}')
            with self.assertRaises(worker.QueueError):
                q.attempt_events(job, st0)
            with self.assertRaises(worker.QueueError):
                q.attempt_logs(job, st0)
            with self.assertRaises(worker.QueueError):
                q.attempt_report(job, st0)
            # Oversize event fails closed
            ev_log.write_bytes(b"a" * 65540 + b"\n")
            with self.assertRaises(worker.QueueError):
                q.attempt_events(job, st0)
            with self.assertRaises(worker.QueueError):
                q.attempt_logs(job, st0)
            with self.assertRaises(worker.QueueError):
                q.attempt_report(job, st0)

            # Malformed runtime.json raises ENGINE_INCOMPATIBLE
            (root / "pending/runtime.json").write_bytes(b'{"policy":{"unknown":1}}')
            with self.assertRaises(worker.QueueError):
                q.check_runtime()


if __name__ == "__main__":
    unittest.main()
