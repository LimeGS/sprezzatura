"""Unit and regression tests for incremental WorkerQueue.attempt_report caching."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python/sprezzatura/src"))

from sprezzatura import worker
from sprezzatura._queue_catalogue import CATALOGUE_SHA256


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_queue_fixture(
    tmp: Path,
) -> tuple[Path, Path, dict, Path, str]:
    """Create a valid WorkerQueue root, submitted RUNNING job, and metadata."""
    root = tmp.resolve()
    bin_sha = "b" * 64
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
        "policy": {
            "provider_sha256": None,
            "checkpoints": [],
            "inference_cuda": False,
            "inference_cuda_count": 0,
            "online_fetch": False,
            "surface_cuda_sha256": None,
            "cudss_sha256": None,
        },
    }
    (pending / "runtime.json").write_bytes(worker.encode(rt))

    q = worker.WorkerQueue(root, bin_sha)
    job = root / "job1"
    work = job / "work"
    work.mkdir(mode=0o700, parents=True)
    os.chmod(job, 0o700)

    meta = q.prepare(
        job,
        "run",
        {"solver": {"mode": "session", "maxiter": 100}},
        None,
        worker.Controls(iterations=10),
    )
    resp = q.submit(job, meta)
    attempt = resp["attempt_id"]
    (pending / "inbox" / f"{attempt}.json").rename(
        pending / "claimed" / f"{attempt}.json"
    )
    st_running = q.status(job)
    ev_log = work / f".events-{st_running['assignment_sha256']}.jsonl"
    return root, job, st_running, ev_log, bin_sha


def _write_terminal_result(
    root: Path,
    job: Path,
    meta: dict,
    *,
    status: str = "SUCCEEDED",
    exit_code: int = 0,
) -> None:
    """Transition the attempt from RUNNING to a terminal state."""
    attempt_id = meta["attempt_id"]
    assign_sha = meta["assignment_sha256"]

    work = job / "work"
    prod_dir = work / "product"
    prod_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = b'{"manifest":1}'
    (prod_dir / "RUN.json").write_bytes(manifest_bytes)
    manifest_sha = _sha_bytes(manifest_bytes)

    res_dir = root / "pending" / "results" / attempt_id
    res_dir.mkdir(mode=0o700, exist_ok=True)

    completion = {
        "schema": "sprezzatura-completion-v1",
        "attempt_id": attempt_id,
        "assignment_sha256": assign_sha,
        "exit_code": exit_code,
        "manifest_sha256": manifest_sha,
        "process_identity": {
            "binary_sha256": "b" * 64,
            "argv_sha256": meta["argv_sha256"],
        },
        "products": {},
        "result": {"ok": True},
    }
    comp_raw = worker.encode(completion)
    (res_dir / "result.json").write_bytes(comp_raw)
    event_record = {
        "schema": "sprezzatura-queue-event-v1",
        "attempt_id": attempt_id,
        "assignment_sha256": assign_sha,
        "status": status,
        "exit_code": exit_code,
        "result_sha256": _sha_bytes(comp_raw),
    }
    (res_dir / "event.json").write_bytes(worker.encode(event_record))


def _event_line(payload: dict) -> bytes:
    return (json.dumps(payload) + "\n").encode()


class AttemptReportCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        worker._ATTEMPT_REPORT_CACHE.clear()

    def tearDown(self) -> None:
        worker._ATTEMPT_REPORT_CACHE.clear()

    def test_warm_and_incremental_polls_do_not_rescan_parsed_bytes(self) -> None:
        """Regression test: warm polls parse 0 events; appends parse only new events."""
        with tempfile.TemporaryDirectory() as td:
            root, job, meta, ev_log, bin_sha = _make_queue_fixture(Path(td))
            initial = b"".join(
                [
                    _event_line(
                        {
                            "event": "run.start",
                            "stage": "prepare",
                            "level": "INFO",
                            "component": "engine",
                            "elapsed_s": 0.1,
                        }
                    ),
                    _event_line(
                        {
                            "event": "warning",
                            "stage": "field",
                            "component": "pcg",
                            "elapsed_s": 0.4,
                        }
                    ),
                    _event_line(
                        {
                            "event": "log",
                            "stage": "field",
                            "level": "DEBUG",
                            "component": "pcg",
                            "message": "iter 1",
                        }
                    ),
                ]
            )
            ev_log.write_bytes(initial)

            q1 = worker.WorkerQueue(root, bin_sha)
            q2 = worker.WorkerQueue(root, bin_sha)

            with mock.patch.object(
                worker, "_public_event", wraps=worker._public_event
            ) as spy:
                rep1 = q1.attempt_report(job, meta)
                self.assertEqual(spy.call_count, 3)

                # Second call on a brand-new WorkerQueue instance hits shared cache.
                rep2 = q2.attempt_report(job, meta)
                self.assertEqual(spy.call_count, 3)
                self.assertEqual(rep1, rep2)

                # Append 2 new events: only the 2 new lines should be parsed.
                appended = b"".join(
                    [
                        _event_line(
                            {
                                "event": "error",
                                "stage": "mesh",
                                "component": "mesher",
                                "elapsed_s": 1.25,
                            }
                        ),
                        _event_line(
                            {
                                "event": "run.finish",
                                "stage": "flatten",
                                "level": "INFO",
                                "exit_code": 0,
                                "elapsed_s": 2.5,
                            }
                        ),
                    ]
                )
                with ev_log.open("ab") as fh:
                    fh.write(appended)

                rep3 = q1.attempt_report(job, meta)
                self.assertEqual(spy.call_count, 5)

            # Verify exact parity with a cold scan from byte 0.
            worker._ATTEMPT_REPORT_CACHE.clear()
            cold = q2.attempt_report(job, meta)
            self.assertEqual(rep3, cold)
            self.assertEqual(rep3["event_count"], 5)
            self.assertEqual(rep3["stages"], ["prepare", "field", "mesh", "flatten"])
            self.assertEqual(rep3["warnings"], ["field"])
            self.assertEqual(rep3["errors"], ["mesh"])
            self.assertEqual(rep3["elapsed_s"], 2.5)
            self.assertEqual(rep3["exit_code"], 0)

    def test_incremental_append_respects_warning_and_error_caps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, job, meta, ev_log, bin_sha = _make_queue_fixture(Path(td))
            q = worker.WorkerQueue(root, bin_sha)

            batch1 = b"".join(
                _event_line({"event": "warning", "stage": "field"}) for _ in range(30)
            ) + b"".join(
                _event_line({"event": "error", "stage": "mesh"}) for _ in range(25)
            )
            ev_log.write_bytes(batch1)
            q.attempt_report(job, meta)

            batch2 = b"".join(
                _event_line({"event": "warning", "stage": "flatten"}) for _ in range(30)
            ) + b"".join(
                _event_line({"event": "crash", "stage": "render"}) for _ in range(35)
            )
            with ev_log.open("ab") as fh:
                fh.write(batch2)

            inc = q.attempt_report(job, meta)
            worker._ATTEMPT_REPORT_CACHE.clear()
            cold = q.attempt_report(job, meta)

            self.assertEqual(inc, cold)
            self.assertEqual(len(inc["warnings"]), 50)
            self.assertEqual(len(inc["errors"]), 50)
            self.assertEqual(inc["counts_by_level"]["WARN"], 60)
            self.assertEqual(inc["counts_by_level"]["ERROR"], 60)

    def test_live_state_merged_on_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, job, meta, ev_log, bin_sha = _make_queue_fixture(Path(td))
            q = worker.WorkerQueue(root, bin_sha)

            ev_log.write_bytes(
                _event_line(
                    {
                        "event": "log",
                        "stage": "field",
                        "level": "INFO",
                        "elapsed_s": 1.0,
                    }
                )
            )

            running_rep = q.attempt_report(job, meta)
            self.assertEqual(running_rep["status"], "RUNNING")
            self.assertFalse(running_rep["terminal"])
            self.assertIsNone(running_rep["exit_code"])
            self.assertIsNone(running_rep["diagnostic"])

            # Transition attempt to AUDIT_FAILED without changing the event log.
            _write_terminal_result(root, job, meta, status="AUDIT_FAILED", exit_code=4)

            with mock.patch.object(
                worker, "_public_event", wraps=worker._public_event
            ) as spy:
                terminal_rep = q.attempt_report(job, meta)
                self.assertEqual(spy.call_count, 0)

            self.assertEqual(terminal_rep["status"], "AUDIT_FAILED")
            self.assertTrue(terminal_rep["terminal"])
            self.assertEqual(terminal_rep["exit_code"], 4)
            self.assertEqual(
                terminal_rep["diagnostic"],
                {
                    "category": "audit_failed",
                    "field": "solver",
                    "hint": "Check the global residual and convergence settings.",
                },
            )
            self.assertEqual(terminal_rep["event_count"], 1)

    def test_partial_trailing_line_resumes_and_fails_closed_on_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, job, meta, ev_log, bin_sha = _make_queue_fixture(Path(td))
            q = worker.WorkerQueue(root, bin_sha)

            line1 = _event_line({"event": "run.start", "stage": "prepare"})
            partial = b'{"event":"log","stage":"field"'
            ev_log.write_bytes(line1 + partial)

            # Non-terminal ignores incomplete trailing line.
            rep1 = q.attempt_report(job, meta)
            self.assertEqual(rep1["event_count"], 1)

            # Completing the trailing line parses only the newly completed line.
            with mock.patch.object(
                worker, "_public_event", wraps=worker._public_event
            ) as spy:
                with ev_log.open("ab") as fh:
                    fh.write(b',"level":"INFO"}\n')
                rep2 = q.attempt_report(job, meta)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(rep2["event_count"], 2)
                self.assertEqual(rep2["stages"], ["prepare", "field"])

            # Now append a new incomplete trailing line while RUNNING, then go terminal.
            with ev_log.open("ab") as fh:
                fh.write(b'{"event":"log"')
            rep3 = q.attempt_report(job, meta)
            self.assertEqual(rep3["event_count"], 2)

            _write_terminal_result(root, job, meta, status="SUCCEEDED", exit_code=0)
            with self.assertRaises(worker.QueueError):
                q.attempt_report(job, meta)

    def test_invalidation_on_replace_truncate_mtime_boundary_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, job, meta, ev_log, bin_sha = _make_queue_fixture(Path(td))
            q = worker.WorkerQueue(root, bin_sha)

            line_a = _event_line({"event": "warning", "stage": "prepare"})
            line_b = _event_line({"event": "error", "stage": "field"})
            ev_log.write_bytes(line_a + line_b)
            rep = q.attempt_report(job, meta)
            self.assertEqual(rep["event_count"], 2)

            # 1. Replace file atomically (new inode) with different content.
            tmp_file = ev_log.with_suffix(".tmp")
            tmp_file.write_bytes(_event_line({"event": "log", "stage": "mesh"}))
            tmp_file.replace(ev_log)
            rep_replaced = q.attempt_report(job, meta)
            self.assertEqual(rep_replaced["event_count"], 1)
            self.assertEqual(rep_replaced["stages"], ["mesh"])
            self.assertEqual(rep_replaced["warnings"], [])

            # 2. Overwrite in place with same size and bumped mtime_ns.
            same_size_payload = _event_line({"event": "log", "stage": "grid"})
            self.assertEqual(len(same_size_payload), ev_log.stat().st_size)
            old_mtime_ns = ev_log.stat().st_mtime_ns
            ev_log.write_bytes(same_size_payload)
            os.utime(ev_log, ns=(old_mtime_ns + 1_000_000, old_mtime_ns + 1_000_000))
            rep_same_size = q.attempt_report(job, meta)
            self.assertEqual(rep_same_size["event_count"], 1)
            self.assertEqual(rep_same_size["stages"], [])

            # 3. Overwrite in place with larger file where byte (offset - 1) != b"\n".
            prev_offset = ev_log.stat().st_size
            # Construct a single JSON line longer than prev_offset so byte prev_offset - 1 is not '\n'.
            long_msg = "x" * (prev_offset + 20)
            larger_payload = _event_line(
                {"event": "log", "stage": "flatten", "message": long_msg}
            )
            self.assertNotEqual(larger_payload[prev_offset - 1 : prev_offset], b"\n")
            ev_log.write_bytes(larger_payload)
            rep_boundary = q.attempt_report(job, meta)
            self.assertEqual(rep_boundary["event_count"], 1)
            self.assertEqual(rep_boundary["stages"], ["flatten"])

            # 4. Truncate below offset.
            ev_log.write_bytes(_event_line({"event": "warning", "stage": "audit"}))
            rep_trunc = q.attempt_report(job, meta)
            self.assertEqual(rep_trunc["event_count"], 1)
            self.assertEqual(rep_trunc["stages"], ["audit"])

            # 5. Append oversize line (>65536 bytes): must fail closed and not corrupt cache.
            with ev_log.open("ab") as fh:
                fh.write(b"a" * 65540 + b"\n")
            with self.assertRaises(worker.QueueError):
                q.attempt_report(job, meta)

            # 6. Delete log file -> returns empty report and invalidates cache.
            ev_log.unlink()
            rep_missing = q.attempt_report(job, meta)
            self.assertEqual(rep_missing["event_count"], 0)
            self.assertEqual(rep_missing["stages"], [])

    def test_returned_collections_are_isolated_from_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, job, meta, ev_log, bin_sha = _make_queue_fixture(Path(td))
            q = worker.WorkerQueue(root, bin_sha)
            ev_log.write_bytes(
                _event_line({"event": "warning", "stage": "field"})
                + _event_line({"event": "error", "stage": "mesh"})
            )

            rep1 = q.attempt_report(job, meta)
            rep1["stages"].append("mutated")
            rep1["warnings"].clear()
            rep1["errors"].clear()
            rep1["counts_by_level"]["INFO"] = 999

            rep2 = q.attempt_report(job, meta)
            self.assertEqual(rep2["stages"], ["field", "mesh"])
            self.assertEqual(rep2["warnings"], ["field"])
            self.assertEqual(rep2["errors"], ["mesh"])
            self.assertEqual(rep2["counts_by_level"]["INFO"], 0)

    def test_lru_cache_enforces_maxsize_and_eviction_order(self) -> None:
        cache = worker._AttemptReportCache(maxsize=2)
        make_entry = lambda idx: worker._AttemptReportEntry(
            st_dev=1,
            st_ino=idx,
            st_size=10,
            st_mtime_ns=100,
            offset=10,
            event_count=idx,
            stages=(),
            counts_by_level=dict.fromkeys(worker.LOG_LEVELS, 0),
            warnings=(),
            errors=(),
            elapsed_s=None,
            exit_code=None,
        )
        p1, p2, p3 = Path("/tmp/a"), Path("/tmp/b"), Path("/tmp/c")
        cache.put(p1, make_entry(1))
        cache.put(p2, make_entry(2))
        # Touch p1 so p2 becomes least-recently-used.
        mock_st = mock.Mock(st_dev=1, st_ino=1, st_size=10, st_mtime_ns=100)
        self.assertIsNotNone(cache.get_fresh(p1, mock_st))

        cache.put(p3, make_entry(3))
        self.assertIsNotNone(cache.get(p1))
        self.assertIsNone(cache.get(p2))
        self.assertIsNotNone(cache.get(p3))

    def test_concurrent_polling_during_appends(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, job, meta, ev_log, bin_sha = _make_queue_fixture(Path(td))
            ev_log.write_bytes(_event_line({"event": "run.start", "stage": "prepare"}))

            errors: list[BaseException] = []
            stop = threading.Event()

            def writer() -> None:
                try:
                    for i in range(100):
                        with ev_log.open("ab") as fh:
                            fh.write(
                                _event_line(
                                    {
                                        "event": "heartbeat",
                                        "stage": "field",
                                        "elapsed_s": float(i),
                                    }
                                )
                            )
                except OSError as exc:
                    errors.append(exc)
                finally:
                    stop.set()

            def reader() -> None:
                try:
                    q = worker.WorkerQueue(root, bin_sha)
                    prev_count = 0
                    while not stop.is_set():
                        rep = q.attempt_report(job, meta)
                        self.assertGreaterEqual(rep["event_count"], prev_count)
                        prev_count = rep["event_count"]
                    final_rep = q.attempt_report(job, meta)
                    self.assertEqual(final_rep["event_count"], 101)
                except (
                    AssertionError,
                    OSError,
                    worker.QueueError,
                    RuntimeError,
                ) as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer)] + [
                threading.Thread(target=reader) for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
