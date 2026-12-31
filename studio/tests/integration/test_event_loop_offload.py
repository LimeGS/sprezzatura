"""Regression tests verifying SSE polls, DB commits/rollbacks, and JSON decode run off the event loop."""

from __future__ import annotations

import asyncio
import json
import threading
import time

from sqlalchemy.orm import Session
from studio_api import db
from studio_api import main as api_main
from studio_api.db import SessionLocal
from studio_api.models import Event, Membership, Run
from studio_api.services import runs as runs_service


async def _asgi_request(
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes = b"",
    *,
    stop_after_chunks: int | None = None,
) -> tuple[int, dict[str, str], list[bytes]]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent_body = False
    disconnect = asyncio.Event()
    status_code = 0
    response_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            response_headers.update({k.decode().lower(): v.decode() for k, v in message.get("headers", [])})
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
                if stop_after_chunks is not None and len(chunks) >= stop_after_chunks:
                    disconnect.set()

    await api_main.app(scope, receive, send)
    return status_code, response_headers, chunks


def _create_run(project_id: str, *, state: str = "RUNNING", event_count: int = 1) -> tuple[str, list[int]]:
    with SessionLocal() as session:
        run = Run(
            project_id=project_id,
            name=f"offload-run-{time.time_ns()}",
            operation_id="wf.prepared_mesh",
            workspace_rel=f"workspaces/offload-{time.time_ns()}",
            state=state,
            revision=1,
            created_by="dev",
        )
        session.add(run)
        session.flush()
        event_ids: list[int] = []
        for idx in range(event_count):
            ev = Event(project_id=project_id, run_id=run.id, type="run.progress", payload={"step": idx + 1})
            session.add(ev)
            session.flush()
            event_ids.append(ev.id)
        session.commit()
        return run.id, event_ids


def test_sse_poll_runs_off_event_loop(client, headers, project_id, monkeypatch):
    run_id, event_ids = _create_run(project_id, state="COMPLETED", event_count=1)
    orig_list_events = runs_service.list_events

    async def scenario():
        loop_thread = threading.get_ident()
        poll_threads: list[int] = []
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def blocking_list_events(session, rid, after_id=0, limit=200):
            poll_threads.append(threading.get_ident())
            loop.call_soon_threadsafe(entered.set)
            time.sleep(0.25)
            return orig_list_events(session, rid, after_id, limit)

        monkeypatch.setattr(runs_service, "list_events", blocking_list_events)

        async def concurrent_probe() -> float:
            await entered.wait()
            t0 = time.perf_counter()
            await asyncio.sleep(0.01)
            return time.perf_counter() - t0

        sse_task = asyncio.create_task(
            _asgi_request(
                "GET",
                f"/v1/projects/{project_id}/runs/{run_id}/events",
                {**headers, "Accept": "text/event-stream"},
            )
        )
        probe_elapsed = await concurrent_probe()
        status, resp_headers, chunks = await sse_task
        body = b"".join(chunks).decode()

        assert status == 200
        assert resp_headers["content-type"].startswith("text/event-stream")
        assert poll_threads and all(tid != loop_thread for tid in poll_threads)
        assert probe_elapsed < 0.1, f"event loop stalled for {probe_elapsed:.3f}s during SSE poll"
        assert "retry: 2000\n\n" in body
        assert f"id: {event_ids[0]}\nevent: run.progress\n" in body
        assert "event: terminal\n" in body

    asyncio.run(scenario())


def test_middleware_commit_and_rollback_run_off_event_loop(client, headers, project_id, monkeypatch):
    orig_commit = Session.commit
    orig_rollback = Session.rollback

    async def scenario():
        loop_thread = threading.get_ident()
        loop = asyncio.get_running_loop()

        # 1. Blocking commit during a 201 create request.
        commit_threads: list[int] = []
        commit_entered = asyncio.Event()

        def blocking_commit(self):
            commit_threads.append(threading.get_ident())
            loop.call_soon_threadsafe(commit_entered.set)
            time.sleep(0.25)
            return orig_commit(self)

        monkeypatch.setattr(Session, "commit", blocking_commit)

        async def probe_when(flag: asyncio.Event) -> float:
            await flag.wait()
            t0 = time.perf_counter()
            await asyncio.sleep(0.01)
            return time.perf_counter() - t0

        payload = json.dumps({"subject": "offload-user", "role": "viewer"}).encode()
        req_task = asyncio.create_task(
            _asgi_request(
                "POST",
                f"/v1/projects/{project_id}/memberships",
                {**headers, "Content-Type": "application/json"},
                payload,
            )
        )
        commit_probe = await probe_when(commit_entered)
        status, resp_headers, chunks = await req_task

        assert status == 201, b"".join(chunks).decode()
        assert commit_threads and all(tid != loop_thread for tid in commit_threads)
        assert commit_probe < 0.1, f"event loop stalled for {commit_probe:.3f}s during session.commit"
        assert resp_headers["x-content-type-options"] == "nosniff"
        assert resp_headers["referrer-policy"] == "no-referrer"
        assert resp_headers["x-correlation-id"]

        # Verify commit-before-response ordering: a fresh session immediately sees the row.
        monkeypatch.setattr(Session, "commit", orig_commit)
        member_id = json.loads(b"".join(chunks))["id"]
        with SessionLocal() as verify_session:
            row = verify_session.get(Membership, member_id)
            assert row is not None and row.subject == "offload-user"

        # 2. Blocking rollback during a 404 request.
        rollback_threads: list[int] = []
        rollback_entered = asyncio.Event()

        def blocking_rollback(self):
            rollback_threads.append(threading.get_ident())
            loop.call_soon_threadsafe(rollback_entered.set)
            time.sleep(0.25)
            return orig_rollback(self)

        monkeypatch.setattr(Session, "rollback", blocking_rollback)

        err_task = asyncio.create_task(
            _asgi_request(
                "GET",
                f"/v1/projects/{project_id}/runs/missing",
                headers,
            )
        )
        rollback_probe = await probe_when(rollback_entered)
        err_status, _, _ = await err_task

        assert err_status == 404
        assert rollback_threads and all(tid != loop_thread for tid in rollback_threads)
        assert rollback_probe < 0.1, f"event loop stalled for {rollback_probe:.3f}s during session.rollback"

    asyncio.run(scenario())


def test_middleware_decode_json_runs_off_event_loop(client, headers, project_id, monkeypatch):
    orig_decode = api_main.decode_json

    async def scenario():
        loop_thread = threading.get_ident()
        loop = asyncio.get_running_loop()
        decode_threads: list[int] = []
        entered = asyncio.Event()

        def blocking_decode(raw: bytes):
            decode_threads.append(threading.get_ident())
            loop.call_soon_threadsafe(entered.set)
            time.sleep(0.25)
            return orig_decode(raw)

        monkeypatch.setattr(api_main, "decode_json", blocking_decode)

        async def concurrent_probe() -> float:
            await entered.wait()
            t0 = time.perf_counter()
            await asyncio.sleep(0.01)
            return time.perf_counter() - t0

        payload = json.dumps({"subject": "json-offload-user", "role": "viewer"}).encode()
        req_task = asyncio.create_task(
            _asgi_request(
                "POST",
                f"/v1/projects/{project_id}/memberships",
                {**headers, "Content-Type": "application/json"},
                payload,
            )
        )
        probe_elapsed = await concurrent_probe()
        status, _, _ = await req_task

        assert status == 201
        assert decode_threads and all(tid != loop_thread for tid in decode_threads)
        assert probe_elapsed < 0.1, f"event loop stalled for {probe_elapsed:.3f}s during decode_json"

        # Invalid JSON still returns 422 with X-Correlation-ID.
        monkeypatch.setattr(api_main, "decode_json", orig_decode)
        bad_status, bad_headers, _ = await _asgi_request(
            "POST",
            f"/v1/projects/{project_id}/memberships",
            {**headers, "Content-Type": "application/json", "X-Correlation-ID": "corr-bad-json"},
            b"{not-valid-json",
        )
        assert bad_status == 422
        assert bad_headers["x-correlation-id"] == "corr-bad-json"

    asyncio.run(scenario())


def test_sse_disconnect_keepalive_and_last_event_id_without_leaks(client, headers, project_id):
    run_id, event_ids = _create_run(project_id, state="RUNNING", event_count=2)

    async def scenario():
        # Resume from first event: only second event should be delivered, then keepalive on next poll,
        # then disconnect cleanly.
        status, _, chunks = await _asgi_request(
            "GET",
            f"/v1/projects/{project_id}/runs/{run_id}/events",
            {**headers, "Accept": "text/event-stream", "Last-Event-ID": str(event_ids[0])},
            stop_after_chunks=3,  # retry + event 2 + keepalive
        )
        body = b"".join(chunks).decode()
        assert status == 200
        assert "retry: 2000\n\n" in body
        assert f"id: {event_ids[0]}\n" not in body
        assert f"id: {event_ids[1]}\n" in body
        assert ": keepalive\n\n" in body

    asyncio.run(scenario())
    # No SQLAlchemy connections remain checked out after SSE client disconnect.
    assert db.engine().pool.checkedout() == 0
