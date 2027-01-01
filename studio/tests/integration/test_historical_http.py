"""Archived runs remain readable with either set of Studio routes."""

import time

import jwt
import pytest
from sqlalchemy import select
from studio_api.db import session_scope
from studio_api.models import Attempt, Event, Experiment, ExperimentTrial, ImportJob, Run
from studio_api.services.paths import run_output_path
from studio_api.services.runs import RUNTIME_LOGS, run_log_paths
from studio_api.settings import settings
from test_oidc_mcp import oidc as oidc


@pytest.fixture
def archived(project_id):
    with session_scope() as session:
        run = Run(project_id=project_id, name="history", operation_id="test", workspace_rel="test", created_by="dev")
        run.state = "COMPLETED"
        session.add(run)
        session.flush()
        session.add(Attempt(run_id=run.id, attempt_no=1, state="COMPLETED"))
        return run.id


def test_six_log_streams_resume_only_within_attempt(client, headers, project_id, archived):
    url = f"/v1/projects/{project_id}/runs/{archived}/logs"
    with session_scope() as session:
        paths = run_log_paths(session.get(Run, archived))
    paths.update({key: run_output_path(archived) / name for key, name in RUNTIME_LOGS.items()})
    expected = {}
    for index, (name, path) in enumerate(paths.items()):
        path.parent.mkdir(parents=True, exist_ok=True)
        expected[name] = "Aña" + "x" * index + "界🌍"
        path.write_text(expected[name])
    for stride in range(1, 5):
        query = {"stream": "both", "limit": stride * 6}
        text = dict.fromkeys(paths, "")
        for _ in range(16):
            page = client.get(url, headers=headers, params=query).json()
            for name, part in page["streams"].items():
                text[name] += part["data"]
            query["cursor"] = page["next_cursor"]
            if all(part["next_offset"] == part["size"] for part in page["streams"].values()):
                break
        assert text == expected
        assert client.get(url, headers=headers, params={"tail": True, "limit": stride}).json()["data"] == "🌍"
    with session_scope() as session:
        session.add(Attempt(run_id=archived, attempt_no=2))
    for cursor in (query["cursor"], "0,0,0,0,0,0", "invalid"):
        response = client.get(url, headers=headers, params={"stream": "both", "cursor": cursor})
        assert response.status_code == 422 and response.json()["error"]["code"] == "INVALID_CURSOR"


def test_grouped_log_progress_counts_every_stream(client, headers, project_id, archived):
    url = f"/v1/projects/{project_id}/runs/{archived}/logs"
    with session_scope() as session:
        paths = run_log_paths(session.get(Run, archived))
    paths["stdout"].write_text("🌍")
    paths["stderr"].write_text("abcd")
    query = {"stream": "both", "limit": 6}
    consumed = 0
    for index, letter in enumerate("abcd"):
        page = client.get(url, headers=headers, params=query).json()
        assert page["streams"]["stdout"]["data"] == ("" if index else "🌍")
        assert page["streams"]["stderr"]["data"] == letter
        assert page["offset"] == consumed
        assert (page["next_offset"], page["size"]) == (5 + index, 8)
        consumed = page["next_offset"]
        query["cursor"] = page["next_cursor"]


def test_grouped_history_keeps_diagnostics_out_of_log_bytes(client, headers, project_id, archived):
    url = f"/v1/projects/{project_id}/runs/{archived}/logs"
    with session_scope() as session:
        attempt = session.scalars(select(Attempt).filter_by(run_id=archived)).one()
        attempt_id = attempt.id
        path = run_log_paths(session.get(Run, archived))["stdout"].parent / "first" / "stdout.log"
        path.parent.mkdir()
        path.write_text("ab")
        attempt.log_stdout = str(path)
        session.add(Attempt(run_id=archived, attempt_no=2))
    query = {"stream": "both", "limit": 6, "attempt_id": attempt_id}
    for letter in "ab":
        page = client.get(url, headers=headers, params=query).json()
        assert page["data"] == f"--- stdout ---\n{letter}"
        for name in ("stderr", *RUNTIME_LOGS):
            part = page["streams"][name]
            assert part["data"] == "" and "cannot be isolated" in part["diagnostic"]
            assert part["next_offset"] == part["size"] == 0
        query["cursor"] = page["next_cursor"]
    single = client.get(url, headers=headers, params={"stream": "stderr", "attempt_id": attempt_id}).json()
    assert single["data"] == page["streams"]["stderr"]["diagnostic"]


def test_log_writer_flushes_inside_scalar(client, headers, project_id, archived):
    with session_scope() as session:
        run = session.get(Run, archived)
        run.state = "RUNNING"
        path = run_log_paths(run)["stdout"]
    url = f"/v1/projects/{project_id}/runs/{archived}/logs"
    path.write_bytes(b"A\xc3")
    page = client.get(url, headers=headers).json()
    assert page["data"] == "A" and page["next_offset"] == 1
    with path.open("ab") as stream:
        stream.write(b"\xb1a")
    assert client.get(url, headers=headers, params={"offset": page["next_offset"]}).json()["data"] == "ña"


def test_sse_reconnect_drains_pages_before_terminal(client, headers, project_id, archived):
    with session_scope() as session:
        session.add_all(Event(project_id=project_id, run_id=archived, type=f"step-{i}") for i in range(1, 4))
    url = f"/v1/projects/{project_id}/runs/{archived}/events"
    first = client.get(url, headers=headers, params={"limit": 1}).json()["events"][0]
    for limit in range(1, 5):
        for resume in (False, True):
            request_headers = {**headers, "Accept": "text/event-stream"}
            if resume:
                request_headers["Last-Event-ID"] = str(first["id"])
            data = client.get(url, headers=request_headers, params={"limit": limit}).text
            events = [line[7:] for line in data.splitlines() if line.startswith("event: ")]
            assert events == ["step-1", "step-2", "step-3", "terminal"][int(resume) :]


def test_filtered_history_counts_and_stable_pages(client, headers, project_id):
    base = f"/v1/projects/{project_id}"
    with session_scope() as session:
        experiment = Experiment(project_id=project_id, name="trial", created_by="dev")
        session.add(experiment)
        session.flush()
        eid = experiment.id
        for index in range(3):
            run = Run(
                project_id=project_id, name=f"run-{index}", operation_id="test", workspace_rel="x", created_by="dev"
            )
            session.add(run)
            session.flush()
            if index != 1:
                session.add(ExperimentTrial(experiment_id=eid, index=index, run_id=run.id))
            session.add(
                ImportJob(
                    project_id=project_id,
                    source_kind="register",
                    source_path="x",
                    state="FAILED" if index == 1 else "QUEUED",
                    request={"name": run.name},
                    created_by="dev",
                )
            )
    for key, filters in (("runs", {"experiment_id": eid, "q": "RUN-"}), ("imports", {"state": "QUEUED"})):
        url = f"{base}/{key}"
        first = client.get(url, headers=headers, params={**filters, "limit": 1}).json()
        assert first["next_cursor"]
        second = client.get(url, headers=headers, params={**filters, "cursor": first["next_cursor"]}).json()
        assert first["total"] == second["total"] == 2 and second["next_cursor"] is None
        assert [row["name"] for row in first[key] + second[key]] == ["run-2", "run-0"]
    assert client.get(base + "/runs", headers=headers, params={"experiment_id": "absent"}).json()["total"] == 0


def test_archived_actions_follow_installed_routes(client, headers, project_id, archived):
    base = f"/v1/projects/{project_id}"
    url = f"{base}/runs/{archived}"
    expected = [] if settings().native_only else ["clone"]
    assert client.get(base + "/runs", headers=headers).json()["runs"][0]["allowed_actions"] == expected
    for suffix in ("", "/state"):
        assert client.get(url + suffix, headers=headers).json()["allowed_actions"] == expected
    request = {"action": "clone", "expected_revision": 1}
    viewer = {"X-Studio-User": "observer"}
    member = client.post(base + "/memberships", headers=headers, json={"subject": "observer", "role": "viewer"})
    assert member.status_code == 201
    assert client.get(url, headers=viewer).json()["allowed_actions"] == []
    denied = client.post(url + "/actions", headers=viewer, json=request)
    assert denied.status_code == (405 if settings().native_only else 403)
    first = client.post(url + "/actions", headers=headers, json=request)
    if settings().native_only:
        assert first.status_code == 405
        assert client.get(url + "/actions", headers=headers).json()["actions"] == []
    else:
        assert first.status_code == 202
        second = client.post(url + "/actions", headers=headers, json=request).json()
        assert second["id"] == first.json()["id"] and second["replayed"] is True


def test_native_history_omits_stage_and_resume_controls(client, headers, project_id, archived, monkeypatch):
    with session_scope() as session:
        session.get(Run, archived).operation_id = "wf.run"
    monkeypatch.setattr(settings(), "native_only", True)
    run = client.get(f"/v1/projects/{project_id}/runs/{archived}", headers=headers).json()
    assert run["allowed_actions"] == run["stage_operations"] == []
    assert run["stage_parameters"] == run["resume_parameters"] == {}


def test_native_write_receives_optional_header_as_absent(client, project_id, monkeypatch):
    from studio_api.routers import engine
    from test_mcp import call

    received = []

    def capture(payload, context, session, idempotency_key):
        received.append((context.project.id, idempotency_key))
        return {"accepted": True}

    monkeypatch.setattr(engine, "start", capture)
    for key in (None, None, "explicit"):
        arguments = {
            "path": {"project_id": project_id},
            "headers": {"Idempotency-Key": key},
            "body": {"recipe": {}, "inputs": {}},
        }
        result = call(client, "start_engine_run", arguments)
        assert result["structuredContent"]["status"] == 202, result
    assert received == [(project_id, None), (project_id, None), (project_id, "explicit")]


def test_oidc_membership_limits_global_admin_writes(oidc):
    client, issuer, key, _, release = oidc
    release.set()
    now = int(time.time())

    def identity(subject, groups):
        claims = {"iss": issuer, "sub": subject, "aud": "studio", "iat": now, "exp": now + 120, "groups": groups}
        return {"Authorization": "Bearer " + jwt.encode(claims, key, algorithm="ES256", headers={"kid": "current"})}

    owner = identity("owner", [])
    admin = identity("other", ["studio-admin"])
    for role in ("viewer", "operator", "admin"):
        project = client.post("/v1/projects", headers=owner, json={"name": role, "slug": role}).json()
        url = f"/v1/projects/{project['id']}"
        if role != "admin":
            added = client.post(url + "/memberships", headers=owner, json={"subject": "other", "role": role})
            assert added.status_code == 201
        listed = client.get("/v1/projects", headers=admin).json()["projects"]
        assert next(item["role"] for item in listed if item["id"] == project["id"]) == role
        assert client.get(url, headers=admin).json()["role"] == role
        reserve = client.post(url + "/storage/reservations", headers=admin, json={"bytes": 1})
        assert reserve.status_code == (403 if role == "viewer" else 201)
        write = client.post(url + "/memberships", headers=admin, json={"subject": "guest"})
        assert write.status_code == (201 if role == "admin" else 403)
        assert client.get(url, headers=identity("other", [])).status_code == (403 if role == "admin" else 200)
