import json
from pathlib import Path

import pytest
from test_field_monitoring import finished_field
from test_run_lifecycle import claim


def continuation_run(client, headers, project_id, worker, monkeypatch):
    from studio_api.db import SessionLocal
    from studio_api.models import Run
    from studio_api.services import capabilities, field_continue

    run, _, root = finished_field(client, headers, project_id, worker)
    saved = json.loads((root / "RUN.json").read_text())
    saved["config"].update(device="cuda", output=str(root))
    (root / "RUN.json").write_text(json.dumps(saved))
    with SessionLocal() as session:
        r = session.get(Run, run["id"])
        r.operation_id = "wf.run"
        r.frozen_request = {
            **r.frozen_request,
            "until": "field",
            "bounded_preparation": True,
            "device": "cuda",
            "bounded_gib": 1 / 64,
            "cache_gib": 0,
            "reserve_gib": 0,
        }
        session.commit()
    monkeypatch.setattr(capabilities, "_torch_state", lambda value=None: ("test", True, False))
    monkeypatch.setenv("WINDING_FIELD_CLI_PYTHON", str(Path(".venv/bin/python").absolute()))
    monkeypatch.setattr(field_continue, "probe", lambda *args: dict(budget=4))
    return run, root


def test_explicit_sweeps_are_absolute_idempotent_and_same_output(client, headers, project_id, worker, monkeypatch):
    run, root = continuation_run(client, headers, project_id, worker, monkeypatch)
    url = f"/v1/projects/{project_id}/runs/{run['id']}"
    current = client.get(url, headers=headers).json()
    body = dict(action="resume", expected_revision=current["revision"], payload={"additional_field_sweeps": 4})
    response = client.post(url + "/actions", headers=headers, json=body)
    assert response.status_code == 202, response.text
    again = client.post(url + "/actions", headers=headers, json=body)
    assert again.status_code in (200, 202)
    assignment = claim(client, worker)
    assert assignment is not None
    assert assignment["output_path"] == str(root)
    argv = assignment["argv"]
    assert argv[argv.index("--field-sweeps") + 1] == "8"
    assert argv[1:4] == ["-m", "winding_field", "resume"]
    assert assignment["env"].get("CUDA_VISIBLE_DEVICES") == current["latest_attempt"]["compiled"]["env"].get(
        "CUDA_VISIBLE_DEVICES"
    )
    assert json.loads((root / "field/CHECKPOINT.json").read_text())["identity"]["sweeps"] == 4


def test_dispatch_rejects_changed_checkpoint(client, headers, project_id, worker, monkeypatch):
    run, root = continuation_run(client, headers, project_id, worker, monkeypatch)
    url = f"/v1/projects/{project_id}/runs/{run['id']}"
    current = client.get(url, headers=headers).json()
    response = client.post(
        url + "/actions",
        headers=headers,
        json=dict(action="resume", expected_revision=current["revision"], payload={"additional_field_sweeps": 4}),
    )
    assert response.status_code == 202, response.text
    path = root / "field/CHECKPOINT.json"
    path.write_text(path.read_text() + " ")
    assert claim(client, worker) is None
    assert client.get(url, headers=headers).json()["state"] == "BLOCKED"


@pytest.mark.parametrize("additional", [True, 0, -1, 1.5, "4", 2**20])
def test_invalid_additional_sweeps_never_queues(client, headers, project_id, worker, monkeypatch, additional):
    run, _ = continuation_run(client, headers, project_id, worker, monkeypatch)
    url = f"/v1/projects/{project_id}/runs/{run['id']}"
    current = client.get(url, headers=headers).json()
    response = client.post(
        url + "/actions",
        headers=headers,
        json=dict(
            action="resume", expected_revision=current["revision"], payload={"additional_field_sweeps": additional}
        ),
    )
    assert response.status_code == 422, response.text
    assert client.get(url, headers=headers).json()["state"] == "PAUSED"


@pytest.mark.parametrize("bad", ["published", "unsupported", "storage", "revision", "active"])
def test_continuation_guards_remain_in_force(client, headers, project_id, worker, monkeypatch, bad):
    from studio_api.db import SessionLocal
    from studio_api.models import Run
    from studio_api.services import field_continue

    run, root = continuation_run(client, headers, project_id, worker, monkeypatch)
    url = f"/v1/projects/{project_id}/runs/{run['id']}"
    current = client.get(url, headers=headers).json()
    if bad == "published":
        (root / "FIELD.json").write_text("{}")
    elif bad == "unsupported":

        def unavailable(*args):
            raise ValueError("Unsupported scientific runtime")

        monkeypatch.setattr(field_continue, "probe", unavailable)
    elif bad in ("storage", "active"):
        with SessionLocal() as session:
            r = session.get(Run, run["id"])
            if bad == "storage":
                r.frozen_request = {**r.frozen_request, "bounded_gib": 1e9}
            else:
                r.state = "RUNNING"
            session.commit()
    response = client.post(
        url + "/actions",
        headers=headers,
        json=dict(
            action="resume",
            expected_revision=current["revision"] - (1 if bad == "revision" else 0),
            payload={"additional_field_sweeps": 4},
        ),
    )
    assert response.status_code == 409, response.text


def test_probe_timeout_blocks_only_its_run_not_the_queue(client, headers, project_id, worker, monkeypatch):
    from studio_api.errors import ApiError
    from studio_api.services import field_continue
    from test_run_lifecycle import make_run

    run, _ = continuation_run(client, headers, project_id, worker, monkeypatch)
    url = f"/v1/projects/{project_id}/runs/{run['id']}"
    current = client.get(url, headers=headers).json()
    response = client.post(
        url + "/actions",
        headers=headers,
        json=dict(action="resume", expected_revision=current["revision"], payload={"additional_field_sweeps": 4}),
    )
    assert response.status_code == 202, response.text
    next_run, _ = make_run(client, headers, project_id, name="unrelated")

    def timeout(*args):
        # A probe that outlives the science-service read timeout surfaces as an unavailable service.
        raise ApiError(
            503, "SCIENCE_SERVICE_UNAVAILABLE", "The science service (CLI image) is unreachable: ReadTimeout"
        )

    monkeypatch.setattr(field_continue, "probe", timeout)
    assert claim(client, worker) is None
    assert client.get(url, headers=headers).json()["state"] == "BLOCKED"
    assert claim(client, worker)["run_id"] == next_run["id"]
