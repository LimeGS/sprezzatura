"""Fail closed on mixed CLI wheel, job image and parser identities."""

from __future__ import annotations

import json
import subprocess

import pytest
from studio_api.services import capabilities, plans
from studio_contracts import candidate, freeze, snapshot
from studio_worker import launcher


def test_reject_unversioned_images(tmp_path):
    for image in ("cli:latest", "cli", "cli:2.0.3", "--help"):
        with pytest.raises(ValueError, match="WINDING_FIELD_CLI_IMAGE"):
            candidate.capture_image(image, tmp_path)


def test_historical_capture_and_wrong_variant_rejected():
    saved = json.loads((snapshot.contract_path()).read_bytes())
    science = {"variant": "cpu", "cli": {"version": saved["capture"]["cli_module_version"]}}
    with pytest.raises(ValueError, match="CUDA"):
        candidate.build_snapshot(saved["capture"], science, "cli", "image-id")
    science["variant"] = "cuda"
    with pytest.raises(ValueError, match="missing"):
        candidate.build_snapshot(saved["capture"], science, "cli", "image-id")


def test_corrupt_contract_and_mismatched_lock(tmp_path):
    source = json.loads(snapshot.contract_path().read_bytes())
    path = tmp_path / "cli-contract.snapshot.json"
    source["operations"][0]["classification"] = "unexpected"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="digest"):
        snapshot._Contract(path)
    source["contract_digest"] = freeze.contract_digest(
        freeze.normalized_contract(source["operations"], source["capture"])
    )
    source["runtime_identity"] = {"image": "stale"}
    path.write_text(json.dumps(source))
    (tmp_path / "runtime.lock.json").write_text("{}")
    with pytest.raises(ValueError, match="lock"):
        snapshot._Contract(path)


def test_science_identity_mismatch_blocks_plans(monkeypatch):
    identity = {"image": "cli", "contract_digest": "current"}
    monkeypatch.setattr(plans, "get_adapter_identity", lambda: identity)
    monkeypatch.setattr(
        capabilities,
        "runtime",
        lambda: {"image": "cli", "runtime_identity": {"image": "cli", "contract_digest": "old"}},
    )
    assert capabilities.science_identity_issue().code == "SCIENCE_RUNTIME_MISMATCH"
    monkeypatch.setattr(capabilities, "runtime", lambda: {"image": "cli", "runtime_identity": identity})
    assert capabilities.science_identity_issue() is None


def test_worker_pins_validated_job_to_local_id(tmp_path, monkeypatch):
    image_id = "sha256:" + "9" * 64
    env = {"STUDIO_WORKER_CONTAINER_IMAGE": "cli:build", "STUDIO_EXPECTED_CLI_ID": image_id}

    def inspect(*args):
        assert args == ("image", "inspect", "--format", "{{.Id}}", "cli:build")
        return subprocess.CompletedProcess(args, 0, stdout=image_id + "\n")

    monkeypatch.setattr(launcher, "_docker", inspect)
    cmd = launcher.containerize(["winding-field", "demo"], env, tmp_path)
    assert cmd[-2:] == [image_id, "demo"]
    with pytest.raises(launcher.RuntimeImageRequired, match="differs"):
        launcher.containerize(
            ["winding-field", "demo"], {**env, "STUDIO_EXPECTED_CLI_ID": "sha256:" + "0" * 64}, tmp_path
        )


def test_old_plan_rejected_before_launch(client, project_id, headers, monkeypatch):
    body = {"recipe_id": "ct.demo.classical", "parameters": {}, "input_revisions": {}}
    response = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body)
    assert response.status_code == 201
    monkeypatch.setattr(snapshot, "contract_version", lambda: "different")
    response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={**body, "name": "Old plan", "plan_id": response.json()["id"]},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "PLAN_CONTRACT_CHANGED"


def test_candidate_sources_must_match_recorded_revision(tmp_path, monkeypatch):
    (tmp_path / "packages.json").write_text(json.dumps({"cli": {"source_tree": "expected"}}))
    revision = "a" * 40
    science = {"variant": "cuda", "revision": revision, "cli": {"source_tree": "expected"}}

    def git_output(argv, **kwargs):
        if argv[1] == "status":
            return b""
        assert argv[:2] == ["git", "rev-parse"]
        return {"HEAD:components/cli": "expected", f"{revision}:components/cli": "different"}[argv[2]]

    monkeypatch.setattr(subprocess, "check_output", git_output)
    with pytest.raises(ValueError, match="cli source tree mismatch"):
        candidate.check_inputs(science, tmp_path, tmp_path)
