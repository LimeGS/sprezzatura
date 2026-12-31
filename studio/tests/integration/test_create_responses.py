"""Create endpoints answer with the new row's id, never a 500 from an unflushed insert.

Found by the MCP smoke test on a Linux test host (2026-12-01): these handlers audited or returned a row
before the database assigned its id/created_at, so membership, reservation, pin, runtime,
model-tool, evaluation and restore creation all failed with INTERNAL_ERROR.
"""

import hashlib


def test_membership_lifecycle(client, headers, project_id):
    url = f"/v1/projects/{project_id}/memberships"
    created = client.post(url, headers=headers, json={"subject": "someone", "role": "viewer"})
    assert created.status_code == 201, created.text
    member = created.json()
    assert member["id"] and member["role"] == "viewer"
    updated = client.patch(f"{url}/{member['id']}", headers=headers, json={"role": "operator"})
    assert updated.status_code == 200, updated.text
    assert client.delete(f"{url}/{member['id']}", headers=headers).status_code in (200, 204)


def test_reservation_and_pin_return_ids(client, headers, project_id):
    from test_mesh_extraction import asset

    source, _ = asset(project_id)
    base = f"/v1/projects/{project_id}/storage"
    reservation = client.post(f"{base}/reservations", headers=headers, json={"bytes": 1024, "ttl_seconds": 60})
    assert reservation.status_code == 201, reservation.text
    assert reservation.json()["id"]
    assert client.delete(f"{base}/reservations/{reservation.json()['id']}", headers=headers).status_code in (200, 204)
    pin = client.post(f"{base}/pins", headers=headers, json={"revision_id": source.removeprefix("asset:")})
    assert pin.status_code == 201, pin.text
    assert pin.json()["id"] and pin.json()["created_at"]
    assert client.delete(f"{base}/pins/{pin.json()['id']}", headers=headers).status_code in (200, 204)


def test_admin_registries_return_ids(client, headers):
    runtime = client.post("/v1/admin/runtimes", headers=headers, json={"name": "test cpu", "kind": "cpu"})
    assert runtime.status_code == 201, runtime.text
    assert runtime.json()["id"]
    assert runtime.json()["status"] == "UNQUALIFIED"
    for kind, cuda in (("cpu", True), ("cuda", False)):
        denied = client.post("/v1/admin/runtimes", headers=headers, json={"name": kind, "kind": kind, "cuda": cuda})
        assert denied.status_code == 422
    gpu = client.post("/v1/admin/runtimes", headers=headers, json={"name": "test cuda", "kind": "cuda"})
    assert gpu.status_code == 201 and gpu.json()["cuda"] and gpu.json()["status"] == "UNQUALIFIED"
    tool = client.post(
        "/v1/admin/model-tools", headers=headers, json={"name": "test tool", "kind": "tool", "version": "1"}
    )
    assert tool.status_code == 201, tool.text
    assert tool.json()["id"]


def test_evaluation_returns_id(client, headers, project_id):
    url = f"/v1/projects/{project_id}/experiments"
    experiment = client.post(
        url,
        headers=headers,
        json={"name": "Sweep", "recipe_id": "prepared.field.mesh", "sweep": {"levels": [[1.5], [2.5]]}},
    )
    assert experiment.status_code == 201, experiment.text
    detail = client.get(f"{url}/{experiment.json()['id']}", headers=headers).json()
    trial = detail["trials"][0]["id"]
    evaluation = client.post(
        f"{url}/{experiment.json()['id']}/trials/{trial}/evaluations",
        headers=headers,
        json={"method": "manual", "result": {"score": 1}},
    )
    assert evaluation.status_code == 201, evaluation.text
    assert evaluation.json()["id"] and evaluation.json()["created_at"]


def test_storage_boundaries(client, headers, project_id):
    base = f"/v1/projects/{project_id}/storage"
    for delta in (-1, 0, 1):
        amount = (64 << 40) + delta
        response = client.post(base + "/reservations", headers=headers, json={"bytes": amount})
        assert response.status_code == (422 if delta > 0 else 201)
    for action, body in (("preview", {"dry_run": False}), ("apply", {}), ("apply", {"dry_run": 0})):
        assert client.post(f"{base}/retention/{action}", headers=headers, json=body).status_code == 422


def test_archive_and_restore_return_ids(client, headers, project_id):
    from studio_api.services.paths import published_root

    path = published_root(project_id) / "test-archive.tar"
    path.write_bytes(b"not really a tar, only registered")
    archive = client.post(
        f"/v1/projects/{project_id}/archives",
        headers=headers,
        json={"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    assert archive.status_code == 201, archive.text
    restore = client.post(
        f"/v1/projects/{project_id}/archives/{archive.json()['id']}/restore", headers=headers, json={}
    )
    assert restore.status_code in (201, 202), restore.text
    assert restore.json()["id"]
