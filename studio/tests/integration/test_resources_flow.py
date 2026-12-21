"""Resumable uploads, import jobs and revision verification."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3

import numpy as np
import pytest
from studio_api.settings import settings
from studio_scheduler.main import process_imports


def npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def test_import_payload_validation_leaves_database_writable(client, headers, project_id, monkeypatch):
    from sqlalchemy.engine import make_url
    from studio_api.services import resources

    source = settings().import_root_paths[-1] / "concurrent.npy"
    source.write_bytes(npy_bytes(np.ones((2, 2, 2), dtype="u1")))
    job = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "Concurrent import", "mode": "register", "source_path": str(source)},
    )
    assert job.status_code == 202
    original = resources.inspect_path
    original_hash = resources.payload_sha
    writable = []

    def check_writer():
        with sqlite3.connect(make_url(settings().database_url).database, timeout=0.1) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.rollback()
        writable.append(True)

    def inspect(*args, **kwargs):
        check_writer()
        assert process_imports(settings()) == 0  # A second scheduler must not claim the same import.
        return original(*args, **kwargs)

    def payload_sha(*args, **kwargs):
        check_writer()
        return original_hash(*args, **kwargs)

    monkeypatch.setattr(resources, "inspect_path", inspect)
    monkeypatch.setattr(resources, "payload_sha", payload_sha)
    process_imports(settings())
    result = client.get(f"/v1/projects/{project_id}/imports/{job.json()['id']}", headers=headers).json()
    assert result["state"] == "COMPLETED", result
    assert len(writable) >= 2


def upload_bytes(client, headers, project_id, filename: str, payload: bytes) -> dict:
    start = client.post(
        f"/v1/projects/{project_id}/uploads",
        headers=headers,
        json={
            "filename": filename,
            "expected_bytes": len(payload),
            "expected_sha256": hashlib.sha256(payload).hexdigest(),
        },
    )
    assert start.status_code == 201, start.text
    upload = start.json()
    chunk = client.put(
        f"/v1/projects/{project_id}/uploads/{upload['id']}/chunks",
        headers={**headers, "X-Upload-Offset": "0"},
        content=payload,
    )
    assert chunk.status_code == 200, chunk.text
    done = client.post(f"/v1/projects/{project_id}/uploads/{upload['id']}/complete", headers=headers)
    assert done.status_code == 200, done.text
    return done.json()


def test_upload_is_imported_verified_and_listed(client, headers, project_id):
    array = np.arange(3 * 4 * 5, dtype="<u2").reshape(3, 4, 5)
    payload = npy_bytes(array)
    upload = upload_bytes(client, headers, project_id, "volume.npy", payload)

    job = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "Volume", "kind_hint": "ct", "mode": "upload", "upload_id": upload["id"]},
    )
    assert job.status_code == 202, job.text
    import_id = job.json()["id"]

    assert process_imports(settings()) >= 1
    finished = client.get(f"/v1/projects/{project_id}/imports/{import_id}", headers=headers).json()
    assert finished["state"] == "COMPLETED", finished

    resources = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
    assert len(resources) == 1
    detail = client.get(f"/v1/projects/{project_id}/resources/{resources[0]['id']}", headers=headers).json()
    assert detail["kind"] == "ct"
    assert detail["status"] == "AVAILABLE"
    revision = detail["latest_revision"]
    assert revision["content_sha256"] == hashlib.sha256(payload).hexdigest()
    assert revision["scientific_metadata"]["verification_scope"] == "FULL_FILE_SHA256"
    assert revision["geometry"]["shape_zyx"] == [3, 4, 5]

    verification = client.post(f"/v1/projects/{project_id}/revisions/{revision['id']}/verify", headers=headers)
    assert verification.status_code == 200, verification.text
    assert verification.json()["status"] == "VERIFIED"
    detail = client.get(f"/v1/projects/{project_id}/revisions/{revision['id']}", headers=headers).json()
    assert detail["verification_progress"]["status"] == "exited"
    assert finished["progress"]["status"] == "exited"

    from studio_api.db import session_scope
    from studio_api.models import ResourceRevision
    from studio_api.services.resources import resolve_revision_path

    with session_scope() as session:
        record = session.get(ResourceRevision, revision["id"])
        record.scientific_meta = {**record.scientific_meta, "verification_scope": "FULL_TREE_SHA256"}
        location = resolve_revision_path(session, project_id, record.id)
    verify = f"/v1/projects/{project_id}/revisions/{revision['id']}/verify"
    assert client.post(verify, headers=headers).json()["status"] == "VERIFIED"
    location.unlink()
    location.mkdir()
    assert client.post(verify, headers=headers).json()["status"] == "MISMATCH"


def test_managed_tree_rejects_a_symlink_to_identical_content(client, headers, project_id, monkeypatch):
    from studio_api.db import session_scope
    from studio_api.services.resources import resolve_revision_path

    source = settings().import_root_paths[-1] / "one-member"
    source.mkdir()
    (source / "x").write_bytes(b"1")
    url = f"/v1/projects/{project_id}"
    job = client.post(
        url + "/imports", headers=headers, json={"name": "Tree", "mode": "copy", "source_path": str(source)}
    )
    assert job.status_code == 202
    assert process_imports(settings()) >= 1
    result = client.get(url + "/imports/" + job.json()["id"], headers=headers).json()
    revision = result["resource"]["latest_revision_id"]
    with session_scope() as session:
        path = resolve_revision_path(session, project_id, revision)
    verify = f"{url}/revisions/{revision}/verify"
    assert client.post(verify, headers=headers).json()["status"] == "VERIFIED"
    backup = path.rename(path.with_name("backup"))
    path.symlink_to(backup, target_is_directory=True)
    monkeypatch.setattr("studio_api.services.resources._tree_digest", lambda *_args, **_kwargs: pytest.fail("followed"))
    assert client.post(verify, headers=headers).json()["status"] == "MISMATCH"


def test_field_plan_freezes_the_surface_config_and_starts_a_run(client, headers, project_id, worker):
    from studio_api.services.paths import workspace_root

    array = np.linspace(-2, 2, 4 * 5 * 6, dtype="<f4").reshape(4, 5, 6)
    payload = npy_bytes(array)
    upload = upload_bytes(client, headers, project_id, "field.npy", payload)
    job = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "Field", "kind_hint": "field_array", "mode": "upload", "upload_id": upload["id"]},
    )
    assert job.status_code == 202, job.text
    assert process_imports(settings()) >= 1
    finished = client.get(f"/v1/projects/{project_id}/imports/{job.json()['id']}", headers=headers).json()
    assert finished["state"] == "COMPLETED", finished
    resource = next(
        item
        for item in client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
        if item["id"] == finished["resource_id"]
    )
    revision_id = resource["latest_revision_id"]

    parameters = {"spacing_xyz": [2.0, 3.0, 4.0], "origin_xyz": [1.0, 2.0, 3.0], "levels": [-1, 0, 1]}
    plan_response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={
            "recipe_id": "prepared.field.surfaces",
            "parameters": parameters,
            "input_revisions": {"field": revision_id},
        },
    )
    assert plan_response.status_code == 201, plan_response.text
    plan = plan_response.json()
    assert plan["preflight"]["ok"] is True, plan["preflight"]
    assert "<run-workspace>/surface-run.json" in plan["preview"]["argv"]

    run_response = client.post(
        f"/v1/projects/{project_id}/runs",
        headers=headers,
        json={
            "name": "field surfaces",
            "recipe_id": "prepared.field.surfaces",
            "parameters": parameters,
            "input_revisions": {"field": revision_id},
            "plan_id": plan["id"],
        },
    )
    assert run_response.status_code == 202, run_response.text
    config_path = workspace_root(run_response.json()["id"]) / "surface-run.json"
    config = json.loads(config_path.read_text())
    assert config["schema"] == "winding-surfaces-v1"
    assert config["field"]["kind"] == "npy"
    assert config["field"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert config["geometry"]["shape_zyx"] == [4, 5, 6]
    assert config["geometry"]["spacing_xyz"] == [2.0, 3.0, 4.0]
    assert config["geometry"]["origin_xyz"] == [1.0, 2.0, 3.0]
    assert config["levels"] == [-1.0, 0.0, 1.0]

    claim = client.post("/v1/workers/claim", headers={"X-Worker-Token": worker["X-Worker-Token"]})
    assert claim.status_code == 200, claim.text
    assignment = claim.json()["assignment"]
    assert assignment is not None, claim.text
    assert assignment["argv"][assignment["argv"].index("--config") + 1] == str(config_path)
    assert not {"--field", "--levels", "--origin-xyz", "--spacing-xyz"} & set(assignment["argv"])


def test_duplicate_upload_offset_is_rejected(client, headers, project_id):
    payload = b"abcdef"
    start = client.post(
        f"/v1/projects/{project_id}/uploads",
        headers=headers,
        json={"filename": "data.bin", "expected_bytes": len(payload)},
    ).json()
    first = client.put(
        f"/v1/projects/{project_id}/uploads/{start['id']}/chunks",
        headers={**headers, "X-Upload-Offset": "0"},
        content=payload[:3],
    )
    assert first.status_code == 200
    replay = client.put(
        f"/v1/projects/{project_id}/uploads/{start['id']}/chunks",
        headers={**headers, "X-Upload-Offset": "0"},
        content=payload[:3],
    )
    assert replay.status_code == 409
    assert replay.json()["error"]["code"] == "UPLOAD_OFFSET"


def test_incomplete_upload_cannot_complete_or_import(client, headers, project_id):
    start = client.post(
        f"/v1/projects/{project_id}/uploads",
        headers=headers,
        json={"filename": "partial.npy", "expected_bytes": 10},
    ).json()
    complete = client.post(f"/v1/projects/{project_id}/uploads/{start['id']}/complete", headers=headers)
    assert complete.status_code == 409
    assert complete.json()["error"]["code"] == "UPLOAD_INCOMPLETE"


def test_import_outside_roots_is_refused(client, headers, project_id, tmp_path):
    outside = tmp_path / "outside.npy"
    outside.write_bytes(b"nope")
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "outside", "mode": "register", "source_path": str(outside)},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "IMPORT_OUTSIDE_ROOTS"


def test_remote_import_is_disabled_by_default(client, headers, project_id):
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "remote", "mode": "remote", "source_url": "https://example.org/data.zarr"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "REMOTE_IMPORTS_DISABLED"


def test_remote_requires_explicit_metadata_consent(client, headers, project_id, monkeypatch):
    monkeypatch.setattr(settings(), "allow_remote_imports", True)
    monkeypatch.setattr(settings(), "remote_import_allowlist", "example.org")
    url = f"/v1/projects/{project_id}/imports"
    body = {"name": "remote", "mode": "remote", "source_url": "https://example.org/data.zarr"}
    for extra in ({}, {"acknowledge_metadata_only": False}, {"acknowledge_metadata_only": "true"}):
        assert client.post(url, headers=headers, json={**body, **extra}).status_code == 422
    assert process_imports(settings()) == 0
    response = client.post(url, headers=headers, json={**body, "acknowledge_metadata_only": True})
    assert response.status_code == 202, response.text
    assert process_imports(settings()) == 1
    job = client.get(url, headers=headers).json()["imports"][0]
    assert job["state"] == "COMPLETED" and job["producer_run_id"] is None
    resource = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()
    assert resource["status"] == "REMOTE_UNVERIFIED"
    revision = resource["latest_revision"]
    assert revision["bytes"] == 0 and revision["locations"][0]["scheme"] == "remote"
    assert revision["scientific_metadata"]["verification_scope"] == "REMOTE_UNVERIFIED"
    assert revision["scientific_metadata"]["payload_verified"] is False


def test_native_scheduler_rechecks_pending_imports(client, headers, project_id, monkeypatch):
    from studio_api.db import session_scope
    from studio_api.models import ImportJob

    monkeypatch.setattr(settings(), "native_only", True)
    url = f"/v1/projects/{project_id}/imports"
    rejected = client.post(url, headers=headers, json={"name": "pair", "mode": "prepared_assets"})
    assert rejected.status_code == 422 and rejected.json()["error"]["code"] == "PREPARATION_UNAVAILABLE"
    assert client.get(url, headers=headers).json()["total"] == 0
    with session_scope() as session:
        for mode, state in (("prepared_assets", "QUEUED"), ("prepared_assets", "PREPARING"), ("remote", "QUEUED")):
            session.add(
                ImportJob(
                    project_id=project_id,
                    source_kind=mode,
                    source_path="https://example.org/data.zarr",
                    state=state,
                    created_by="dev",
                )
            )
    process_imports(settings())
    assert process_imports(settings()) == 0
    jobs = client.get(url, headers=headers).json()["imports"]
    assert len(jobs) == 3
    for job in jobs:
        assert job["state"] == "FAILED" and job["resource_id"] is None and job["producer_run_id"] is None
        assert ("historical preparation worker" if job["mode"] == "prepared_assets" else "disabled") in job["error"]
    assert client.get(f"/v1/projects/{project_id}/runs", headers=headers).json()["total"] == 0


def test_exact_tag_membership_and_shared_limits(client, headers, project_id):
    source = settings().import_root_paths[-1] / "tagged.npy"
    source.write_bytes(npy_bytes(np.ones((2, 2, 2), dtype="u1")))
    base = f"/v1/projects/{project_id}"
    body = {"name": "tagged", "mode": "register", "source_path": str(source)}
    tags = ["alphabet", "A%_ña", "x" * 80] + [str(i) for i in range(47)]
    created = client.post(base + "/imports", headers=headers, json={**body, "tags": tags})
    assert created.status_code == 202
    assert process_imports(settings()) == 1
    url = base + "/resources"
    row = client.get(url, headers=headers, params={"tag": "A%_ña"}).json()["resources"][0]
    assert row["tags"] == tags
    for tag in ("alpha", "A%_", "a%_ña"):
        assert client.get(url, headers=headers, params={"tag": tag}).json()["resources"] == []
    detail = f"{url}/{row['id']}"
    for invalid in (tags + ["extra"], ["x" * 81]):
        assert client.post(base + "/imports", headers=headers, json={**body, "tags": invalid}).status_code == 422
        assert client.patch(detail, headers=headers, json={"tags": invalid}).status_code == 422
    assert client.patch(detail, headers=headers, json={"tags": tags[::-1]}).json()["tags"] == tags[::-1]


def test_register_import_does_not_copy_payload(client, headers, project_id):
    incoming = settings().import_root_paths[-1]
    source = incoming / "registered.npy"
    source.write_bytes(npy_bytes(np.arange(8, dtype="<u2").reshape(2, 2, 2)))
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": "registered", "mode": "register", "source_path": str(source)},
    )
    assert response.status_code == 202
    assert process_imports(settings()) >= 1
    detail = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"][0]
    fetched = client.get(f"/v1/projects/{project_id}/resources/{detail['id']}", headers=headers).json()
    location = fetched["latest_revision"]["locations"][0]
    assert location["scheme"] == "local"
    assert location["is_managed"] is False
    assert json.dumps(fetched)


def register_path(client, headers, project_id, source, **extra):
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": source.name, "mode": "register", "source_path": str(source), **extra},
    )
    assert response.status_code == 202, response.text
    process_imports(settings())
    return client.get(f"/v1/projects/{project_id}/imports/{response.json()['id']}", headers=headers).json()


@pytest.mark.parametrize(
    ("format", "kind", "component"),
    [
        ("lasagna", "receipt", "lasagna"),
        ("fibres", "fibres_afv", "fibres_afv"),
        ("field", "field_array", "field_array"),
        ("run", "run_bundle", "other"),
    ],
)
def test_server_scientific_assets_keep_original_location(client, headers, project_id, format, kind, component):
    from studio_api.services.paths import managed_data_root

    root = settings().import_root_paths[-1]
    if format == "lasagna":
        source = root / "input.lasagna.json"
        groups = {}
        for name in ("nx", "ny", "cos", "grad_mag"):
            folder = root / name
            folder.mkdir()
            (folder / ".zarray").write_text('{"zarr_format":2,"shape":[2,2,2],"chunks":[2,2,2],"dtype":"|u1"}')
            groups[name] = {"zarr": name, "scaledown": 0, "channels": [name]}
        source.write_text(json.dumps({"version": 2, "base_shape_zyx": [2, 2, 2], "groups": groups}))
    elif format == "fibres":
        source = root / "fibres.afv"
        with sqlite3.connect(source) as db:
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
    elif format == "field":
        source = root / "field with spaces.npy"
        source.write_bytes(npy_bytes(np.ones((2, 2, 2), dtype="<f4")))
    else:
        source = root / "existing run"
        source.mkdir()
        (source / "RUN.json").write_text('{"schema":"winding-field-run-v1"}')
        (source / "field.npy").write_bytes(npy_bytes(np.ones((2, 2, 2), dtype="<f4")))
    before = sorted(str(p) for p in managed_data_root(project_id).rglob("*") if p.is_file())
    job = register_path(client, headers, project_id, source)
    assert job["state"] == "COMPLETED", job
    detail = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()
    assert (detail["kind"], detail["component_kind"]) == (kind, component)
    assert detail["latest_revision"]["locations"][0] == {
        "scheme": "local",
        "path": str(source),
        "size": detail["latest_revision"]["bytes"],
        "is_managed": False,
        "read_only": True,
        "verified_sha256": detail["latest_revision"]["content_sha256"],
    }
    assert sorted(str(p) for p in managed_data_root(project_id).rglob("*") if p.is_file()) == before


def test_server_registration_rejects_mismatched_kind_hint(client, headers, project_id):
    source = settings().import_root_paths[-1] / "not-a-field.json"
    source.write_text('{"description":"not array data"}')
    job = register_path(client, headers, project_id, source, kind_hint="field_array")
    assert job["state"] == "FAILED"
    assert "selected kind does not match" in job["error"]


def test_server_registration_rejects_symlinked_directory_members(client, headers, project_id):
    root = settings().import_root_paths[-1]
    source = root / "bundle"
    source.mkdir()
    (root / "real").mkdir()
    (root / "real/data").write_text("original")
    (source / "linked").symlink_to(root / "real", target_is_directory=True)
    job = register_path(client, headers, project_id, source)
    assert job["state"] == "FAILED"
    assert "symlinked bundle directories" in job["error"]


def test_server_lasagna_rejects_dependency_outside_import_roots(client, headers, project_id, tmp_path):
    source = settings().import_root_paths[-1] / "unsafe.lasagna.json"
    outside = tmp_path / "outside"
    outside.mkdir()
    source.write_text(
        json.dumps(
            {
                "version": 2,
                "groups": {
                    name: {"zarr": str(outside), "channels": [name], "scaledown": 0}
                    for name in ("nx", "ny", "cos", "grad_mag")
                },
            }
        )
    )
    job = register_path(client, headers, project_id, source)
    assert job["state"] == "FAILED"
    assert "outside every authorized import root" in job["error"]


@pytest.mark.parametrize("change", ["same_size", "tree_member", "missing", "symlink"])
def test_registered_content_changes_require_explicit_reverification(client, headers, project_id, change):
    from studio_api.db import session_scope
    from studio_api.errors import ApiError
    from studio_api.services.resources import resolve_revision_path

    root = settings().import_root_paths[-1]
    source = root / "asset"
    if change == "tree_member":
        source.mkdir()
        member = source / "data"
    else:
        member = source
    member.write_bytes(b"original")
    job = register_path(client, headers, project_id, source)
    revision = job["resource"]["latest_revision_id"]
    with session_scope() as session:
        assert resolve_revision_path(session, project_id, revision) == source
    if change == "same_size":
        member.write_bytes(b"modified")
    elif change in {"tree_member", "missing"}:
        member.unlink()
    else:
        member.unlink()
        (root / "other").write_bytes(b"original")
        member.symlink_to(root / "other")
    if change in {"missing", "symlink"}:
        with session_scope() as session, pytest.raises(ApiError) as error:
            resolve_revision_path(session, project_id, revision)
        assert error.value.code == {"missing": "PAYLOAD_UNAVAILABLE", "symlink": "SYMLINK_REJECTED"}[change]
    else:
        with session_scope() as session:
            assert resolve_revision_path(session, project_id, revision) == source
        checked = client.post(f"/v1/projects/{project_id}/revisions/{revision}/verify", headers=headers)
        assert checked.json()["status"] == "MISMATCH"


@pytest.mark.parametrize("unsafe", ["symlink", "fifo"])
def test_registered_tree_path_safety_survives_without_rehashing(client, headers, project_id, monkeypatch, unsafe):
    import os

    from studio_api.db import session_scope
    from studio_api.errors import ApiError
    from studio_api.services import resources

    root = settings().import_root_paths[-1]
    source = root / "safe-tree"
    source.mkdir()
    member = source / "data"
    member.write_bytes(b"original")
    revision = register_path(client, headers, project_id, source)["resource"]["latest_revision_id"]
    member.unlink()
    if unsafe == "symlink":
        (root / "outside").write_bytes(b"private")
        member.symlink_to(root / "outside")
    else:
        os.mkfifo(member)

    def unexpected_hash(*args, **kwargs):
        raise AssertionError("unsafe path must be rejected without reading payloads")

    monkeypatch.setattr(resources, "payload_sha", unexpected_hash)
    with session_scope() as session, pytest.raises(ApiError) as error:
        resources.resolve_revision_path(session, project_id, revision)
    assert error.value.code == {"symlink": "SYMLINK_REJECTED", "fifo": "UNSUPPORTED_PAYLOAD"}[unsafe]


def test_registered_large_files_receive_real_payload_hashes(client, headers, project_id, monkeypatch):
    from studio_api.services import resources

    monkeypatch.setattr(resources, "HASH_FULL_LIMIT", 4)
    source = settings().import_root_paths[-1] / "larger.bin"
    source.write_bytes(b"original payload")
    job = register_path(client, headers, project_id, source)
    detail = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()
    revision = detail["latest_revision"]
    assert revision["scientific_metadata"]["verification_scope"] == "FULL_FILE_SHA256"
    assert revision["content_sha256"] == hashlib.sha256(b"original payload").hexdigest()
    source.write_bytes(b"modified payload")
    checked = client.post(f"/v1/projects/{project_id}/revisions/{revision['id']}/verify", headers=headers)
    assert checked.json()["status"] == "MISMATCH"


def test_legacy_metadata_only_registration_cannot_be_used_as_verified(client, headers, project_id):
    from studio_api.db import session_scope
    from studio_api.errors import ApiError
    from studio_api.models import ResourceRevision
    from studio_api.services.resources import resolve_revision_path

    source = settings().import_root_paths[-1] / "legacy.bin"
    source.write_bytes(b"original")
    revision = register_path(client, headers, project_id, source)["resource"]["latest_revision_id"]
    with session_scope() as session:
        record = session.get(ResourceRevision, revision)
        record.scientific_meta = {**record.scientific_meta, "verification_scope": "METADATA_ONLY"}
    with session_scope() as session, pytest.raises(ApiError) as error:
        resolve_revision_path(session, project_id, revision)
    assert error.value.code == "REGISTERED_PAYLOAD_UNVERIFIED"


@pytest.mark.parametrize("directory", [False, True])
def test_archiving_registered_assets_never_deletes_originals(client, headers, project_id, directory):
    source = settings().import_root_paths[-1] / "original"
    if directory:
        source.mkdir()
    member = source / "data" if directory else source
    member.write_bytes(b"precious original")
    job = register_path(client, headers, project_id, source)
    archived = client.delete(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers)
    assert archived.status_code == 202
    assert archived.json()["status"] == "ARCHIVED"
    assert member.read_bytes() == b"precious original"


def test_changed_server_field_is_not_rehashed_for_a_plan(client, headers, project_id):
    source = settings().import_root_paths[-1] / "field.npy"
    source.write_bytes(npy_bytes(np.ones((2, 2, 2), dtype="<f4")))
    revision = register_path(client, headers, project_id, source)["resource"]["latest_revision_id"]
    source.write_bytes(npy_bytes(np.zeros((2, 2, 2), dtype="<f4")))
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={
            "recipe_id": "prepared.field.surfaces",
            "parameters": {"spacing_xyz": [1, 1, 1], "levels": [0]},
            "input_revisions": {"field": revision},
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["state"] == "READY", response.text
    checked = client.post(f"/v1/projects/{project_id}/revisions/{revision}/verify", headers=headers)
    assert checked.json()["status"] == "MISMATCH"
    assert client.get(f"/v1/projects/{project_id}/runs", headers=headers).json()["runs"] == []


def test_registered_lasagna_reverifies_channels_only_on_request(client, headers, project_id):
    from studio_api.db import session_scope
    from studio_api.services.resources import resolve_revision_path

    root = settings().import_root_paths[-1]
    channel = root / "channel"
    channel.mkdir()
    (channel / "0.0.0").write_bytes(b"original")
    source = root / "input.lasagna.json"
    source.write_text(
        json.dumps(
            {
                "version": 2,
                "groups": {
                    name: {"zarr": "channel", "scaledown": 0, "channels": [name]}
                    for name in ("nx", "ny", "cos", "grad_mag")
                },
            }
        )
    )
    revision = register_path(client, headers, project_id, source)["resource"]["latest_revision_id"]
    with session_scope() as session:
        assert resolve_revision_path(session, project_id, revision) == source
    (channel / "0.0.0").write_bytes(b"modified")
    with session_scope() as session:
        assert resolve_revision_path(session, project_id, revision) == source
    checked = client.post(f"/v1/projects/{project_id}/revisions/{revision}/verify", headers=headers)
    assert checked.json()["status"] == "MISMATCH"


@pytest.mark.parametrize("when", ["ready_plan", "queued_run"])
def test_registered_source_is_not_rehashed_at_start_and_claim(client, headers, project_id, worker, monkeypatch, when):
    from studio_api.services import resources

    source = settings().import_root_paths[-1] / "field.npy"
    source.write_bytes(npy_bytes(np.ones((2, 2, 2), dtype="<f4")))
    revision = register_path(client, headers, project_id, source)["resource"]["latest_revision_id"]
    request = {
        "recipe_id": "prepared.field.surfaces",
        "parameters": {"spacing_xyz": [1, 1, 1], "levels": [0]},
        "input_revisions": {"field": revision},
    }
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=request)
    assert plan.status_code == 201 and plan.json()["state"] == "READY", plan.text
    request.update(name="no changed source", plan_id=plan.json()["id"])

    def unexpected_hash(*args, **kwargs):
        pytest.fail("execution must not recalculate imported payload hashes")

    monkeypatch.setattr(resources, "payload_sha", unexpected_hash)
    monkeypatch.setattr(resources, "_tree_digest", unexpected_hash)
    if when == "ready_plan":
        source.write_bytes(npy_bytes(np.zeros((2, 2, 2), dtype="<f4")))
        response = client.post(f"/v1/projects/{project_id}/runs", headers=headers, json=request)
        assert response.status_code == 202, response.text
    else:
        run = client.post(f"/v1/projects/{project_id}/runs", headers=headers, json=request)
        assert run.status_code == 202, run.text
        source.write_bytes(npy_bytes(np.zeros((2, 2, 2), dtype="<f4")))
        claim = client.post("/v1/workers/claim", headers={"X-Worker-Token": worker["X-Worker-Token"]})
        assert claim.json()["assignment"] is not None, claim.text


def test_unreadable_directory_is_not_registered_as_an_empty_verified_tree(client, headers, project_id, monkeypatch):
    import os
    from pathlib import Path

    source = settings().import_root_paths[-1] / "unreadable"
    source.mkdir()
    (source / "data").write_text("not visible to the service account")
    scandir = os.scandir

    def denied(path):
        if Path(path) == source:
            raise PermissionError("server asset read denied")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", denied)
    job = register_path(client, headers, project_id, source)
    assert job["state"] == "FAILED"
    assert "read denied" in job["error"]


def local_lasagna(root, channel="channel"):
    folder = root / "channel"
    folder.mkdir(exist_ok=True)
    (folder / "0.0.0").write_bytes(b"original")
    source = root / "input.lasagna.json"
    source.write_text(
        json.dumps(
            {
                "version": 2,
                "groups": {
                    name: {"zarr": channel, "scaledown": 0, "channels": [name]}
                    for name in ("nx", "ny", "cos", "grad_mag")
                },
            }
        )
    )
    return source


def test_registered_dependency_revalidates_original_intermediate_path(client, headers, project_id):
    from studio_api.db import session_scope
    from studio_api.errors import ApiError
    from studio_api.services.resources import resolve_revision_path

    root = settings().import_root_paths[-1]
    (root / "hop").mkdir()
    source = local_lasagna(root, "hop/../channel")
    revision = register_path(client, headers, project_id, source)["resource"]["latest_revision_id"]
    (root / "hop").rmdir()
    (root / "other/inner").mkdir(parents=True)
    (root / "other/channel").mkdir()
    (root / "other/channel/0.0.0").write_bytes(b"different")
    (root / "hop").symlink_to(root / "other/inner", target_is_directory=True)
    with session_scope() as session, pytest.raises(ApiError):
        resolve_revision_path(session, project_id, revision)


@pytest.mark.parametrize("reference", ["channel", ".zattrs"])
def test_special_dependencies_are_rejected_before_payload_open(client, headers, project_id, monkeypatch, reference):
    import os
    import stat

    from studio_api.services import resources

    root = settings().import_root_paths[-1]
    source = local_lasagna(root)
    if reference == "channel":
        (root / "channel/0.0.0").unlink()
        (root / "channel").rmdir()
    os.mkfifo(root / reference)
    original = resources.payload_sha

    def bounded_read(path, **kwargs):
        if stat.S_ISFIFO(path.stat().st_mode):
            raise AssertionError("special file reached payload read")
        return original(path, **kwargs)

    monkeypatch.setattr(resources, "payload_sha", bounded_read)
    job = register_path(client, headers, project_id, source)
    assert job["state"] == "FAILED"
    assert "regular file" in job["error"]


def test_legacy_lasagna_without_dependency_identity_requires_reimport(client, headers, project_id):
    from studio_api.db import session_scope
    from studio_api.errors import ApiError
    from studio_api.models import ResourceRevision
    from studio_api.services.resources import resolve_revision_path

    source = local_lasagna(settings().import_root_paths[-1])
    revision = register_path(client, headers, project_id, source)["resource"]["latest_revision_id"]
    with session_scope() as session:
        record = session.get(ResourceRevision, revision)
        inspection = dict(record.scientific_meta["inspection"])
        inspection.pop("registered_dependencies")
        record.scientific_meta = {**record.scientific_meta, "inspection": inspection}
    with session_scope() as session, pytest.raises(ApiError) as error:
        resolve_revision_path(session, project_id, revision)
    assert error.value.code == "REGISTERED_PAYLOAD_UNVERIFIED"
    response = client.post(f"/v1/projects/{project_id}/revisions/{revision}/verify", headers=headers)
    assert response.json()["status"] == "METADATA_ONLY"
