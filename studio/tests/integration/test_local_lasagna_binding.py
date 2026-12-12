"""Local CT binding preserves originals; payload reverification is explicit."""

import hashlib
import json

import pytest
from studio_api.db import SessionLocal
from studio_api.services.resources import resolve_revision_path
from studio_api.settings import settings
from studio_scheduler.main import process_imports


@pytest.fixture
def local_manifest(ct):
    folder = settings().import_root_paths[-1] / "lasagna"
    folder.mkdir()
    groups = {}
    for name in ("cos", "grad_mag", "nx", "ny"):
        level = 1 if name == "cos" else 2
        relative = f"{name}.zarr/{level}"
        array = folder / relative
        array.mkdir(parents=True)
        (array / ".zarray").write_text(
            json.dumps(
                {
                    "zarr_format": 2,
                    "shape": [n // (2**level) for n in [100, 120, 140]],
                    "chunks": [2, 2, 2],
                    "dtype": "|u1",
                    "compressor": None,
                    "fill_value": 0,
                    "order": "C",
                    "filters": None,
                }
            )
        )
        (array / "0.0.0").write_bytes(bytes(8))
        groups[name] = {"zarr": relative, "scaledown": level, "channels": [name]}
    (folder / "inference.json").write_text('{"producer": "external"}')
    path = folder / "scroll.lasagna.json"
    path.write_text(
        json.dumps(
            {
                "version": 2,
                "source_to_base": 1,
                "grad_mag_encode_scale": 1000,
                "grad_mag_factor": 1,
                "base_shape_zyx": [100, 120, 140],
                "groups": groups,
                "crops": [[0, 0, 0, 140, 120, 100]],
                "provenance": "inference.json",
            }
        )
    )
    return path


def bind(client, headers, project_id, path, ct_revision, **extra):
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={
            "name": "Local Lasagna",
            "mode": "register",
            "source_path": str(path),
            "stream_ct_revision_id": ct_revision,
            "confirm_ct_binding": True,
            **extra,
        },
    )
    assert response.status_code == 202, response.text
    process_imports(settings())
    return client.get(f"/v1/projects/{project_id}/imports/{response.json()['id']}", headers=headers).json()


def test_local_binding_does_not_copy_channels_or_modify_original(client, headers, project_id, ct, local_manifest):
    original = local_manifest.read_bytes()
    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in local_manifest.parent.rglob("*") if p.is_file()
    }
    job = bind(client, headers, project_id, local_manifest, ct[1])
    assert job["state"] == "COMPLETED", job
    detail = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()
    assert detail["component_kind"] == "lasagna"
    revision = detail["latest_revision"]
    with SessionLocal() as session:
        bound = resolve_revision_path(session, project_id, revision["id"])
    assert bound != local_manifest, "Binding needs a separate managed manifest"
    normalized = json.loads(bound.read_text())
    assert normalized["ct_source"]["source"] == str(ct[0])
    assert normalized["ct_source"]["spacing_xyz"] == [9, 9, 9]
    assert normalized["studio_local"]["ct_binding"] == "USER_CONFIRMED"
    assert normalized["studio_local"]["original_sha256"] == hashlib.sha256(original).hexdigest()
    assert (bound.parent / "original.lasagna.json").read_bytes() == original
    assert normalized["groups"]["cos"]["zarr"] == str(local_manifest.parent / "cos.zarr/1")
    assert not list(bound.parent.rglob("*.zarr"))
    assert before == {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in local_manifest.parent.rglob("*") if p.is_file()
    }
    coverage = client.post(
        f"/v1/projects/{project_id}/input-coverage",
        headers=headers,
        json={"input_revisions": {"source": ct[1], "lasagna_input": revision["id"]}},
    ).json()
    assert coverage["status"] == "known", coverage
    assert coverage["regions"] == [[0, 100, 0, 120, 0, 140]]


@pytest.mark.parametrize("invalid", ["confirmation", "ct_identity", "shape", "channel", "crop"])
def test_local_binding_rejects_invalid_or_unconfirmed_alignment(
    client, headers, project_id, ct, local_manifest, invalid
):
    payload = json.loads(local_manifest.read_text())
    extra = {}
    if invalid == "confirmation":
        extra["confirm_ct_binding"] = False
    elif invalid == "ct_identity":
        payload["ct_source"] = {"source": "different-scan"}
    elif invalid == "shape":
        payload["base_shape_zyx"] = [1, 2, 3]
    elif invalid == "channel":
        array = local_manifest.parent / "cos.zarr/1/.zarray"
        values = json.loads(array.read_text())
        values["shape"] = [1, 2, 3]
        array.write_text(json.dumps(values))
    else:
        payload["crops"] = [[0, 0, 0, 1000, 120, 100]]
    local_manifest.write_text(json.dumps(payload))
    job = bind(client, headers, project_id, local_manifest, ct[1], **extra)
    assert job["state"] == "FAILED", job


@pytest.mark.parametrize("changed", ["original", "channel", "managed"])
def test_bound_revision_reverifies_content_only_on_request(client, headers, project_id, ct, local_manifest, changed):
    job = bind(client, headers, project_id, local_manifest, ct[1])
    assert job["state"] == "COMPLETED", job
    revision = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()[
        "latest_revision"
    ]["id"]
    with SessionLocal() as session:
        bound = resolve_revision_path(session, project_id, revision)
    target = {"original": local_manifest, "channel": local_manifest.parent / "cos.zarr/1/0.0.0", "managed": bound}[
        changed
    ]
    target.write_bytes(target.read_bytes() + b" ")
    response = client.post(
        f"/v1/projects/{project_id}/input-coverage",
        headers=headers,
        json={"input_revisions": {"source": ct[1], "lasagna_input": revision}},
    )
    assert response.status_code == 200 and response.json()["status"] == "known", response.text
    checked = client.post(f"/v1/projects/{project_id}/revisions/{revision}/verify", headers=headers)
    assert checked.json()["status"] == "MISMATCH"


def test_bound_coverage_does_not_hash_payloads(client, headers, project_id, ct, local_manifest, monkeypatch):
    from studio_api.services import resources

    job = bind(client, headers, project_id, local_manifest, ct[1])
    revision = job["resource"]["latest_revision_id"]

    def unexpected_hash(*args, **kwargs):
        pytest.fail("coverage must not recalculate imported payload hashes")

    monkeypatch.setattr(resources, "payload_sha", unexpected_hash)
    monkeypatch.setattr(resources, "_tree_digest", unexpected_hash)
    response = client.post(
        f"/v1/projects/{project_id}/input-coverage",
        headers=headers,
        json={"input_revisions": {"source": ct[1], "lasagna_input": revision}},
    )
    assert response.status_code == 200 and response.json()["status"] == "known", response.text


def test_bound_descriptor_cannot_redirect_to_unregistered_paths(client, headers, project_id, ct, local_manifest):
    job = bind(client, headers, project_id, local_manifest, ct[1])
    revision = job["resource"]["latest_revision_id"]
    with SessionLocal() as session:
        bound = resolve_revision_path(session, project_id, revision)
    descriptor = json.loads(bound.read_text())
    descriptor["groups"]["cos"]["zarr"] = "/etc"
    bound.write_text(json.dumps(descriptor))
    response = client.post(
        f"/v1/projects/{project_id}/input-coverage",
        headers=headers,
        json={"input_revisions": {"source": ct[1], "lasagna_input": revision}},
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "REGISTERED_METADATA_CHANGED"


def test_binding_rejects_another_projects_ct(client, headers, project_id, ct, local_manifest):
    other = client.post("/v1/projects", headers=headers, json={"name": "Other", "slug": "other"}).json()
    job = bind(client, headers, other["id"], local_manifest, ct[1])
    assert job["state"] == "FAILED", job


@pytest.mark.parametrize(
    "invalid",
    [
        "direct_multiscales",
        "metadata_digest",
        "provenance_json",
        "manifest_size",
        "wrapper_size",
        "provenance_size",
        "attrs_size",
    ],
)
def test_binding_rejects_metadata_the_cli_cannot_read(client, headers, project_id, ct, local_manifest, invalid):
    manifest = json.loads(local_manifest.read_bytes())
    if invalid == "direct_multiscales":
        (local_manifest.parent / "cos.zarr/1/.zattrs").write_text('{"multiscales": [{}]}')
    elif invalid == "metadata_digest":
        manifest["groups"]["cos"]["metadata_sha256"] = "0" * 64
    elif invalid == "provenance_json":
        (local_manifest.parent / "inference.json").write_text("not-json")
    elif invalid == "provenance_size":
        (local_manifest.parent / "inference.json").write_text(json.dumps({"padding": "x" * (4 << 20)}))
    elif invalid == "attrs_size":
        (local_manifest.parent / "cos.zarr/1/.zattrs").write_text(json.dumps({"padding": "x" * (4 << 20)}))
    elif invalid == "manifest_size":
        manifest["padding"] = "x" * (4 << 20)
    else:
        manifest["padding"] = ""
        manifest["padding"] = "x" * ((4 << 20) - len(json.dumps(manifest).encode()) - 1)
    local_manifest.write_text(json.dumps(manifest))
    if invalid == "wrapper_size":
        assert local_manifest.stat().st_size < 4 << 20
    job = bind(client, headers, project_id, local_manifest, ct[1])
    assert job["state"] == "FAILED", job


def test_bound_manifest_is_readable_by_installed_cli(client, headers, project_id, ct, local_manifest, tmp_path):
    from winding_field.io import Volume
    from winding_field.lasagna_input import LasagnaInput
    from winding_field.util import digest

    manifest = json.loads(local_manifest.read_bytes())
    direct = {"description": "direct array"}
    (local_manifest.parent / "cos.zarr/1/.zattrs").write_text(json.dumps(direct))
    array = json.loads((local_manifest.parent / "cos.zarr/1/.zarray").read_bytes())
    manifest["groups"]["cos"]["metadata_sha256"] = digest([None, direct, array])
    local_manifest.write_text(json.dumps(manifest))
    job = bind(client, headers, project_id, local_manifest, ct[1])
    assert job["state"] == "COMPLETED", job
    revision = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()[
        "latest_revision"
    ]["id"]
    with SessionLocal() as session:
        path = resolve_revision_path(session, project_id, revision)
    volume = Volume(str(ct[0]), voxel_um=9, cache=tmp_path / "cache", reserve_bytes=0)
    try:
        reader = LasagnaInput(volume, tmp_path / "run", {"lasagna_input": str(path), "reserve_bytes": 0})
        try:
            assert set(reader.products) == {"cos", "grad_mag", "nx", "ny"}
            assert reader.identity["provenance"] == {"producer": "external"}
        finally:
            reader.stack.close()
    finally:
        volume.close()
