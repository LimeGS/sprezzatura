"""Source labels describe actual data, not the location of a cached descriptor."""

import hashlib
import json

import pytest
from studio_api.db import SessionLocal
from studio_api.models import Membership, Resource, ResourceLocation, ResourceRevision
from studio_api.settings import settings


@pytest.mark.parametrize(
    "kind,inspection,scheme,path,expected",
    [
        (
            "field_array",
            {},
            "local",
            "/srv/datasets/fields/phi.npy",
            {"kind": "local", "uri": "/srv/datasets/fields/phi.npy"},
        ),
        (
            "ct",
            {},
            "remote",
            "https://user:secret@example.org/ct.zarr?token=secret#secret",
            {"kind": "remote", "uri": "https://example.org/ct.zarr"},
        ),
        (
            "receipt",
            {"streaming_lasagna": True, "source_url": "https://example.org/prediction.lasagna.json"},
            "managed",
            "/data/managed/stream.lasagna.json",
            {"kind": "remote", "uri": "https://example.org/prediction.lasagna.json"},
        ),
    ],
)
def test_resource_list_reports_source_without_contacting_payloads(
    client, headers, project_id, kind, inspection, scheme, path, expected
):
    with SessionLocal() as session:
        resource = Resource(project_id=project_id, name="Saved input", kind=kind, status="AVAILABLE", created_by="dev")
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256="a" * 64,
            bytes=0,
            scientific_meta={"inspection": inspection},
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(ResourceLocation(revision_id=revision.id, scheme=scheme, path=path, is_managed=scheme == "managed"))
        session.commit()
        rid = resource.id
    url = f"/v1/projects/{project_id}/resources"
    row = next(row for row in client.get(url, headers=headers).json()["resources"] if row["id"] == rid)
    assert row["source"] == expected
    assert client.get(f"{url}/{rid}", headers=headers).json()["source"] == expected


def test_streamed_field_uses_pinned_metadata_url_not_local_descriptor_path(client, headers, project_id):
    path = settings().data_root / "managed-data" / project_id / "existing-field" / "stream.json"
    path.parent.mkdir(parents=True)
    raw = json.dumps({"source": {"base_url": "https://huggingface.co/datasets/test/field/resolve/abc/"}}).encode()
    path.write_bytes(raw)
    with SessionLocal() as session:
        resource = Resource(
            project_id=project_id,
            name="Existing streamed field",
            kind="field_zarr",
            status="AVAILABLE",
            created_by="dev",
        )
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256=hashlib.sha256(raw).hexdigest(),
            bytes=len(raw),
            scientific_meta={"inspection": {"streaming_field": True}},
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(ResourceLocation(revision_id=revision.id, scheme="local", path=str(path), is_managed=True))
        session.commit()
    row = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"][0]
    assert row["source"] == {"kind": "remote", "uri": "https://huggingface.co/datasets/test/field/resolve/abc/"}
    path.write_text(json.dumps({"source": {"base_url": "https://changed.example.org/"}}))
    row = client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"][0]
    assert row["source"] == {"kind": "remote", "uri": None}


@pytest.mark.parametrize("role", ["viewer", "operator"])
def test_source_summary_preserves_existing_path_privacy(client, headers, project_id, monkeypatch, role):
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="reader", role=role))
        resource = Resource(project_id=project_id, name="Private path", kind="ct", status="AVAILABLE", created_by="dev")
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256="a" * 64,
            bytes=0,
            scientific_meta={},
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(ResourceLocation(revision_id=revision.id, scheme="local", path="/private/server/secret.zarr"))
        session.commit()
        rid = resource.id
    monkeypatch.setattr(settings(), "dev_admin", False)
    reader = {"X-Studio-User": "reader"}
    url = f"/v1/projects/{project_id}/resources"
    for endpoint in (url, f"{url}/{rid}"):
        response = client.get(endpoint, headers=reader)
        row = response.json()["resources"][0] if endpoint == url else response.json()
        assert row["source"] == {"kind": "local", "uri": None}
        assert "/private/server" not in response.text


def test_source_uses_latest_revision_and_missing_locations_stay_unknown(client, headers, project_id):
    with SessionLocal() as session:
        resource = Resource(
            project_id=project_id, name="Changing source", kind="ct", status="AVAILABLE", created_by="dev"
        )
        missing = Resource(
            project_id=project_id, name="No location recorded", kind="ct", status="AVAILABLE", created_by="dev"
        )
        session.add_all([resource, missing])
        session.flush()
        for number, scheme, path in [(1, "remote", "https://old.example.org/"), (2, "local", "/mnt/current.zarr")]:
            revision = ResourceRevision(
                resource_id=resource.id,
                revision_no=number,
                content_sha256="a" * 64,
                bytes=0,
                scientific_meta={},
                created_by="dev",
            )
            session.add(revision)
            session.flush()
            session.add(ResourceLocation(revision_id=revision.id, scheme=scheme, path=path))
        session.commit()
    rows = {
        row["name"]: row
        for row in client.get(f"/v1/projects/{project_id}/resources", headers=headers).json()["resources"]
    }
    assert rows["Changing source"]["source"] == {"kind": "local", "uri": "/mnt/current.zarr"}
    assert rows["No location recorded"]["source"] == {"kind": "unknown", "uri": None}
