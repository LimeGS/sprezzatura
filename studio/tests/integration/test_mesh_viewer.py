"""Only authorized GETs may resolve mesh display data; originals stay untouched."""

import base64
import json
from pathlib import Path

from sqlalchemy import select
from studio_api.db import SessionLocal
from studio_api.models import Attempt, Membership, Run
from test_mcp import call
from test_run_lifecycle import claim, make_run

from tests.unit.test_science_mesh import chart, original, sha


def output(client, headers, project_id, worker):
    run, _ = make_run(client, headers, project_id)
    assignment = claim(client, worker)
    root = Path(assignment["output_path"])
    root.mkdir(parents=True)
    with SessionLocal() as session:
        session.get(Run, run["id"]).state = "COMPLETED"
        session.get(Attempt, assignment["attempt_id"]).state = "EXITED"
        session.commit()
    return run["id"], root


def test_models_offer_four_modes_and_verified_components_without_mutation(client, headers, project_id, worker):
    run_id, root = output(client, headers, project_id, worker)
    directory, name, *_ = chart(root)
    before = {p: sha(p) for p in directory.iterdir() if p.is_file()}
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    response = client.get(url, headers=headers)
    assert response.status_code == 200, response.text
    model = response.json()["models"][0]
    assert all(mode["available"] for mode in model["modes"].values())
    assert model["path"] == f"flat/{name}.obj"
    for part in ("geometry", "texture", "original"):
        response = client.get(f"{url}/{model['id']}/components/{part}", headers=headers)
        assert response.status_code == 200, response.text
        assert response.headers["x-studio-mesh-binding"] == model["binding"]
        args = {"path": {"project_id": project_id, "run_id": run_id, "model_id": model["id"], "part": part}}
        piece = call(client, "mesh_model_component", {**args, "headers": {"Range": "bytes=-5"}})["structuredContent"]
        assert piece["status"] == 206
        assert piece["headers"]["x-studio-mesh-binding"] == model["binding"]
        assert base64.b64decode(piece["body_base64"]) == response.content[-5:]
    assert before == {p: sha(p) for p in before}


def test_large_original_mcp_reassembles_by_binding(client, headers, project_id, worker):
    run_id, root = output(client, headers, project_id, worker)
    data = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".ljust(5_243_008, b" ")
    (root / "large.obj").write_bytes(data)
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    model = client.get(url, headers=headers).json()["models"][0]
    args = {"path": {"project_id": project_id, "run_id": run_id, "model_id": model["id"], "part": "original"}}
    received = bytearray()
    etag = None
    for start in range(0, len(data), 1 << 20):
        if start:
            assert etag is not None
            args["headers"] = {"Range": f"bytes={start}-{start + 1048575}", "If-Range": etag}
        response = call(client, "mesh_model_component", args)["structuredContent"]
        assert response["status"] == 206 and response["headers"]["x-studio-mesh-binding"] == model["binding"]
        if etag is None:
            etag = response["headers"]["etag"]
        assert response["headers"]["etag"] == etag
        received.extend(base64.b64decode(response["body_base64"]))
    assert received == data


def test_raw_obj_and_map_models_paginate_and_link_exactly(client, headers, project_id, worker):
    run_id, root = output(client, headers, project_id, worker)
    (root / "large.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    original(root)
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    first = client.get(url, headers=headers, params={"limit": 1}).json()
    assert len(first["models"]) == 1 and first["next_cursor"]
    second = client.get(url, headers=headers, params={"limit": 1, "cursor": first["next_cursor"]}).json()
    assert len(second["models"]) == 1 and not second["next_cursor"]
    raw = client.get(url, headers=headers, params={"mesh": "large.obj"}).json()["models"][0]
    assert raw["modes"]["3d"]["available"] and not raw["modes"]["3d-ct"]["available"]
    assert raw["modes"]["3d-ct"]["reason"]


def test_viewer_read_only_project_boundary_and_changed_binding(client, headers, project_id, worker, monkeypatch):
    from studio_api.settings import settings

    run_id, root = output(client, headers, project_id, worker)
    directory, name, *_ = chart(root)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="reader", role="viewer"))
        session.commit()
    monkeypatch.setattr(settings(), "dev_admin", False)
    reader = {"X-Studio-User": "reader"}
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    response = client.get(url, headers=reader)
    assert response.status_code == 200
    model = response.json()["models"][0]
    (directory / (name + ".png")).write_bytes(b"changed")
    assert client.get(f"{url}/{model['id']}/components/texture", headers=reader).status_code == 409
    assert client.post(url, headers=reader, json={}).status_code == 405
    assert client.get(url.replace(project_id, "other-project"), headers=reader).status_code in (403, 404)


def test_symlink_models_and_uncommitted_original_levels_are_not_admitted(client, headers, project_id, worker, tmp_path):
    run_id, root = output(client, headers, project_id, worker)
    outside = tmp_path / "outside.obj"
    outside.write_text("v 0 0 0\n")
    (root / "escape.obj").symlink_to(outside)
    level = original(root)
    (level / "LEVEL.json").write_text(json.dumps({"files": {}}))
    response = client.get(f"/v1/projects/{project_id}/runs/{run_id}/mesh-models", headers=headers)
    assert response.status_code == 200
    assert not any(m["modes"]["3d"]["available"] for m in response.json()["models"])


def test_plain_geometry_does_not_decode_texture_pixels(client, headers, project_id, worker, monkeypatch):
    from studio_science import mesh as fmt

    run_id, root = output(client, headers, project_id, worker)
    chart(root)

    def unexpected(*args, **kwargs):
        raise AssertionError("Plain mesh decoded CT pixels")

    monkeypatch.setattr(fmt, "picture", unexpected)
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    model = client.get(url, headers=headers).json()["models"][0]
    assert client.get(f"{url}/{model['id']}/components/geometry", headers=headers).status_code == 200


def test_oversized_texture_disables_only_ct_not_plain_mesh(client, headers, project_id, worker):
    import sqlite3

    from PIL import Image

    run_id, root = output(client, headers, project_id, worker)
    directory, name, *_ = chart(root)
    image = directory / (name + ".png")
    Image.new("RGBA", (4097, 2)).save(image)
    with sqlite3.connect(directory / "atlas.sqlite") as db:
        exports = json.loads(db.execute("SELECT exports FROM charts").fetchone()[0])
        exports[image.name] = sha(image)
        db.execute("UPDATE charts SET exports=?", (json.dumps(exports),))
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    model = client.get(url, headers=headers).json()["models"][0]
    assert model["modes"]["3d"]["available"] and model["modes"]["flat"]["available"]
    assert not model["modes"]["3d-ct"]["available"]
    assert client.get(f"{url}/{model['id']}/components/geometry", headers=headers).status_code == 200


def test_original_download_remains_available_above_display_budget(client, headers, project_id, worker, monkeypatch):
    from studio_api.services import mesh_viewer
    from studio_science import mesh as fmt

    run_id, root = output(client, headers, project_id, worker)
    raw = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    (root / "mesh.obj").write_bytes(raw)
    monkeypatch.setattr(fmt, "ENCODED", 10)

    def no_buffered_read(*args, **kwargs):
        raise ValueError("Original downloads must not use the display buffer")

    monkeypatch.setattr(fmt, "read", no_buffered_read)
    monkeypatch.setattr(mesh_viewer, "_read", no_buffered_read)
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    model = client.get(url, headers=headers).json()["models"][0]
    assert not model["modes"]["3d"]["available"]
    response = client.get(f"{url}/{model['id']}/components/original", headers=headers)
    assert response.status_code == 200 and response.content == raw


def test_viewing_an_unstarted_run_does_not_create_workspace_directories(client, headers, project_id):
    from studio_api.services.paths import data_root

    run, _ = make_run(client, headers, project_id)
    root = data_root() / "workspaces" / run["id"]
    if root.exists():
        root.rename(root.with_name(root.name + "-retained"))
    response = client.get(f"/v1/projects/{project_id}/runs/{run['id']}/mesh-models", headers=headers)
    assert response.status_code == 200 and response.json()["models"] == []
    assert not root.exists()


def test_missing_published_texture_keeps_geometry_and_original_visible(client, headers, project_id, worker):
    run_id, root = output(client, headers, project_id, worker)
    directory, name, *_ = chart(root)
    (directory / (name + ".png")).unlink()
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    models = client.get(url, headers=headers).json()["models"]
    assert len(models) == 1
    model = models[0]
    assert model["modes"]["3d"]["available"] and not model["modes"]["3d-ct"]["available"]
    assert client.get(f"{url}/{model['id']}/components/geometry", headers=headers).status_code == 200
    assert client.get(f"{url}/{model['id']}/components/original", headers=headers).status_code == 200


def test_ordinary_retry_uses_actual_attempt_output_not_stale_first_attempt(client, headers, project_id, worker):
    run_id, root = output(client, headers, project_id, worker)
    (root / "stale.obj").write_text("stale first attempt")
    retry = root.with_name("cli-output-2")
    retry.mkdir()
    raw = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    (retry / "current.obj").write_bytes(raw)
    with SessionLocal() as session:
        attempt = session.scalars(select(Attempt).filter_by(run_id=run_id)).one()
        attempt.compiled = {**attempt.compiled, "output_path": str(retry)}
        session.get(Run, run_id).frozen_request = {"output": str(retry)}
        session.commit()
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    models = client.get(url, headers=headers).json()["models"]
    assert [model["path"] for model in models] == ["current.obj"]
    assert client.get(f"{url}/{models[0]['id']}/components/original", headers=headers).content == raw


def test_retry_output_cannot_escape_its_run_workspace(client, headers, project_id, worker):
    run_id, root = output(client, headers, project_id, worker)
    with SessionLocal() as session:
        attempt = session.scalars(select(Attempt).filter_by(run_id=run_id)).one()
        attempt.compiled = {**attempt.compiled, "output_path": str(root.parent.parent / "other-run/cli-output")}
        session.commit()
    response = client.get(f"/v1/projects/{project_id}/runs/{run_id}/mesh-models", headers=headers)
    assert response.status_code == 409


def test_original_notice_reports_saved_omissions_not_just_generic_coverage(client, headers, project_id, worker):
    import sqlite3

    run_id, root = output(client, headers, project_id, worker)
    level = original(root)
    receipt = json.loads((level / "LEVEL.json").read_text())
    receipt["mapping"] = {
        "mapping_domain_faces": 1,
        "source_faces": 20,
        "unmapped_source_faces": 19,
        "topology_masked_area_world2": 3.5,
        "unplaced_connected_piece_area_world2": 7.5,
    }
    receipt["coverage"] = {
        "total_source_faces": 100,
        "total_source_components": 4,
        "unplaced_other_component_area_um2": 120.5,
    }
    (level / "LEVEL.json").write_text(json.dumps(receipt))
    digest = sha(level / "LEVEL.json")
    (level.parent / "ORIGINAL.json").write_text(json.dumps({"level_receipt_sha256": {level.name: digest}}))
    with sqlite3.connect(level.parent / "publications.sqlite") as db:
        db.execute("UPDATE levels SET receipt_sha=?", (digest,))
    model = client.get(f"/v1/projects/{project_id}/runs/{run_id}/mesh-models", headers=headers).json()["models"][0]
    assert "Mapped faces: 1 / 100" in model["notice"]
    assert "Unmapped faces in chosen component: 19" in model["notice"]
    assert "Source components: 4" in model["notice"]
    assert "120.5" in model["notice"] and "3.5" in model["notice"] and "7.5" in model["notice"]


def test_original_download_is_bound_to_open_handle_before_path_replacement(
    client, headers, project_id, worker, tmp_path
):
    import asyncio

    from studio_api.services import mesh_viewer

    run_id, root = output(client, headers, project_id, worker)
    path = root / "mesh.obj"
    raw = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    path.write_bytes(raw)
    secret = tmp_path / "outside-secret"
    secret.write_bytes(b"must never leave the project boundary")
    with SessionLocal() as session:
        run = session.get(Run, run_id)
        model = mesh_viewer.list_models(session, run, 1, 0)[0][0]
        response = mesh_viewer.component(session, run, model["id"], "original")
    path.rename(root / "retained.obj")
    path.symlink_to(secret)
    received = bytearray()

    async def send(message):
        if message["type"] == "http.response.body":
            received.extend(message.get("body", b""))

    async def receive():
        return {"type": "http.disconnect"}

    asyncio.run(
        response(
            {"type": "http", "method": "GET", "headers": [], "asgi": {"version": "3.0", "spec_version": "2.4"}},
            receive,
            send,
        )
    )
    assert bytes(received) == raw


def test_components_support_if_none_match_304_and_invalidate_on_tamper(client, headers, project_id, worker):
    run_id, root = output(client, headers, project_id, worker)
    directory, name, *_ = chart(root)
    url = f"/v1/projects/{project_id}/runs/{run_id}/mesh-models"
    model = client.get(url, headers=headers).json()["models"][0]

    for part in ("geometry", "texture", "original"):
        component_url = f"{url}/{model['id']}/components/{part}"
        first = client.get(component_url, headers=headers)
        assert first.status_code == 200, first.text
        assert first.headers["cache-control"] == "private, no-cache"
        etag = first.headers["etag"]
        assert etag == f'"{model["binding"]}-{part}"'

        not_modified = client.get(component_url, headers={**headers, "If-None-Match": etag})
        assert not_modified.status_code == 304
        assert not_modified.content == b""
        assert not_modified.headers["etag"] == etag
        assert not_modified.headers["x-studio-mesh-binding"] == model["binding"]
        assert not_modified.headers["cache-control"] == "private, no-cache"

        weak = client.get(component_url, headers={**headers, "If-None-Match": f"W/{etag}"})
        assert weak.status_code == 304

        mismatched = client.get(component_url, headers={**headers, "If-None-Match": '"different-etag"'})
        assert mismatched.status_code == 200
        assert mismatched.content == first.content

    # Tampering with a cached texture invalidates both preview cache and ETag and returns 409.
    tex_url = f"{url}/{model['id']}/components/texture"
    tex_etag = f'"{model["binding"]}-texture"'
    png_path = directory / (name + ".png")
    png_path.write_bytes(png_path.read_bytes() + b"tampered")
    assert client.get(tex_url, headers={**headers, "If-None-Match": tex_etag}).status_code == 409
    assert client.get(tex_url, headers=headers).status_code == 409
