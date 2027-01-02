"""Native C++ mesh source catalog, geometry pinning, stream descriptors, and engine staging."""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path

import numpy as np
import pytest
from sprezzatura.worker import Controls, digest, encode
from sqlalchemy import select
from studio_api.audit import audit
from studio_api.db import SessionLocal
from studio_api.errors import ApiError
from studio_api.models import Membership, Resource, ResourceLocation, ResourceRevision
from studio_api.services import engine as engine_service
from studio_api.services.paths import managed_data_root
from studio_api.settings import settings

GEOMETRY = dict(
    frame="test-world",
    voxel_um=1.0,
    origin_xyz=[0.0, 0.0, 0.0],
    spacing_xyz=[2.0, 3.0, 4.0],
    shape_zyx=[5, 6, 7],
    sheet_step=1.0,
)


def asset(project_id, *, name="Example field", geometry=None):
    path = managed_data_root(project_id) / "mesh-fixture.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.indices((5, 6, 7))[2].astype("float32"))
    with SessionLocal() as session:
        resource = Resource(project_id=project_id, name=name, kind="field_array", status="AVAILABLE", created_by="dev")
        session.add(resource)
        session.flush()
        revision = ResourceRevision(
            resource_id=resource.id,
            revision_no=1,
            content_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            bytes=path.stat().st_size,
            scientific_meta={
                "resource_kind": "field_array",
                "verification_scope": "FULL_FILE_SHA256",
                "inspection": {
                    "kind": "npy",
                    "shape": [5, 6, 7],
                    "dtype": "float32",
                    **({"geometry": geometry} if geometry else {}),
                },
            },
            created_by="dev",
        )
        session.add(revision)
        session.flush()
        session.add(
            ResourceLocation(
                revision_id=revision.id, path=str(path), size=path.stat().st_size, is_managed=True, read_only=True
            )
        )
        session.commit()
        return "asset:" + revision.id, path


def make_engine_run(
    project_id: str,
    run_id: str,
    *,
    status: str = "SUCCEEDED",
    operation: str = "run",
    command: str = "run",
    products: dict[str, bytes] | None = None,
    recipe: dict | None = None,
    monkeypatch=None,
    tmp_path: Path | None = None,
) -> Path:
    if monkeypatch is not None and tmp_path is not None:
        monkeypatch.setattr(settings(), "data_root", tmp_path)
        monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
        (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)
    root = engine_service.root_dir()
    pending = root / "pending"
    for sub in ("inbox", "claimed", "results"):
        (pending / sub).mkdir(parents=True, mode=0o700, exist_ok=True)
    folder = engine_service.project_dir(project_id) / run_id
    work = folder / "work"
    product_dir = work / "product"
    product_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    payload_recipe = recipe or {
        "schema": "sprezzatura-native-v1",
        "frame": "native/test",
        "sheet_step": 1.0,
        "grid": {"shape_zyx": [5, 6, 7], "origin_xyz": [0.0, 0.0, 0.0], "spacing_xyz": [2.0, 3.0, 4.0]},
    }
    recipe_bytes = json.dumps(payload_recipe).encode()
    (work / "recipe.json").write_bytes(recipe_bytes)
    attempt_id = digest(f"{run_id}:1".encode())[:32]
    assignment_sha = digest(f"{run_id}:assign".encode())
    product_hashes: dict[str, str] = {}
    for name, content in (products or {}).items():
        target = product_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        product_hashes[name] = hashlib.sha256(content).hexdigest()
    meta = {
        "schema": "sprezzatura-queue-run-v1",
        "run_id": run_id,
        "attempt_id": attempt_id,
        "assignment_sha256": assignment_sha,
        "operation": operation,
        "command": command,
        "status": status,
        "binary_sha256": settings().engine_sha256,
        "config_sha256": digest(recipe_bytes),
        "products": product_hashes,
        "result": {"last_stage": "field"} if status in {"SUCCEEDED", "PAUSED"} else None,
        "controls": Controls().as_dict() if hasattr(Controls(), "as_dict") else {},
    }
    if status in {"SUCCEEDED", "PAUSED", "FAILED"}:
        res_dir = pending / "results" / attempt_id
        res_dir.mkdir(parents=True, exist_ok=True)
        res_payload = {
            "schema": "sprezzatura-queue-event-v1",
            "attempt_id": attempt_id,
            "assignment_sha256": assignment_sha,
            "status": status,
            "exit_code": 0 if status in {"SUCCEEDED", "PAUSED"} else 1,
            "products": product_hashes,
        }
        raw = encode(res_payload)
        (res_dir / "result.json").write_bytes(raw)
        (res_dir / "event.json").write_bytes(encode({**res_payload, "result_sha256": digest(raw)}))
    (folder / "current.json").write_bytes(encode(meta))
    with SessionLocal() as session:
        audit(
            session,
            project_id=project_id,
            actor="dev",
            action="engine.submit",
            object_type="engine_run",
            object_id=run_id,
            detail={"operation": operation, "command": command},
        )
        session.commit()
    return folder


def _stub_queue_status(monkeypatch, mapping: dict[str, dict], product_files: dict[tuple[str, str], Path]):
    class FakeQueue:
        def status(self, folder: Path):
            if folder.name not in mapping:
                raise FileNotFoundError(folder.name)
            return mapping[folder.name]

        def open_product(self, folder: Path, product_name: str):
            key = (folder.name, product_name)
            if key not in product_files:
                from sprezzatura.worker import QueueError

                raise QueueError("NOT_FOUND", "missing product")
            path = product_files[key]
            return path.open("rb"), hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(engine_service, "queue", lambda: FakeQueue())


def test_mesh_sources_lists_assets_streams_and_native_engine_fields(client, headers, project_id, monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)
    source_asset, _ = asset(project_id)
    other = client.post("/v1/projects", headers=headers, json={"name": "Other", "slug": "other-mesh"}).json()["id"]

    ok_id = "1" * 32
    paused_id = "2" * 32
    running_id = "3" * 32
    failed_id = "4" * 32
    other_id = "5" * 32
    field_bytes = tmp_path / "fake-field.npy"
    np.save(field_bytes, np.zeros((5, 6, 7), dtype="float32"))
    raw = field_bytes.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    make_engine_run(project_id, ok_id, status="SUCCEEDED", products={"field.npy": raw, "data~field.npy": raw})
    make_engine_run(project_id, paused_id, status="PAUSED", products={"data~field.npy": raw})
    make_engine_run(project_id, running_id, status="RUNNING", products={"field.npy": raw})
    make_engine_run(project_id, failed_id, status="FAILED", products={"field.npy": raw})
    make_engine_run(other, other_id, status="SUCCEEDED", products={"field.npy": raw})

    _stub_queue_status(
        monkeypatch,
        {
            ok_id: {"status": "SUCCEEDED", "command": "run", "products": {"field.npy": sha, "data~field.npy": sha}},
            paused_id: {"status": "PAUSED", "command": "run", "products": {"data~field.npy": sha}},
            running_id: {"status": "RUNNING", "command": "run", "products": {"field.npy": sha}},
            failed_id: {"status": "FAILED", "command": "run", "products": {"field.npy": sha}},
            other_id: {"status": "SUCCEEDED", "command": "run", "products": {"field.npy": sha}},
        },
        {(ok_id, "field.npy"): field_bytes},
    )

    page1 = client.get(f"/v1/projects/{project_id}/mesh-sources?limit=2", headers=headers)
    assert page1.status_code == 200, page1.text
    assert len(page1.json()["sources"]) == 2 and page1.json()["next_cursor"]
    page2 = client.get(
        f"/v1/projects/{project_id}/mesh-sources",
        headers=headers,
        params={"limit": 10, "cursor": page1.json()["next_cursor"]},
    )
    assert page2.status_code == 200 and page2.json()["next_cursor"] is None
    items = page1.json()["sources"] + page2.json()["sources"]
    ids = [s["id"] for s in items]
    assert ids[0] == source_asset
    assert f"engine:{ok_id}/field.npy" in ids
    assert f"engine:{ok_id}/data~field.npy" in ids
    assert f"engine:{paused_id}/data~field.npy" in ids
    assert ids.index(f"engine:{ok_id}/field.npy") < ids.index(f"engine:{ok_id}/data~field.npy")
    assert all(running_id not in i and failed_id not in i and other_id not in i for i in ids)
    ok_item = next(s for s in items if s["id"] == f"engine:{ok_id}/field.npy")
    assert ok_item["available"] is True and ok_item["diagnostic"] is False
    assert ok_item["geometry"]["frame"] == "native/test"
    assert ok_item["shape_zyx"] == [5, 6, 7]


def test_legacy_run_source_is_rejected_everywhere(client, headers, project_id):
    assert (
        client.get(
            f"/v1/projects/{project_id}/mesh-field-range", headers=headers, params={"source_id": "run:legacy"}
        ).status_code
        == 422
    )
    resp = client.put(
        f"/v1/projects/{project_id}/mesh-sources/geometry",
        headers=headers,
        json={"source_id": "run:legacy", "geometry": GEOMETRY},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "MESH_SOURCE_UNSUPPORTED"


def test_npy_bound_sidecar_loads_and_rejects_mismatch(client, headers, project_id):
    source, path = asset(project_id)
    sidecar = path.with_name(path.name + ".json")
    declared = {
        **GEOMETRY,
        "voxel_um": 9.6,
        "spacing_xyz": [32.0, 32.0, 32.0],
        "step": 1.192497988541921,
        "field_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    declared.pop("sheet_step")
    sidecar.write_text(json.dumps(declared))
    response = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers)
    found = next(s for s in response.json()["sources"] if s["id"] == source)
    assert found["geometry"]["spacing_xyz"] == [32.0, 32.0, 32.0]
    assert found["geometry"]["voxel_um"] == 9.6

    declared["field_sha256"] = "0" * 64
    sidecar.write_text(json.dumps(declared))
    mismatch = client.get(f"/v1/projects/{project_id}/mesh-field-range", headers=headers, params={"source_id": source})
    assert mismatch.status_code == 409
    assert mismatch.json()["error"]["code"] == "MESH_GEOMETRY_UNBOUND"


def test_stream_registration_is_metadata_only_managed_and_exposes_url(client, headers, project_id, monkeypatch):
    from studio_adapters import zarr_field

    from tests.unit.test_zarr_field import URL, bundle

    addresses = []

    def resolve(host, port, *, type):
        assert (host, port, type) == ("huggingface.co", 443, socket.SOCK_STREAM)
        addresses.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("18.1.2.3", 443))]

    _, transport, _, _, _ = bundle()
    with monkeypatch.context() as context, transport:
        context.setattr(socket, "getaddrinfo", resolve)
        descriptor = zarr_field.inspect_stream(URL, client=transport)
    assert addresses
    monkeypatch.setattr(zarr_field, "inspect_stream", lambda url: descriptor)
    response = client.post(
        f"/v1/projects/{project_id}/mesh-streams", headers=headers, json={"url": URL, "name": "Pinned streamed field"}
    )
    assert response.status_code == 201, response.text
    source = response.json()
    assert source["kind"] == "zarr" and source["geometry"] == descriptor["geometry"]
    assert source["url"] == descriptor["source"]["base_url"]
    with SessionLocal() as session:
        location = session.scalars(select(ResourceLocation).filter_by(revision_id=source["id"].split(":")[1])).one()
        assert Path(location.path).is_relative_to(managed_data_root(project_id))
        assert json.loads(Path(location.path).read_text()) == descriptor
    listed = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers).json()["sources"]
    found = next(s for s in listed if s["id"] == source["id"])
    assert found["url"] == descriptor["source"]["base_url"]


def test_viewer_can_list_but_not_register_or_declare_geometry(client, headers, project_id, monkeypatch):
    source, _ = asset(project_id)
    with SessionLocal() as session:
        session.add(Membership(project_id=project_id, subject="mesh-reader", role="viewer"))
        session.commit()
    monkeypatch.setattr(settings(), "dev_admin", False)
    reader = {"X-Studio-User": "mesh-reader"}
    assert client.get(f"/v1/projects/{project_id}/mesh-sources", headers=reader).status_code == 200
    assert (
        client.get(
            f"/v1/projects/{project_id}/mesh-field-range", headers=reader, params={"source_id": source}
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/v1/projects/{project_id}/mesh-streams",
            headers=reader,
            json={"url": "https://huggingface.co/datasets/owner/data"},
        ).status_code
        == 403
    )
    assert (
        client.put(
            f"/v1/projects/{project_id}/mesh-sources/geometry",
            headers=reader,
            json={"source_id": source, "geometry": GEOMETRY},
        ).status_code
        == 403
    )


def test_concurrent_geometry_declarations(client, headers, project_id):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    source, _ = asset(project_id)
    url = f"/v1/projects/{project_id}/mesh-sources"
    gate = Barrier(2, timeout=10)

    def submit(frame):
        gate.wait()
        body = {"source_id": source, "geometry": {**GEOMETRY, "frame": frame}}
        return client.put(url + "/geometry", headers=headers, json=body)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(submit, ["one", "two"]))
    assert sorted(r.status_code for r in responses) == [200, 409]
    winner = next(r.json()["geometry"] for r in responses if r.status_code == 200)
    listed = client.get(url, headers=headers).json()["sources"]
    assert next(s for s in listed if s["id"] == source)["geometry"] == winner


def test_bare_npy_geometry_is_declared_once_and_prefilled(client, headers, project_id):
    source, _ = asset(project_id)
    url = f"/v1/projects/{project_id}/mesh-sources/geometry"
    declared = {k: v for k, v in GEOMETRY.items() if k != "shape_zyx"}
    for extra in ({"shape_zyx": [2, 2, 2]}, {"shape_zyx": [5.0, 6, 7]}, {"extra": 2}):
        response = client.put(url, headers=headers, json={"source_id": source, "geometry": declared | extra})
        assert response.status_code == 422, response.text
        listed = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers).json()["sources"]
        assert next(s for s in listed if s["id"] == source)["geometry"] is None
    response = client.put(url, headers=headers, json={"source_id": source, "geometry": declared})
    assert response.status_code == 200, response.text
    assert response.json()["geometry"] == GEOMETRY
    assert client.put(url, headers=headers, json={"source_id": source, "geometry": declared}).status_code == 200
    changed = {**declared, "voxel_um": 2.0}
    response = client.put(url, headers=headers, json={"source_id": source, "geometry": changed})
    assert response.status_code == 409, response.text


def test_known_or_non_asset_geometry_is_not_declarable(client, headers, project_id, monkeypatch, tmp_path):
    source, _ = asset(project_id, geometry=GEOMETRY)
    url = f"/v1/projects/{project_id}/mesh-sources/geometry"
    other = {**GEOMETRY, "voxel_um": 3.0}
    assert client.put(url, headers=headers, json={"source_id": source, "geometry": other}).status_code == 409
    assert client.put(url, headers=headers, json={"source_id": "run:missing", "geometry": GEOMETRY}).status_code == 422
    run_id = "6" * 32
    raw = tmp_path / "f.npy"
    np.save(raw, np.zeros((5, 6, 7), dtype="float32"))
    data = raw.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    make_engine_run(
        project_id, run_id, status="SUCCEEDED", products={"field.npy": data}, monkeypatch=monkeypatch, tmp_path=tmp_path
    )
    _stub_queue_status(
        monkeypatch,
        {run_id: {"status": "SUCCEEDED", "command": "run", "products": {"field.npy": sha}}},
        {(run_id, "field.npy"): raw},
    )
    assert (
        client.put(
            url, headers=headers, json={"source_id": f"engine:{run_id}/field.npy", "geometry": GEOMETRY}
        ).status_code
        == 422
    )


def test_stage_inputs_stages_engine_product_and_enforces_isolation(client, headers, project_id, monkeypatch, tmp_path):
    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)
    other = client.post("/v1/projects", headers=headers, json={"name": "Other2", "slug": "other-stage"}).json()["id"]

    ok_id = "a" * 32
    running_id = "b" * 32
    other_id = "c" * 32
    payload = tmp_path / "mesh.obj"
    payload.write_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    raw = payload.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    make_engine_run(project_id, ok_id, status="SUCCEEDED", products={"mesh.obj": raw})
    make_engine_run(project_id, running_id, status="RUNNING", products={"mesh.obj": raw})
    make_engine_run(other, other_id, status="SUCCEEDED", products={"mesh.obj": raw})

    _stub_queue_status(
        monkeypatch,
        {
            ok_id: {"status": "SUCCEEDED", "command": "run", "products": {"mesh.obj": sha}},
            running_id: {"status": "RUNNING", "command": "run", "products": {"mesh.obj": sha}},
            other_id: {"status": "SUCCEEDED", "command": "run", "products": {"mesh.obj": sha}},
        },
        {(ok_id, "mesh.obj"): payload, (other_id, "mesh.obj"): payload},
    )

    work = tmp_path / "stage-work"
    work.mkdir(mode=0o700)
    with SessionLocal() as session:
        engine_service.stage_inputs(session, project_id, work, {"mesh.obj": f"engine:{ok_id}/mesh.obj"})
        assert (work / "mesh.obj").read_bytes() == raw

        for bad_ref, expected_status in (
            (f"engine:{'9' * 32}/mesh.obj", 404),
            (f"engine:{other_id}/mesh.obj", 404),
            (f"engine:{running_id}/mesh.obj", 422),
            (f"engine:{ok_id}/missing.obj", 422),
            (f"engine:{ok_id}/..bad.obj", 422),
        ):
            bad_work = tmp_path / f"bad-{uuid_key(bad_ref)}"
            bad_work.mkdir(mode=0o700)
            with pytest.raises(ApiError) as err:
                engine_service.stage_inputs(session, project_id, bad_work, {"mesh.obj": bad_ref})
            assert err.value.status_code == expected_status, (bad_ref, err.value)


def uuid_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def test_audit_event_composite_index_defined():
    from studio_api.models import AuditEvent

    index_cols = {tuple(col.name for col in idx.columns) for idx in AuditEvent.__table__.indexes}
    assert ("project_id", "action", "object_type", "object_id") in index_cols


def test_mesh_sources_constant_sql_query_count(client, headers, project_id):
    from sqlalchemy import event
    from studio_api.db import engine

    root = managed_data_root(project_id)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "batch-field.npy"
    np.save(path, np.indices((4, 4, 4))[2].astype("float32"))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size

    expected_ids: list[str] = []
    with SessionLocal() as session:
        for i in range(60):
            resource = Resource(
                project_id=project_id,
                name=f"Field {i:03d}",
                kind="field_array",
                status="AVAILABLE",
                created_by="dev",
            )
            session.add(resource)
            session.flush()
            # Add an older revision on every 5th resource to verify only latest revision is returned.
            if i % 5 == 0:
                old_rev = ResourceRevision(
                    resource_id=resource.id,
                    revision_no=1,
                    content_sha256=sha,
                    bytes=size,
                    scientific_meta={"inspection": {"kind": "npy", "shape": [4, 4, 4], "dtype": "float32"}},
                    created_by="dev",
                )
                session.add(old_rev)
                session.flush()
                session.add(
                    ResourceLocation(revision_id=old_rev.id, path=str(path), size=size, is_managed=True, read_only=True)
                )
                rev_no = 2
            else:
                rev_no = 1
            revision = ResourceRevision(
                resource_id=resource.id,
                revision_no=rev_no,
                content_sha256=sha,
                bytes=size,
                scientific_meta={
                    "resource_kind": "field_array",
                    "verification_scope": "FULL_FILE_SHA256",
                    "inspection": {"kind": "npy", "shape": [4, 4, 4], "dtype": "float32"},
                },
                created_by="dev",
            )
            session.add(revision)
            session.flush()
            session.add(
                ResourceLocation(revision_id=revision.id, path=str(path), size=size, is_managed=True, read_only=True)
            )
            expected_ids.append("asset:" + revision.id)
        session.commit()

    def count_queries(limit: int, cursor: str | None = None):
        queries: list[str] = []
        db_engine = engine()

        def before_cursor_execute(conn, cursor_obj, statement, parameters, context, executemany):
            queries.append(statement)

        event.listen(db_engine, "before_cursor_execute", before_cursor_execute)
        try:
            params = {"limit": limit}
            if cursor is not None:
                params["cursor"] = cursor
            resp = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers, params=params)
        finally:
            event.remove(db_engine, "before_cursor_execute", before_cursor_execute)
        assert resp.status_code == 200, resp.text
        return resp.json(), queries

    page_10, sql_10 = count_queries(10)
    page_50, sql_50 = count_queries(50)

    assert len(page_10["sources"]) == 10 and page_10["next_cursor"] is not None
    assert len(page_50["sources"]) == 50 and page_50["next_cursor"] is not None
    assert len(sql_50) <= 4, f"Expected <= 4 SQL queries for 50-asset page, got {len(sql_50)}: {sql_50}"
    assert len(sql_50) == len(sql_10), (
        f"Query count should be independent of limit: 10->{len(sql_10)}, 50->{len(sql_50)}"
    )

    page_rest, sql_rest = count_queries(50, cursor=page_50["next_cursor"])
    assert len(page_rest["sources"]) == 10
    assert page_rest["next_cursor"] is None
    assert len(sql_rest) <= 5
    returned_ids = [s["id"] for s in page_50["sources"] + page_rest["sources"]]
    assert returned_ids == sorted(expected_ids)


def test_mesh_sources_engine_keyset_pagination_scan_count_and_fallback(
    client, headers, project_id, monkeypatch, tmp_path
):
    import base64

    monkeypatch.setattr(settings(), "data_root", tmp_path)
    monkeypatch.setattr(settings(), "engine_sha256", "a" * 64)
    (tmp_path / "engine").mkdir(mode=0o700, exist_ok=True)

    field_file = tmp_path / "eng-field.npy"
    np.save(field_file, np.zeros((5, 6, 7), dtype="float32"))
    raw = field_file.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    mapping: dict[str, dict] = {}
    run_ids: list[str] = []
    # Create 65 completed runs (with run #49 having 2 field products to exercise mid-run boundary) plus 2 non-eligible.
    for idx in range(65):
        run_id = f"{idx:032x}"
        run_ids.append(run_id)
        prods = {"field.npy": raw, "data~field.npy": raw} if idx == 49 else {"field.npy": raw}
        make_engine_run(project_id, run_id, status="SUCCEEDED", products=prods)
        mapping[run_id] = {
            "status": "SUCCEEDED",
            "command": "run",
            "products": {name: sha for name in prods},
        }
    running_id = f"{999:032x}"
    failed_id = f"{998:032x}"
    make_engine_run(project_id, running_id, status="RUNNING", products={"field.npy": raw})
    make_engine_run(project_id, failed_id, status="FAILED", products={"field.npy": raw})
    mapping[running_id] = {"status": "RUNNING", "command": "run", "products": {"field.npy": sha}}
    mapping[failed_id] = {"status": "FAILED", "command": "run", "products": {"field.npy": sha}}

    calls_per_page: list[list[str]] = []

    class CountingQueue:
        def status(self, folder: Path):
            calls_per_page[-1].append(folder.name)
            return mapping[folder.name]

    monkeypatch.setattr(engine_service, "queue", lambda: CountingQueue())

    # Page 1: limit=50 -> returns runs 0..49 (49th run emits field.npy, and its data~field.npy proves more=True).
    calls_per_page.append([])
    p1 = client.get(f"/v1/projects/{project_id}/mesh-sources", headers=headers, params={"limit": 50})
    assert p1.status_code == 200, p1.text
    d1 = p1.json()
    assert len(d1["sources"]) == 50
    assert d1["next_cursor"] is not None
    # Each inspected run in page 1 was checked at most once (no second call in resolve_source).
    assert len(calls_per_page[0]) == len(set(calls_per_page[0]))
    assert len(calls_per_page[0]) == 50

    # Page 2: limit=50 -> starts at run #49's remaining product (data~field.npy), then runs 50..64.
    calls_per_page.append([])
    p2 = client.get(
        f"/v1/projects/{project_id}/mesh-sources",
        headers=headers,
        params={"limit": 50, "cursor": d1["next_cursor"]},
    )
    assert p2.status_code == 200, p2.text
    d2 = p2.json()
    assert len(d2["sources"]) == 16  # 1 remaining product from run #49 + 15 runs (50..64)
    assert d2["next_cursor"] is None
    assert len(calls_per_page[1]) == len(set(calls_per_page[1]))
    # None of runs 0..48 from page 1 were re-scanned on page 2.
    earlier_completed_runs = set(run_ids[:49])
    assert earlier_completed_runs.isdisjoint(calls_per_page[1])

    all_ids = [s["id"] for s in d1["sources"] + d2["sources"]]
    assert len(all_ids) == 66
    assert len(set(all_ids)) == 66
    assert all_ids[49] == f"engine:{run_ids[49]}/field.npy"
    assert all_ids[50] == f"engine:{run_ids[49]}/data~field.npy"

    # Invalid / legacy cursors fall back safely to the first page.
    for bad_cursor in (
        "not-valid-base64!!!",
        base64.urlsafe_b64encode(b"50").decode(),
        base64.urlsafe_b64encode(b"{}").decode(),
        base64.urlsafe_b64encode(b'{"p":"unknown","k":"abc"}').decode(),
        base64.urlsafe_b64encode(b'{"p":"asset","k":"abc\\u0000def"}').decode(),
        base64.urlsafe_b64encode(b'{"p":"engine","k":"0","prod":"a\\u0000.npy"}').decode(),
        base64.urlsafe_b64encode(('{"p":"asset","k":"' + "a" * 300 + '"}').encode()).decode(),
        base64.urlsafe_b64encode(('{"p":"engine","k":"0","prod":"' + "a" * 300 + '"}').encode()).decode(),
        "A" * 2048,
    ):
        calls_per_page.append([])
        resp = client.get(
            f"/v1/projects/{project_id}/mesh-sources",
            headers=headers,
            params={"limit": 5, "cursor": bad_cursor},
        )
        assert resp.status_code == 200
        assert [s["id"] for s in resp.json()["sources"]] == all_ids[:5]
