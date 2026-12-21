"""Coverage queries and execution use declared domains, never point extrema."""

import json
import sqlite3

import pytest
from studio_api.settings import settings
from studio_scheduler.main import process_imports


def registered(client, headers, project_id, path, kind):
    response = client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={"name": path.name, "kind_hint": kind, "mode": "register", "source_path": str(path)},
    )
    assert response.status_code == 202, response.text
    process_imports(settings())
    job = client.get(f"/v1/projects/{project_id}/imports/{response.json()['id']}", headers=headers).json()
    assert job["state"] == "COMPLETED", job
    return client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()[
        "latest_revision"
    ]["id"]


def lasagna(client, headers, project_id, source, boxes, **extra):
    from studio_science.geometry import ct_frame

    identity = ct_frame(str(source), {})
    groups = {}
    for name in ("grad_mag", "nx", "ny", "cos"):
        array = settings().import_root_paths[-1] / "channels" / name / "2"
        array.mkdir(parents=True, exist_ok=True)
        (array / ".zarray").write_text(
            json.dumps(
                {
                    "zarr_format": 2,
                    "shape": [25, 30, 35],
                    "chunks": [25, 30, 35],
                    "dtype": "|u1",
                    "compressor": None,
                    "fill_value": 0,
                    "order": "C",
                    "filters": None,
                }
            )
        )
        groups[name] = {"zarr": str(array), "scaledown": 2, "channels": [name]}
    path = settings().import_root_paths[-1] / f"input-{len(list(settings().import_root_paths[-1].iterdir()))}.json"
    path.write_text(
        json.dumps(
            {
                "version": 2,
                "base_shape_zyx": [100, 120, 140],
                "ct_source": identity,
                "crops": boxes,
                "source_to_base": 1,
                "grad_mag_encode_scale": 1000.0,
                "grad_mag_factor": 1.0,
                "groups": groups,
                **extra,
            }
        )
    )
    return registered(client, headers, project_id, path, "receipt")


def afv(client, headers, project_id, source, coverage=None):
    path = settings().import_root_paths[-1] / "fibres.afv"
    header = {
        "complete": True,
        "root": {
            "coordinate_order": "XYZ",
            "coordinate_units": "voxel",
            "coordinate_base_shape_zyx": [100, 120, 140],
            "vc_open_data_source_coordinate_level": 0,
            "source": str(source),
        },
        "frame": {
            "source": {
                "source": str(source),
                "level": 0,
                "shape": [100, 120, 140],
                "origin_xyz": [0, 0, 0],
                "spacing_xyz": [9, 9, 9],
            },
            "coordinate_order": "XYZ",
            "units": "selected-source voxels",
            "level": 0,
            "origin_xyz_um": [0, 0, 0],
            "spacing_xyz_um": [9, 9, 9],
        },
    }
    if coverage is not None:
        header["coverage"] = {"coordinate_frame": "selected-source", "boxes_zyx": coverage}
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        db.executemany("INSERT INTO metadata VALUES (?,?)", [(k, json.dumps(v)) for k, v in header.items()])
    return registered(client, headers, project_id, path, "fibres_afv")


def query(client, headers, project_id, inputs, parameters=None):
    response = client.post(
        f"/v1/projects/{project_id}/input-coverage",
        headers=headers,
        json={"input_revisions": inputs, "parameters": parameters or {}},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_lasagna_crops_are_not_replaced_by_their_outer_box(client, headers, project_id, ct):
    path, revision = ct
    custom = lasagna(client, headers, project_id, path, [[10, 20, 30, 40, 50, 20], [80, 20, 30, 20, 50, 20]])
    result = query(client, headers, project_id, {"source": revision, "lasagna_input": custom})
    assert result["status"] == "known"
    assert result["regions"] == [[30, 50, 20, 70, 10, 50], [30, 50, 20, 70, 80, 100]]
    assert result["inputs"][0]["parameter"] == "lasagna_input"
    assert result["inputs"][0]["regions"] == [[30, 50, 20, 70, 10, 50], [30, 50, 20, 70, 80, 100]]
    assert "ct_source" not in result  # Viewer queries must not disclose server storage paths.


@pytest.mark.parametrize(
    "roi,allowed",
    [
        ([30, 50, 20, 70, 10, 50], True),
        ([30, 50, 20, 70, 10, 100], False),
        (None, False),
        ([0, 100, 0, 120, 0, 140], False),
    ],
)
def test_plan_enforces_coverage_even_without_ui(client, headers, project_id, ct, roi, allowed):
    path, revision = ct
    custom = lasagna(client, headers, project_id, path, [[10, 20, 30, 40, 50, 20], [80, 20, 30, 20, 50, 20]])
    parameters = {"roi": roi} if roi is not None else {}
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={
            "recipe_id": "ct.run.lasagna.qual-v2.native",
            "parameters": parameters,
            "input_revisions": {"source": revision, "lasagna_input": custom},
        },
    )
    assert response.status_code == 201, response.text
    errors = response.json()["preflight"]["errors"]
    assert ("ROI_OUTSIDE_COVERAGE" not in {e["code"] for e in errors}) is allowed
    if not allowed:
        assert response.json()["state"] == "INVALID"
        assert response.json()["preview"] is None


def test_sparse_fibres_without_acquisition_domain_are_unknown(client, headers, project_id, ct):
    path, revision = ct
    fibres = afv(client, headers, project_id, path)
    result = query(client, headers, project_id, {"source": revision, "fibres": fibres})
    assert result["status"] == "unknown"
    assert result["regions"] == []
    assert result["errors"][0]["code"] == "COVERAGE_UNKNOWN"
    assert "regions" not in result["inputs"][0]


def test_multiple_inputs_intersect_and_empty_intersection_blocks(client, headers, project_id, ct):
    path, revision = ct
    fibres = afv(client, headers, project_id, path, [[40, 80, 0, 120, 0, 140]])
    custom = lasagna(client, headers, project_id, path, [[10, 20, 30, 40, 50, 20]])
    result = query(client, headers, project_id, {"source": revision, "fibres": fibres, "lasagna_input": custom})
    assert result["regions"] == [[40, 50, 20, 70, 10, 50]]
    assert {item["parameter"]: item["regions"] for item in result["inputs"]} == {
        "fibres": [[40, 80, 0, 120, 0, 140]],
        "lasagna_input": [[30, 50, 20, 70, 10, 50]],
    }
    other = lasagna(client, headers, project_id, path, [[10, 20, 0, 40, 50, 20]])
    result = query(client, headers, project_id, {"source": revision, "fibres": fibres, "lasagna_input": other})
    assert result["status"] == "incompatible"
    assert result["errors"][0]["code"] == "COVERAGE_EMPTY"
    assert {item["parameter"]: item["regions"] for item in result["inputs"]} == {
        "fibres": [[40, 80, 0, 120, 0, 140]],
        "lasagna_input": [[0, 20, 20, 70, 10, 50]],
    }


def test_known_empty_fibre_domain_is_distinct_from_unavailable(client, headers, project_id, ct):
    path, revision = ct
    fibres = afv(client, headers, project_id, path, [])
    result = query(client, headers, project_id, {"source": revision, "fibres": fibres})
    assert result["status"] == "incompatible"
    assert result["inputs"][0]["regions"] == []


@pytest.mark.parametrize("invalid", ["lasagna_input", "fibres"])
def test_invalid_input_does_not_hide_the_other_valid_layer(client, headers, project_id, ct, invalid):
    path, revision = ct
    fibres = afv(client, headers, project_id, path, None if invalid == "fibres" else [[40, 80, 0, 120, 0, 140]])
    custom = lasagna(
        client,
        headers,
        project_id,
        path,
        [[10, 20, 30, 40, 50, 20]],
        **({"ct_source": None} if invalid == "lasagna_input" else {}),
    )
    result = query(client, headers, project_id, {"source": revision, "fibres": fibres, "lasagna_input": custom})
    assert result["status"] == "unknown"
    assert result["regions"] == []  # A partial overlay must never authorize an ROI.
    inputs = {item["parameter"]: item for item in result["inputs"]}
    valid = "fibres" if invalid == "lasagna_input" else "lasagna_input"
    assert inputs[valid]["regions"] == ([[40, 80, 0, 120, 0, 140]] if valid == "fibres" else [[30, 50, 20, 70, 10, 50]])
    assert "regions" not in inputs[invalid]
    assert result["errors"][0]["field_path"] == invalid


@pytest.mark.parametrize(
    "extra",
    [
        {"ct_source": "/different/ct.zarr"},
        {"base_shape_zyx": [20, 50, 40]},
        {"world_origin_xyz_um": [1, 0, 0]},
        {"world_spacing_xyz_um": [1, 1, 1]},
        {"crops": [[True, 0, 0, 10, 10, 10]]},
        {"crops": [[0, 0, 0, -1, 10, 10]]},
        {"crops": [[0, 0, 0, 1000, 10, 10]]},
        {"ct_source": None},
        {"mask": "mask.npy"},
    ],
)
def test_unbound_malformed_or_unsupported_geometry_is_not_coverage(client, headers, project_id, ct, extra):
    path, revision = ct
    custom = lasagna(client, headers, project_id, path, [[10, 20, 30, 40, 50, 20]], **extra)
    result = query(client, headers, project_id, {"source": revision, "lasagna_input": custom})
    assert result["status"] in {"unknown", "incompatible"}
    assert result["regions"] == []
    assert result["errors"]
    assert all("regions" not in item for item in result["inputs"])


def test_field_reports_intrinsic_bounds_without_claiming_ct_binding(client, headers, project_id):
    import numpy as np

    path = settings().import_root_paths[-1] / "field.npy"
    np.save(path, np.zeros((4, 5, 6), dtype="<f4"))
    field = registered(client, headers, project_id, path, "field_array")
    result = query(client, headers, project_id, {"field": field})
    assert result["status"] == "intrinsic"
    assert result["shape_zyx"] == [4, 5, 6]
    assert result["regions"] == [[0, 4, 0, 5, 0, 6]]
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={
            "recipe_id": "prepared.field.surfaces",
            "parameters": {"spacing_xyz": [1, 1, 1], "roi": [0, 2, 0, 2, 0, 2]},
            "input_revisions": {"field": field},
        },
    )
    assert response.json()["state"] == "INVALID"


@pytest.mark.parametrize("section", ["parameters", "input_revisions"])
def test_unknown_coverage_key(client, headers, project_id, section):
    response = client.post(
        f"/v1/projects/{project_id}/input-coverage", headers=headers, json={section: {"extra": "unused"}}
    )
    assert response.status_code == 422, response.text
    assert f"{section}.extra" in response.text


def test_coverage_query_does_not_accept_another_projects_revision(client, headers, project_id, ct):
    _, revision = ct
    other = client.post("/v1/projects", headers=headers, json={"name": "Other", "slug": "other"}).json()
    response = client.post(
        f"/v1/projects/{other['id']}/input-coverage", headers=headers, json={"input_revisions": {"source": revision}}
    )
    assert response.status_code == 403


def test_public_ct_uses_the_shared_catalog_not_client_geometry(client, headers, project_id, monkeypatch):
    from studio_api.services import coverage

    source = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr"
    from studio_contracts.digests import digest
    from studio_science.geometry import runtime_identity

    array = {"zarr_format": 2, "shape": [100, 120, 140]}
    identity = {
        "source": source,
        "level": 0,
        "shape": [100, 120, 140],
        "spacing_xyz": [8.64] * 3,
        "origin_xyz": [0.0] * 3,
        "metadata_sha256": digest([{}, array]),
        "backend": "sprezzatura-zarr-v2",
        "native_runtime": runtime_identity(),
    }
    manifest = settings().import_root_paths[-1] / "public.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 2,
                "base_shape_zyx": [100, 120, 140],
                "ct_source": identity,
                "crops": [[10, 20, 30, 40, 50, 20]],
            }
        )
    )
    custom = registered(client, headers, project_id, manifest, "receipt")

    def remote(url, minute):
        assert url != coverage.PUBLIC_ROOT + "metadata.json", (
            "Do not refetch the enormous global catalog on ROI queries"
        )
        assert url.startswith(source + "/")
        return array if url.endswith("0/.zarray") else {}

    from studio_science import geometry  # CT metadata is fetched by the science service

    monkeypatch.setattr(geometry, "_remote_json", remote)
    result = query(
        client,
        headers,
        project_id,
        {"lasagna_input": custom},
        {
            "scroll": "PHerc0175A",
            "scan": "20250521115057",
            "voxel_um": 8.64,
            "shape_zyx": [1, 1, 1],
            "coverage": [[0, 1, 0, 1, 0, 1]],
        },
    )
    assert result["status"] == "known", result
    assert result["regions"] == [[30, 50, 20, 70, 10, 50]]


def test_old_ready_plan_is_rechecked_at_run_creation(client, headers, project_id, ct):
    from studio_api.db import SessionLocal
    from studio_api.models import Plan

    path, revision = ct
    custom = lasagna(client, headers, project_id, path, [[10, 20, 30, 40, 50, 20]])
    parameters = {"roi": [0, 100, 0, 120, 0, 140], "until": "field"}
    body = {
        "recipe_id": "ct.run.lasagna.qual-v2.native",
        "parameters": parameters,
        "input_revisions": {"source": revision, "lasagna_input": custom},
    }
    plan = client.post(f"/v1/projects/{project_id}/plans", headers=headers, json=body).json()
    with SessionLocal() as session:
        record = session.get(Plan, plan["id"])
        record.state = "READY"  # Simulate a plan saved before coverage enforcement existed.
        session.commit()
    response = client.post(
        f"/v1/projects/{project_id}/runs", headers=headers, json={**body, "plan_id": plan["id"], "name": "bypass"}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "PLAN_COVERAGE_CHANGED"


def test_union_containment_accepts_adjacent_boxes_but_not_a_hole():
    from studio_api.services.coverage import contains_roi

    assert contains_roi([[0, 10, 0, 10, 0, 5], [0, 10, 0, 10, 5, 10]], [0, 10, 0, 10, 0, 10])
    assert not contains_roi([[0, 10, 0, 10, 0, 4], [0, 10, 0, 10, 5, 10]], [0, 10, 0, 10, 0, 10])
    assert not contains_roi([[0, 10, 0, 10, 0, 10]], [False, 10, 0, 10, 0, 10])


def test_conflicting_afv_root_is_not_accepted_as_a_bound_acquisition(client, headers, project_id, ct):
    path, revision = ct
    fibres = afv(client, headers, project_id, path, [[40, 80, 0, 120, 0, 140]])
    with sqlite3.connect(settings().import_root_paths[-1] / "fibres.afv") as db:
        root = json.loads(db.execute("SELECT value FROM metadata WHERE key='root'").fetchone()[0])
        root["source"] = "/different/ct.zarr"
        db.execute("UPDATE metadata SET value=? WHERE key='root'", (json.dumps(root),))
    fibres = registered(client, headers, project_id, settings().import_root_paths[-1] / "fibres.afv", "fibres_afv")
    result = query(client, headers, project_id, {"source": revision, "fibres": fibres})
    assert result["status"] == "unknown"
    assert result["regions"] == []


@pytest.mark.parametrize("name", ["mask", "validity"])
def test_real_lasagna_mask_groups_are_not_treated_as_complete_boxes(client, headers, project_id, ct, name):
    path, revision = ct
    custom = lasagna(
        client,
        headers,
        project_id,
        path,
        [[10, 20, 30, 40, 50, 20]],
        groups={name: {"zarr": "mask.ome.zarr/0", "channels": [name], "scaledown": 0}},
    )
    result = query(client, headers, project_id, {"source": revision, "lasagna_input": custom})
    assert result["status"] == "unknown"
    assert result["regions"] == []


@pytest.mark.parametrize(
    "key,value",
    [("x" * (8 << 20), "0"), ("é" * (600 << 10), "0"), ("extra", json.dumps("é" * (600 << 10), ensure_ascii=False))],
    ids=["huge-key", "utf8-key", "utf8-value"],
)
def test_afv_metadata_budget_counts_key_and_value_bytes(client, headers, project_id, ct, key, value):
    path, revision = ct
    fibres = afv(client, headers, project_id, path, [[40, 80, 0, 120, 0, 140]])
    with sqlite3.connect(settings().import_root_paths[-1] / "fibres.afv") as db:
        db.execute("INSERT INTO metadata VALUES (?,?)", (key, value))
    fibres = registered(client, headers, project_id, settings().import_root_paths[-1] / "fibres.afv", "fibres_afv")
    result = query(client, headers, project_id, {"source": revision, "fibres": fibres})
    assert result["status"] == "unknown"
    assert result["regions"] == []


def test_unrepresentable_physical_number_returns_unknown_not_http_500(client, headers, project_id, ct):
    path, revision = ct
    custom = lasagna(client, headers, project_id, path, [[10, 20, 30, 40, 50, 20]], world_origin_xyz_um=[10**400, 0, 0])
    result = query(client, headers, project_id, {"source": revision, "lasagna_input": custom})
    assert result["status"] == "unknown"
    assert result["regions"] == []


def test_accepted_lasagna_binding_opens_in_engine(client, headers, project_id, ct):
    from studio_api.db import SessionLocal
    from studio_api.services.resources import resolve_revision_path
    from studio_science.geometry import ct_frame

    source, revision = ct
    custom = lasagna(client, headers, project_id, source, [[10, 20, 30, 40, 50, 20]])
    result = query(client, headers, project_id, {"source": revision, "lasagna_input": custom})
    assert result["status"] == "known"
    with SessionLocal() as session:
        manifest = resolve_revision_path(session, project_id, custom)
    bound = json.loads(manifest.read_bytes())
    assert bound["ct_source"] == ct_frame(str(source), {})
    assert set(bound["groups"]) == {"cos", "grad_mag", "nx", "ny"}
    for group in bound["groups"].values():
        assert inspect_array(group["zarr"]) == [25, 30, 35]


def inspect_array(path):
    import os
    import subprocess

    result = subprocess.check_output([os.environ["STUDIO_TEST_ENGINE"], "inspect", "--source", str(path)], timeout=15)
    return json.loads(result)["shape"]


def test_reader_identity_required_for_lasagna(client, headers, project_id, ct):
    import hashlib
    import os
    from pathlib import Path

    from studio_science import geometry

    source, _ = ct
    expected = geometry.ct_frame(str(source), {})
    assert expected["shape"] == inspect_array(source)
    assert expected["native_runtime"] == {
        "binary_sha256": hashlib.sha256(Path(os.environ["STUDIO_TEST_ENGINE"]).read_bytes()).hexdigest()
    }
    for key in ("backend", "native_runtime"):
        missing = dict(expected)
        missing.pop(key)
        stale = "stale" if key == "backend" else {**expected[key], "binary_sha256": "0" * 64}
        for changed in (missing, {**expected, key: stale}):
            manifest = settings().import_root_paths[-1] / f"invalid-{key}.json"
            manifest.write_text(json.dumps({"version": 2, "ct_source": changed}))
            with pytest.raises(ValueError, match="Volume.identity"):
                geometry.lasagna_boxes(str(manifest), expected)


def test_ct_frame_requires_engine_digest(ct, monkeypatch):

    from studio_science import geometry

    source, _ = ct
    monkeypatch.delenv("STUDIO_ENGINE_SHA256", raising=False)
    with pytest.raises(ValueError, match="native CT reader"):
        geometry.ct_frame(str(source), {})
