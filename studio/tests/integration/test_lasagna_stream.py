"""URL imports preserve metadata and use remote channel references, not TAR downloads."""

import json
from pathlib import Path

import httpx
import pytest
from studio_api.settings import settings
from studio_scheduler.main import process_imports

ROOT = "https://huggingface.co/buckets/SharpMeow/lasagna-fields/resolve/example/"


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setattr("studio_api.storage._public_host", lambda host: host == "huggingface.co")
    manifest = {
        "version": 2,
        "source_to_base": 1.0,
        "grad_mag_encode_scale": 1000.0,
        "grad_mag_factor": 1.0,
        "base_shape_zyx": [100, 120, 140],
        "crops": [[0, 0, 0, 140, 120, 50], [0, 0, 50, 140, 120, 50]],
        "groups": {
            name: {
                "zarr": f"{name}.ome.zarr/{1 if name == 'cos' else 2}",
                "scaledown": 1 if name == "cos" else 2,
                "channels": [name],
            }
            for name in ("cos", "grad_mag", "nx", "ny")
        },
        "provenance": "inference.json",
    }
    requests = []
    controls = {"array": {}, "attrs": None, "redirect": None}

    def handle(request):
        url = str(request.url)
        requests.append(url)
        if url == ROOT + "input.lasagna.json":
            if controls["redirect"]:
                return httpx.Response(302, headers={"Location": controls["redirect"]})
            return httpx.Response(200, json=manifest)
        if url == ROOT + "inference.json":
            return httpx.Response(200, json={"status": "completed", "repository": {"dirty": True}})
        if url.endswith("/.zattrs"):
            if controls["attrs"] is not None:
                return httpx.Response(200, json=controls["attrs"])
            return httpx.Response(404)
        if url.endswith("/.zarray"):
            shape = [50, 60, 70] if "/cos." in url else [25, 30, 35]
            return httpx.Response(
                200,
                json={
                    "zarr_format": 2,
                    "shape": shape,
                    "chunks": [8, 8, 8],
                    "dtype": "|u1",
                    "compressor": None,
                    "fill_value": 0,
                    "filters": None,
                    "order": "C",
                    **controls["array"],
                },
            )
        raise AssertionError("Import must fetch only metadata: " + url)

    transport = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(httpx, "stream", transport.stream)
    yield manifest, requests, controls
    transport.close()


def create(client, headers, project_id, revision, **extra):
    return client.post(
        f"/v1/projects/{project_id}/imports",
        headers=headers,
        json={
            "name": "Streamed Lasagna",
            "mode": "lasagna_stream",
            "source_url": ROOT + "input.lasagna.json",
            "stream_ct_revision_id": revision,
            "confirm_ct_binding": True,
            **extra,
        },
    )


def finish(client, headers, project_id, response):
    assert response.status_code == 202, response.text
    process_imports(settings())
    return client.get(f"/v1/projects/{project_id}/imports/{response.json()['id']}", headers=headers).json()


def test_stream_import_materializes_only_metadata_and_binds_selected_ct(client, headers, project_id, ct, remote):
    source, revision = ct
    original, requests, _ = remote
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    assert job["state"] == "COMPLETED", job
    detail = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()
    assert detail["kind"] == "receipt"
    assert detail["component_kind"] == "lasagna"
    resource = detail["latest_revision"]
    inspection = resource["scientific_metadata"]["inspection"]
    assert inspection["streaming_lasagna"] is True
    assert inspection["source_url"] == ROOT + "input.lasagna.json"
    assert inspection["ct_binding"] == "USER_CONFIRMED"
    managed = Path(resource["locations"][0]["path"]) / "stream.lasagna.json"
    manifest = json.loads(managed.read_bytes())
    assert manifest["ct_source"]["source"] == str(source)
    assert manifest["ct_source"]["spacing_xyz"] == [9.0, 9.0, 9.0]
    assert manifest["groups"]["cos"]["scaledown"] == 1
    assert manifest["groups"]["nx"]["scaledown"] == 2
    assert manifest["groups"]["nx"]["zarr"] == ROOT + "nx.ome.zarr/2"
    assert json.loads((managed.parent / "original.lasagna.json").read_bytes()) == original
    assert Path(manifest["provenance"]).is_file()
    assert resource["bytes"] < 65536
    assert requests and all(url.endswith((".json", ".zattrs", ".zarray")) for url in requests)
    coverage = client.post(
        f"/v1/projects/{project_id}/input-coverage",
        headers=headers,
        json={"input_revisions": {"source": revision, "lasagna_input": resource["id"]}},
    ).json()
    assert coverage["status"] == "known", coverage
    assert coverage["regions"] == [[0, 100, 0, 120, 0, 140]]


def test_missing_producer_identity_requires_user_confirmation(client, headers, project_id, ct, remote):
    _, revision = ct
    job = finish(client, headers, project_id, create(client, headers, project_id, revision, confirm_ct_binding=False))
    assert job["state"] == "FAILED"
    assert "confirm" in job["error"].lower()


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/a.json",
        "https://huggingface.co.evil.test/a.json",
        ROOT + "../input.lasagna.json",
        ROOT + "input.lasagna.json?token=secret",
        "file:///etc/passwd",
    ],
)
def test_stream_import_rejects_unsafe_source_urls(client, headers, project_id, ct, url):
    _, revision = ct
    response = create(client, headers, project_id, revision, source_url=url)
    assert response.status_code in (403, 422), response.text


@pytest.mark.parametrize("change", ["missing-channel", "escaped-channel", "mask", "conflicting-source", "bad-level"])
def test_invalid_streams_do_not_become_available(client, headers, project_id, ct, remote, change):
    _, revision = ct
    manifest, _, _ = remote
    if change == "missing-channel":
        del manifest["groups"]["ny"]
    elif change == "escaped-channel":
        manifest["groups"]["ny"]["zarr"] = "https://127.0.0.1/private/0"
    elif change == "mask":
        manifest["groups"]["validity"] = {}
    elif change == "conflicting-source":
        manifest["ct_source"] = {"source": "/wrong/ct"}
    elif change == "bad-level":
        manifest["groups"]["nx"]["scaledown"] = True
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    assert job["state"] == "FAILED", job


def test_merge_coverage_does_not_bridge_a_gap():
    from studio_api.services.coverage import merge_regions

    assert merge_regions([[0, 10, 0, 20, 0, 20], [10, 20, 0, 20, 0, 20]]) == [[0, 20, 0, 20, 0, 20]]
    assert merge_regions([[0, 10, 0, 20, 0, 20], [11, 20, 0, 20, 0, 20]]) == [
        [0, 10, 0, 20, 0, 20],
        [11, 20, 0, 20, 0, 20],
    ]


@pytest.mark.parametrize(
    "ready,budget,error",
    [(False, 2.0, "VC_READER_REQUIRED"), (True, 0.125, "STREAM_CACHE_TOO_SMALL"), (True, 2.0, None)],
)
def test_streaming_plans_require_native_reader_and_bounded_cache(
    client, headers, project_id, ct, remote, monkeypatch, ready, budget, error
):
    from studio_api.services import capabilities

    monkeypatch.setattr(capabilities, "vc_reader_ready", lambda python: ready, raising=False)
    _, revision = ct
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    assert job["state"] == "COMPLETED", job
    custom = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()[
        "latest_revision"
    ]["id"]
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        headers=headers,
        json={
            "recipe_id": "ct.run.lasagna.qual-v2.native",
            "input_revisions": {"source": revision, "lasagna_input": custom},
            "parameters": {"cache_gib": budget, "until": "field"},
        },
    )
    assert response.status_code == 201, response.text
    plan = response.json()
    if error:
        assert error in {e["code"] for e in plan["preflight"]["errors"]}, plan
        assert plan["state"] == "INVALID"
    else:
        assert plan["state"] == "READY", plan["preflight"]
        argv = plan["preview"]["argv"]
        assert argv[argv.index("--cache") + 1] == str(settings().data_root / "cache" / "lasagna-stream")


def test_stream_archival_metadata_is_reverified_only_on_request(client, headers, project_id, ct, remote):
    _, revision = ct
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    detail = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()[
        "latest_revision"
    ]
    (Path(detail["locations"][0]["path"]) / "original.lasagna.json").write_text("{}")
    response = client.post(
        f"/v1/projects/{project_id}/input-coverage",
        headers=headers,
        json={"input_revisions": {"source": revision, "lasagna_input": detail["id"]}},
    )
    assert response.status_code == 200 and response.json()["status"] == "known", response.text
    checked = client.post(f"/v1/projects/{project_id}/revisions/{detail['id']}/verify", headers=headers)
    assert checked.json()["status"] == "MISMATCH"


def test_stream_descriptor_is_checked_without_hashing(client, headers, project_id, ct, remote, monkeypatch):
    from studio_api.services import resources

    _, revision = ct
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    detail = client.get(f"/v1/projects/{project_id}/resources/{job['resource_id']}", headers=headers).json()[
        "latest_revision"
    ]

    def unexpected_hash(*args, **kwargs):
        raise AssertionError("stream resolution must not recalculate hashes")

    monkeypatch.setattr(resources, "_tree_digest", unexpected_hash)
    monkeypatch.setattr(resources, "payload_sha", unexpected_hash)
    request = {"input_revisions": {"source": revision, "lasagna_input": detail["id"]}}
    response = client.post(f"/v1/projects/{project_id}/input-coverage", headers=headers, json=request)
    assert response.status_code == 200 and response.json()["status"] == "known", response.text
    descriptor = Path(detail["locations"][0]["path"]) / "stream.lasagna.json"
    payload = json.loads(descriptor.read_text())
    payload["groups"]["cos"]["zarr"] = "http://127.0.0.1/private"
    descriptor.write_text(json.dumps(payload))
    response = client.post(f"/v1/projects/{project_id}/input-coverage", headers=headers, json=request)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "REGISTERED_METADATA_CHANGED"


@pytest.mark.parametrize("change", ["calibration", "codec", "chunks", "ome"])
def test_unusable_or_unsafe_channel_metadata_is_rejected_at_import(client, headers, project_id, ct, remote, change):
    _, revision = ct
    manifest, _, controls = remote
    if change == "calibration":
        manifest["grad_mag_encode_scale"] = 0
    elif change == "codec":
        controls["array"]["compressor"] = {"id": "pickle"}
    elif change == "chunks":
        controls["array"]["chunks"] = [1000000, 1000000, 1000000]
    else:
        controls["attrs"] = {"multiscales": [{"axes": ["x", "y", "z"], "datasets": []}]}
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    assert job["state"] == "FAILED", job


def test_redirect_to_private_host_is_rejected_before_request(client, headers, project_id, ct, remote):
    _, revision = ct
    _, requests, controls = remote
    controls["redirect"] = "http://127.0.0.1/private"
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    assert job["state"] == "FAILED"
    assert requests == [ROOT + "input.lasagna.json"]


@pytest.mark.parametrize(
    "array",
    [
        {"order": "Q"},
        {"dimension_separator": "../../"},
        {"compressor": {"id": "gzip", "level": "invalid"}},
        {"compressor": {"id": "gzip", "level": 1}},
        {"compressor": {"id": "blosc", "cname": "unknown"}},
        {"compressor": {"id": "blosc", "clevel": "invalid"}},
        {"compressor": {"id": "blosc", "shuffle": 9}},
        {"compressor": {"id": "blosc", "blocksize": -1}},
        {"compressor": {"id": "blosc", "unexpected": True}},
    ],
)
def test_invalid_layout_and_unbounded_codecs_never_become_available(client, headers, project_id, ct, remote, array):
    _, revision = ct
    _, _, controls = remote
    controls["array"].update(array)
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    assert job["state"] == "FAILED", job


def test_valid_blosc_configuration_remains_importable(client, headers, project_id, ct, remote):
    _, revision = ct
    _, _, controls = remote
    controls["array"]["compressor"] = {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 1, "blocksize": 0}
    job = finish(client, headers, project_id, create(client, headers, project_id, revision))
    assert job["state"] == "COMPLETED", job


@pytest.mark.parametrize(
    "kind,inspection,expected",
    [
        ("fibres_afv", {}, "fibres_afv"),
        ("afv_descriptor", {}, "fibres_afv"),
        ("field_array", {}, "field_array"),
        ("field_blocks_checkpoint", {}, "field_array"),
        ("mesh", {}, "mesh"),
        ("tifxyz_tiff", {}, "tifxyz_tiff"),
        ("render", {}, "render"),
        ("image_tiff", {}, "render"),
        ("receipt", {}, "other"),
        ("run_bundle", {}, "other"),
        (
            "receipt",
            {"payload": {"version": 2, "groups": {name: {} for name in ("nx", "ny", "cos", "grad_mag")}}},
            "lasagna",
        ),
    ],
)
def test_assets_are_classified_by_component_not_storage_format(kind, inspection, expected):
    from studio_api.services.resources import component_kind

    assert component_kind(kind, inspection) == expected
