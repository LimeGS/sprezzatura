"""Deterministic public-HF transport; encoded fixture data never leaves the process."""

import copy
import hashlib
import itertools
import json
import socket
from pathlib import Path

import httpx
import numcodecs
import numpy as np
import pytest
from numcodecs import Blosc

REVISION = "a" * 40
REPO = "example/another-field"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
URL = f"https://huggingface.co/datasets/{REPO}"
GEOMETRY = dict(
    frame="fixture/L0",
    voxel_um=8.64,
    origin_xyz=[10, 20, 30],
    spacing_xyz=[2, 3, 4],
    shape_zyx=[3, 3, 3],
    sheet_step=1.25,
)


def encoded_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def record(raw):
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def bundle(*, order="C", dtype="<f4", separator="/", padded=True, mask=True, observed=False):
    """Mirror the published bundle contract, independently from the adapter."""
    phi = (np.indices((3, 3, 3))[2] - 1).astype(dtype)
    phi[0, 0, 0] = np.nan
    valid = np.ones(phi.shape, "u1")
    valid[2, 2, 2] = 0
    arrays = {"phi": "field.zarr/phi"}
    if mask:
        arrays["valid"] = "field.zarr/valid"
    arrays["observed"] = "field.zarr/observed"
    desc = dict(
        schema="winding-field-zarr-v1",
        geometry=copy.deepcopy(GEOMETRY),
        chunk_shape_zyx=[2, 2, 2],
        arrays=arrays,
        receipts="receipts/{z}/{y}/{x}.json",
        completion="COMPLETE.json",
        observation_support=dict(available=observed),
        physical_acceptance=False,
        field_coverage_certified=False,
    )
    objects = {"field.json": encoded_json(desc)}
    binding = hashlib.sha256(objects["field.json"]).hexdigest()
    codec = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    for name, path in arrays.items():
        meta = dict(
            zarr_format=2,
            shape=[3, 3, 3],
            chunks=[2, 2, 2],
            dtype=dtype if name == "phi" else "|u1",
            compressor=codec.get_config(),
            filters=None,
            fill_value="NaN" if name == "phi" else 0,
            order=order,
            dimension_separator=separator,
        )
        objects[path + "/.zarray"] = encoded_json(meta)
        objects[path + "/.zattrs"] = encoded_json({"_ARRAY_DIMENSIONS": ["z", "y", "x"]})
    objects["field.zarr/.zgroup"] = encoded_json({"zarr_format": 2})
    objects["field.zarr/.zattrs"] = encoded_json({})
    rows = []
    for key in itertools.product(range(2), repeat=3):
        lo = tuple(k * 2 for k in key)
        shape = tuple(min(2, 3 - k * 2) for k in key)
        region = tuple(slice(a, a + n) for a, n in zip(lo, shape))
        suffix = separator.join(map(str, key))
        files, receipts = {}, {}
        for name, path in arrays.items():
            original = phi if name == "phi" else valid if name == "valid" else np.zeros(phi.shape, "u1")
            block = np.full(
                (2, 2, 2) if padded else shape,
                np.nan if name == "phi" else 0,
                dtype=dtype if name == "phi" else "u1",
                order=order,
            )
            block[tuple(slice(0, n) for n in shape)] = original[region]
            raw = bytes(codec.encode(block.tobytes(order=order)))
            objects[path + "/" + suffix] = raw
            receipts[name] = files[path + "/" + suffix] = record(raw)
        receipt_path = "receipts/" + "/".join(map(str, key)) + ".json"
        objects[receipt_path] = encoded_json(
            dict(
                schema="winding-field-zarr-chunk-v1",
                key=list(key),
                shape_zyx=list(shape),
                binding=binding,
                arrays=receipts,
            )
        )
        files[receipt_path] = record(objects[receipt_path])
        rows.append(dict(key=list(key), files=files))
    objects["manifest.json"] = encoded_json(dict(schema="winding-field-zarr-manifest-v1", binding=binding, chunks=rows))
    objects["COMPLETE.json"] = encoded_json(
        dict(
            schema="winding-field-zarr-complete-v1",
            status="DATA_UPLOAD_COMPLETE",
            binding=binding,
            manifest=record(objects["manifest.json"]),
            summary=dict(chunks=8, logical_nodes=27),
        )
    )
    requests = []

    def handle(request):
        requests.append(str(request.url))
        if request.url.path == f"/api/datasets/{REPO}/revision/main":
            return httpx.Response(200, json=dict(sha=REVISION, private=False, gated=False))
        if str(request.url).startswith(BASE):
            path = str(request.url)[len(BASE) :]
            return httpx.Response(200, content=objects[path]) if path in objects else httpx.Response(404)
        return httpx.Response(404)

    return objects, httpx.Client(transport=httpx.MockTransport(handle)), requests, phi, valid


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("18.1.2.3", 443))]
    )


def adapter():
    # Import here so the initial RED is an assertion about the missing capability.
    import importlib.util

    assert importlib.util.find_spec("studio_adapters.zarr_field") is not None, "pinned Zarr reader is missing"
    from studio_adapters.zarr_field import ZarrFieldSource, inspect_stream

    return inspect_stream, ZarrFieldSource


def test_inspection_pins_metadata_without_fetching_payload_or_observed():
    inspect, _ = adapter()
    objects, client, requests, _, _ = bundle()
    descriptor = inspect(URL, client=client)
    assert descriptor["source"]["revision"] == REVISION
    assert descriptor["source"]["repo_id"] == REPO
    assert descriptor["source"]["base_url"] == BASE
    assert descriptor["geometry"] == GEOMETRY
    assert descriptor["observation_available"] is False
    assert descriptor["metadata"]["field.json"]["sha256"] == hashlib.sha256(objects["field.json"]).hexdigest()
    assert len(json.loads(descriptor["metadata"]["manifest.json"]["text"])["chunks"]) == 8
    assert all(not url.startswith(BASE) or url.endswith((".json", ".zarray", ".zattrs", ".zgroup")) for url in requests)
    assert not any("/observed/" in url for url in requests)
    json.dumps(descriptor, allow_nan=False)


@pytest.mark.parametrize(
    "order,dtype,separator,padded",
    [
        ("C", "<f4", "/", True),
        ("F", ">f4", ".", True),
        ("C", "<f4", "/", False),
    ],
)
def test_read_crosses_chunks_and_preserves_zero_nan_mask_and_geometry(tmp_path, order, dtype, separator, padded):
    inspect, Source = adapter()
    _, client, requests, phi, valid = bundle(order=order, dtype=dtype, separator=separator, padded=padded)
    descriptor = inspect(URL, client=client)
    requests.clear()
    with Source(descriptor, cache_dir=tmp_path, client=client) as source:
        values, support = source.read((0, 1, 1), (3, 3, 3))
        np.testing.assert_array_equal(values, phi[:, 1:, 1:].astype(np.float64))
        np.testing.assert_array_equal(support, valid[:, 1:, 1:].astype(bool))
        assert values.dtype == np.float64 and support.dtype == bool
        assert values[0, 0, 0] == 0 and support[0, 0, 0]
        assert not support[-1, -1, -1]
        assert source.identity["geometry"] == GEOMETRY
        np.testing.assert_array_equal(source.origin, [10, 20, 30])
        np.testing.assert_array_equal(source.spacing, [2, 3, 4])
        assert source.voxel_um == 8.64 and source.sheet_step == 1.25
        values, support = source.read((0, 0, 0), (1, 1, 1))
        assert np.isnan(values.item()) and not support.item()
        assert not any("/observed/" in url for url in requests)
        frozen = source.identity
        frozen["geometry"]["origin_xyz"][0] = 100
        assert source.identity["geometry"]["origin_xyz"][0] == 10
    with pytest.raises(RuntimeError, match="closed"):
        source.read((0, 0, 0), (1, 1, 1))


def test_optional_mask_means_finite_support(tmp_path):
    inspect, Source = adapter()
    _, client, _, _, _ = bundle(mask=False)
    with Source(inspect(URL, client=client), cache_dir=tmp_path, client=client) as source:
        _, support = source.read((2, 2, 2), (3, 3, 3))
        assert support.item()


@pytest.mark.parametrize("fault", ["corrupt", "truncated", "missing", "wrong-shape", "receipt"])
def test_bad_requested_objects_fail_closed_before_return(tmp_path, fault):
    inspect, Source = adapter()
    objects, client, _, _, _ = bundle()
    descriptor = inspect(URL, client=client)
    path = "field.zarr/phi/0/0/0"
    if fault == "missing":
        del objects[path]
    elif fault == "receipt":
        objects["receipts/0/0/0.json"] = b"{}"
    elif fault == "wrong-shape":
        # Valid hash but decompressed dimensions disagree with metadata.
        objects[path] = bytes(Blosc().encode(np.ones(3, "<f4")))
        manifest = json.loads(descriptor["metadata"]["manifest.json"]["text"])
        manifest["chunks"][0]["files"][path] = record(objects[path])
        raw = encoded_json(manifest)
        descriptor["metadata"]["manifest.json"] = dict(text=raw.decode(), **record(raw))
        complete = json.loads(descriptor["metadata"]["COMPLETE.json"]["text"])
        complete["manifest"] = record(raw)
        raw = encoded_json(complete)
        descriptor["metadata"]["COMPLETE.json"] = dict(text=raw.decode(), **record(raw))
    else:
        objects[path] = b"x" * len(objects[path]) if fault == "corrupt" else objects[path][:-1]
    with pytest.raises((ValueError, httpx.HTTPError)):
        with Source(descriptor, cache_dir=tmp_path, client=client) as source:
            source.read((0, 0, 0), (1, 1, 1))
    assert not list(tmp_path.rglob("*.pending"))


def test_cache_reuses_verified_chunks_offline_and_is_bounded(tmp_path):
    inspect, Source = adapter()
    objects, client, requests, _, _ = bundle()
    descriptor = inspect(URL, client=client)
    with Source(descriptor, cache_dir=tmp_path, cache_bytes=512, memory_bytes=2048, client=client) as source:
        source.read((0, 0, 0), (1, 1, 1))
        count = len(requests)
        source.read((0, 0, 0), (1, 1, 1))
        assert len(requests) == count
        source.read((2, 2, 2), (3, 3, 3))
        assert sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file()) <= 512
    # Enough disk budget retains the crop across independently opened readers.
    with Source(descriptor, cache_dir=tmp_path, cache_bytes=8192, client=client) as source:
        source.read((0, 0, 0), (1, 1, 1))
    objects.clear()
    count = len(requests)
    with Source(descriptor, cache_dir=tmp_path, cache_bytes=8192, client=client) as source:
        values, support = source.read((0, 0, 0), (1, 1, 1))
        assert np.isnan(values.item()) and not support.item()
    assert len(requests) == count


def test_memory_budget_and_invalid_regions_reject_before_payload(tmp_path):
    inspect, Source = adapter()
    _, client, requests, _, _ = bundle()
    descriptor = inspect(URL, client=client)
    requests.clear()
    with Source(descriptor, cache_dir=tmp_path, memory_bytes=128, client=client) as source:
        with pytest.raises(ValueError, match="memory|budget"):
            source.read((0, 0, 0), (3, 3, 3))
        for lo, hi in [((-1, 0, 0), (1, 1, 1)), ((0, 0, 0), (4, 1, 1)), ((0, 0, 0), (0, 1, 1))]:
            with pytest.raises(ValueError):
                source.read(lo, hi)
    assert not requests


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/datasets/a/b",
        "https://user:secret@huggingface.co/datasets/a/b",
        "https://127.0.0.1/field.json",
        "https://evil.test/field.json",
        URL + "?token=secret",
        URL + "/resolve/main/../field.json",
        URL + "/resolve/main/%2e%2e/field.json",
    ],
)
def test_unsafe_urls_never_reach_transport(url):
    inspect, _ = adapter()

    def fail(request):
        pytest.fail("unsafe request reached transport")

    with httpx.Client(transport=httpx.MockTransport(fail)) as client:
        with pytest.raises(ValueError):
            inspect(url, client=client)


def test_redirect_to_private_destination_is_rejected():
    inspect, _ = adapter()

    def redirect(request):
        assert request.url.host == "huggingface.co"
        return httpx.Response(302, headers={"Location": "https://127.0.0.1/secret"})

    with httpx.Client(transport=httpx.MockTransport(redirect)) as client:
        with pytest.raises(ValueError):
            inspect(URL, client=client)


@pytest.mark.parametrize("change", ["binding", "incomplete", "mask", "codec", "geometry", "hash"])
def test_metadata_disagreement_blocks_registration(change):
    inspect, _ = adapter()
    objects, client, _, _, _ = bundle()
    path = "field.json"
    field = json.loads(objects[path])
    if change == "binding":
        field["physical_acceptance"] = True
        objects[path] = encoded_json(field)
    elif change == "geometry":
        field["geometry"]["spacing_xyz"][0] = 0
        objects[path] = encoded_json(field)
    elif change == "incomplete":
        manifest = json.loads(objects["manifest.json"])
        manifest["chunks"].pop()
        objects["manifest.json"] = encoded_json(manifest)
        complete = json.loads(objects["COMPLETE.json"])
        complete["manifest"] = record(objects["manifest.json"])
        objects["COMPLETE.json"] = encoded_json(complete)
    elif change == "hash":
        objects["manifest.json"] += b" "
    else:
        path = "field.zarr/valid/.zarray" if change == "mask" else "field.zarr/phi/.zarray"
        meta = json.loads(objects[path])
        if change == "mask":
            meta["shape"] = [2, 3, 3]
        else:
            meta["compressor"] = {"id": "pickle"}
        objects[path] = encoded_json(meta)
    with pytest.raises(ValueError):
        inspect(URL, client=client)


def test_cache_budget_covers_all_identities_and_corruption_is_not_used(tmp_path):
    inspect, Source = adapter()
    _, client, _, _, _ = bundle()
    first = inspect(URL, client=client)
    with Source(first, cache_dir=tmp_path, cache_bytes=128, client=client) as source:
        source.read((0, 0, 0), (1, 1, 1))
    second = copy.deepcopy(first)
    second["source"]["url"] += "/tree/main"
    with Source(second, cache_dir=tmp_path, cache_bytes=128, client=client) as source:
        source.read((2, 2, 2), (3, 3, 3))
        assert sum(p.stat().st_size for p in tmp_path.iterdir() if p.is_file()) <= 128
    with Source(first, cache_dir=tmp_path, cache_bytes=8192, client=client) as source:
        source.read((0, 0, 0), (1, 1, 1))
        for path in tmp_path.iterdir():
            if path.is_file() and path.read_bytes()[:1] != b"{":
                path.write_bytes(b"x" * path.stat().st_size)
        with pytest.raises(ValueError, match="hash"):
            source.read((0, 0, 0), (1, 1, 1))


def test_hash_valid_wrong_decoded_shape_is_rejected_before_decode(tmp_path):
    inspect, Source = adapter()
    objects, client, _, _, _ = bundle()
    path = "field.zarr/phi/0/0/0"
    objects[path] = bytes(Blosc().encode(np.ones(3, "<f4")))
    receipt_path = "receipts/0/0/0.json"
    receipt = json.loads(objects[receipt_path])
    receipt["arrays"]["phi"] = record(objects[path])
    objects[receipt_path] = encoded_json(receipt)
    manifest = json.loads(objects["manifest.json"])
    manifest["chunks"][0]["files"][path] = record(objects[path])
    manifest["chunks"][0]["files"][receipt_path] = record(objects[receipt_path])
    objects["manifest.json"] = encoded_json(manifest)
    complete = json.loads(objects["COMPLETE.json"])
    complete["manifest"] = record(objects["manifest.json"])
    objects["COMPLETE.json"] = encoded_json(complete)
    with Source(inspect(URL, client=client), cache_dir=tmp_path, client=client) as source:
        with pytest.raises(ValueError, match="shape|size"):
            source.read((0, 0, 0), (1, 1, 1))


def test_pinned_https_bundle_does_not_resolve_moving_branch():
    inspect, _ = adapter()
    _, client, requests, _, _ = bundle()
    descriptor = inspect(BASE + "field.json", client=client)
    assert descriptor["source"]["revision"] == REVISION
    assert all(url.startswith(BASE) for url in requests)


@pytest.mark.parametrize("fault", ["limit", "length", "network", "private-dns", "bad-json", "missing-fields"])
def test_transport_and_malformed_metadata_fail_safely(fault, monkeypatch):
    inspect, _ = adapter()
    if fault == "private-dns":
        monkeypatch.setattr(
            socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 443))]
        )

    def response(request):
        if fault == "private-dns":
            pytest.fail("private DNS reached HTTP transport")
        if fault == "network":
            raise httpx.ConnectError("secret-redirect-query", request=request)
        if fault == "length":
            return httpx.Response(200, headers={"content-length": str(9 << 20)}, content=b"{}")
        if fault == "limit":
            return httpx.Response(200, stream=httpx.ByteStream(b"x" * (9 << 20)))
        return httpx.Response(200, content=b"{" if fault == "bad-json" else b"{}")

    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        with pytest.raises(ValueError) as error:
            inspect(BASE + "field.json", client=client)
        assert "secret-redirect-query" not in str(error.value)


def test_safe_hf_cdn_redirect_is_streamed_without_persisting_signed_query():
    inspect, _ = adapter()
    _, client, _, _, _ = bundle()
    original = client._transport
    seen = []

    def transport(request):
        if request.url.path.endswith("/field.json") and request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "https://cas-bridge.xethub.hf.co/object?signature=opaque"})
        if request.url.host == "cas-bridge.xethub.hf.co":
            seen.append(str(request.url))
            return original.handle_request(httpx.Request("GET", BASE + "field.json"))
        return original.handle_request(request)

    with httpx.Client(transport=httpx.MockTransport(transport)) as redirected:
        descriptor = inspect(BASE + "field.json", client=redirected)
    assert seen
    assert "signature=opaque" not in json.dumps(descriptor)


def test_source_identity_binds_decoder_implementation_and_runtime(tmp_path):
    inspect, Source = adapter()
    import studio_adapters.zarr_field as module

    _, client, _, _, _ = bundle()
    with Source(inspect(URL, client=client), cache_dir=tmp_path, client=client) as source:
        identity = source.identity
        assert "implementation" in identity, "source resume identity must bind the decoder"
        assert identity["implementation"]["sha256"] == hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        assert identity["implementation"]["numpy"] == np.__version__
        assert identity["implementation"]["numcodecs"] == numcodecs.__version__
        assert identity["implementation"]["blosc"]


def test_incomplete_bundle_schema_reports_a_validation_error():
    inspect, _ = adapter()
    objects, client, _, _, _ = bundle()
    objects["field.json"] = encoded_json({"schema": "winding-field-zarr-v1"})
    with pytest.raises(ValueError, match="metadata|bundle"):
        inspect(URL, client=client)


def test_hf_metadata_redirect_accepts_encoded_separators_without_accepting_traversal():
    import httpx
    from studio_adapters.zarr_field import _fetch

    target = "https://huggingface.co/api/resolve-cache/datasets/owner/data/revision/field.zarr%2Fphi%2F.zarray"

    def handler(request):
        if str(request.url) == "https://huggingface.co/original":
            return httpx.Response(307, headers={"location": target})
        return httpx.Response(200, content=b"metadata")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert _fetch(client, "https://huggingface.co/original", 100) == b"metadata"


@pytest.mark.parametrize("suffix", ["%2e%2e/secret", "%252e%252e/secret", "%5csecret"])
def test_hf_encoded_metadata_redirect_rejects_unsafe_paths(suffix):
    from studio_adapters.zarr_field import _safe_url

    with pytest.raises(ValueError):
        _safe_url("https://huggingface.co/cache/" + suffix, redirect=True)


def test_evict_uses_in_memory_lru_without_directory_rescans_and_evicts_across_descriptors(tmp_path, monkeypatch):
    import os

    inspect, Source = adapter()
    _, client, _, _, _ = bundle()
    first = inspect(URL, client=client)
    second = copy.deepcopy(first)
    second["source"]["url"] += "/tree/main"

    # Seed cache with objects from a different descriptor prefix.
    with Source(second, cache_dir=tmp_path, cache_bytes=16384, client=client) as other:
        other.read((2, 2, 2), (3, 3, 3))
    other_files = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
    assert other_files

    real_scandir = os.scandir
    real_iterdir = Path.iterdir
    scandir_calls = 0
    iterdir_calls = 0

    def counting_scandir(*args, **kwargs):
        nonlocal scandir_calls
        scandir_calls += 1
        return real_scandir(*args, **kwargs)

    def counting_iterdir(self):
        nonlocal iterdir_calls
        iterdir_calls += 1
        return real_iterdir(self)

    with Source(first, cache_dir=tmp_path, cache_bytes=16384, client=client) as source:
        monkeypatch.setattr(os, "scandir", counting_scandir)
        monkeypatch.setattr(Path, "iterdir", counting_iterdir)

        # Multiple misses and hits while under budget must perform zero directory scans.
        source.read((0, 0, 0), (1, 1, 1))
        source.read((0, 0, 0), (1, 1, 1))
        source.read((2, 0, 0), (3, 1, 1))
        assert scandir_calls == 0
        assert iterdir_calls == 0

        # Refresh recency of the first chunk via cache hit, then shrink budget to force LRU eviction.
        source.read((0, 0, 0), (1, 1, 1))
        first_phi_name = source._cache_path("field.zarr/phi/0/0/0").name
        kept_size = sum(
            source._records[p]["bytes"]
            for p in ("receipts/0/0/0.json", "field.zarr/phi/0/0/0", "field.zarr/valid/0/0/0")
        )
        source._disk_budget = kept_size
        source._evict(0)
        assert scandir_calls == 0
        assert iterdir_calls == 0
        remaining = {p.name for p in real_iterdir(tmp_path) if p.is_file()}
        assert sum(p.stat().st_size for p in real_iterdir(tmp_path) if p.is_file()) <= kept_size
        assert first_phi_name in remaining
        assert not (set(other_files) & remaining)

        # External removal triggering FileNotFoundError during eviction resyncs once with os.scandir.
        oldest_name = next(iter(source._cache_index))
        (tmp_path / oldest_name).unlink()
        source._disk_budget = 0
        source._evict(0)
        assert scandir_calls == 1
        assert not list(real_iterdir(tmp_path))


def test_read_prefetches_missing_chunks_concurrently_within_memory_budget_and_fails_closed(tmp_path):
    import threading
    import time

    inspect, Source = adapter()
    objects, base_client, _, phi, valid = bundle()
    descriptor = inspect(URL, client=base_client)

    lock = threading.Lock()
    active = 0
    peak = 0
    fail_path = None
    delay_s = 0.02

    def handle(request):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(delay_s)
            path = str(request.url)[len(BASE) :]
            if fail_path is not None and path == fail_path:
                return httpx.Response(200, content=b"x" * len(objects[path]))
            return httpx.Response(200, content=objects[path]) if path in objects else httpx.Response(404)
        finally:
            with lock:
                active -= 1

    expected_support = valid.astype(bool) & np.isfinite(phi)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        # Full 8-chunk read prefetches concurrently.
        with Source(descriptor, cache_dir=tmp_path / "full", client=client) as source:
            values, support = source.read((0, 0, 0), (3, 3, 3))
            np.testing.assert_array_equal(values, phi.astype(np.float64))
            np.testing.assert_array_equal(support, expected_support)
        assert peak >= 2

        # Tight memory budget caps concurrent workers so in-flight buffers stay within memory_bytes.
        max_obj = max(
            len(raw)
            for p, raw in objects.items()
            if p.startswith(("receipts/", "field.zarr/phi/", "field.zarr/valid/"))
        )
        crop_bytes = 27 * 10
        tight_budget = max(crop_bytes + max_obj * 4, crop_bytes + 4 * max_obj)
        expected_cap = max(1, (tight_budget - crop_bytes) // (2 * max_obj))
        peak = 0
        with Source(descriptor, cache_dir=tmp_path / "tight", memory_bytes=tight_budget, client=client) as source:
            values, support = source.read((0, 0, 0), (3, 3, 3))
            np.testing.assert_array_equal(values, phi.astype(np.float64))
            np.testing.assert_array_equal(support, expected_support)
        assert peak <= expected_cap

        # Faulty chunk fails closed and leaves zero .pending files on disk.
        fail_path = "field.zarr/phi/1/1/1"
        fail_dir = tmp_path / "fail"
        with Source(descriptor, cache_dir=fail_dir, client=client) as source:
            with pytest.raises(ValueError, match="hash"):
                source.read((0, 0, 0), (3, 3, 3))
        assert not list(fail_dir.rglob("*.pending"))


def test_dns_cache_reuses_public_host_within_ttl_and_rechecks_after_expiry_or_new_instance(tmp_path, monkeypatch):
    import studio_adapters.zarr_field as zarr_field

    inspect, Source = adapter()
    _, client, _, _, _ = bundle()
    descriptor = inspect(URL, client=client)

    now = [1000.0]
    monkeypatch.setattr(zarr_field.time, "monotonic", lambda: now[0])

    dns_calls = []
    dns_ip = ["18.1.2.3"]

    def fake_getaddrinfo(host, port, *args, **kwargs):
        dns_calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (dns_ip[0], port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    with Source(descriptor, cache_dir=tmp_path / "c1", client=client) as source:
        # 8 chunks (24 HTTP fetches) should resolve huggingface.co only once within TTL.
        source.read((0, 0, 0), (3, 3, 3))
        assert dns_calls == ["huggingface.co"]

        # Re-fetching within TTL reuses cached DNS entry.
        for p in (tmp_path / "c1").iterdir():
            p.unlink()
        source._scan_cache_locked()
        source.read((0, 0, 0), (1, 1, 1))
        assert dns_calls == ["huggingface.co"]

        # Advancing monotonic clock past TTL forces a fresh DNS check.
        now[0] += zarr_field.DEFAULT_DNS_TTL_SECONDS + 1.0
        for p in (tmp_path / "c1").iterdir():
            p.unlink()
        source._scan_cache_locked()
        source.read((0, 0, 0), (1, 1, 1))
        assert dns_calls == ["huggingface.co", "huggingface.co"]

    # A new ZarrFieldSource instance does not share the previous instance's DNS cache.
    with Source(descriptor, cache_dir=tmp_path / "c2", client=client) as source2:
        source2.read((0, 0, 0), (1, 1, 1))
        assert len(dns_calls) == 3

    # Rejected/private DNS responses are never cached.
    dns_ip[0] = "10.0.0.1"
    with Source(descriptor, cache_dir=tmp_path / "c3", client=client) as source3:
        with pytest.raises(ValueError, match="private"):
            source3.read((0, 0, 0), (1, 1, 1))
        count_after_first = len(dns_calls)
        with pytest.raises(ValueError, match="private"):
            source3.read((0, 0, 0), (1, 1, 1))
        assert len(dns_calls) > count_after_first


def test_owned_client_configures_connection_pool_limits(tmp_path):
    import studio_adapters.zarr_field as zarr_field

    inspect, Source = adapter()
    _, client, _, _, _ = bundle()
    descriptor = inspect(URL, client=client)

    with Source(descriptor, cache_dir=tmp_path, client=None) as source:
        pool = source._client._transport._pool
        assert pool._max_connections >= zarr_field.DEFAULT_PREFETCH_WORKERS
        assert pool._max_keepalive_connections >= zarr_field.DEFAULT_PREFETCH_WORKERS


def test_dns_cache_blocks_private_redirect_and_ttl_expiry_rebinding(tmp_path, monkeypatch):
    import studio_adapters.zarr_field as zarr_field

    inspect, Source = adapter()
    objects, base_client, _, _, _ = bundle()
    descriptor = inspect(URL, client=base_client)

    now = [1000.0]
    monkeypatch.setattr(zarr_field.time, "monotonic", lambda: now[0])
    host_ips = {"huggingface.co": "18.1.2.3", "cdn-lfs.hf.co": "10.0.0.1"}
    redirect_active = [True]

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host_ips[host], port))]

    def handle(request):
        path = str(request.url)[len(BASE) :]
        if redirect_active[0] and path.startswith("receipts/"):
            return httpx.Response(302, headers={"location": "https://cdn-lfs.hf.co/" + path})
        return httpx.Response(200, content=objects[path]) if path in objects else httpx.Response(404)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with Source(descriptor, cache_dir=tmp_path / "redir", client=client) as source:
            # Seed huggingface.co in DNS cache first via a direct allowed fetch.
            source._dns_cache.verify("huggingface.co", zarr_field._check_public_dns)
            # Redirect to a *.hf.co CDN hostname resolving to RFC1918 must still be rejected.
            with pytest.raises(ValueError, match="private"):
                source.read((0, 0, 0), (1, 1, 1))

            # After TTL expires and huggingface.co rebinds to a private IP, it must be rejected.
            redirect_active[0] = False
            now[0] += zarr_field.DEFAULT_DNS_TTL_SECONDS + 1.0
            host_ips["huggingface.co"] = "10.0.0.1"
            with pytest.raises(ValueError, match="private"):
                source.read((0, 0, 0), (1, 1, 1))


def test_overwrite_existing_lru_entry_never_exceeds_disk_budget(tmp_path):
    inspect, Source = adapter()
    objects, base_client, _, _, _ = bundle()
    descriptor = inspect(URL, client=base_client)

    target_path = "field.zarr/phi/0/0/0"
    second_path = "field.zarr/valid/0/0/0"
    target_size = descriptor["records"][target_path]["bytes"]
    second_size = descriptor["records"][second_path]["bytes"]
    budget = target_size + second_size
    raced = [False]
    holder = {}

    def handle(request):
        path = str(request.url)[len(BASE) :]
        if path == target_path and not raced[0]:
            raced[0] = True
            source = holder["source"]
            target = source._cache_path(target_path)
            target.write_bytes(objects[target_path])
            with source._cache_lock:
                source._cache_index[target.name] = target_size
                source._cache_index.move_to_end(target.name, last=False)
                source._cache_bytes_used += target_size
        return httpx.Response(200, content=objects[path]) if path in objects else httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with Source(descriptor, cache_dir=tmp_path, cache_bytes=budget, client=client) as source:
            holder["source"] = source
            source._object(second_path)
            source._object(target_path)
            assert raced[0]
            assert source._cache_bytes_used == budget
            on_disk = sum(p.stat().st_size for p in tmp_path.iterdir() if p.is_file())
            assert source._cache_bytes_used == on_disk
            assert on_disk <= budget


def test_dns_cache_clear_prevents_inflight_verify_from_repopulating():
    import threading

    from studio_adapters.zarr_field import _DNSCache

    cache = _DNSCache(ttl=60.0)
    entered = threading.Event()
    release = threading.Event()

    def slow_check(_host):
        entered.set()
        release.wait(timeout=5)

    t = threading.Thread(target=cache.verify, args=("huggingface.co", slow_check))
    t.start()
    assert entered.wait(timeout=5)
    cache.clear()
    release.set()
    t.join(timeout=5)
    assert "huggingface.co" not in cache._verified
    assert not cache._host_locks
