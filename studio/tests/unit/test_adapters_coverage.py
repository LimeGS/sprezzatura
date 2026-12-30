"""Comprehensive deterministic unit tests for studio_adapters."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import runpy
import socket
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from numcodecs import Blosc
from studio_adapters import (
    base,
    field_rules,
    generic,
    mesh_extract,
    module_receipts,
    native,
    native_mesh,
    publications,
    recipes,
    registry,
    scroll_receipts,
    stages,
    zarr_field,
)
from studio_contracts import digests, snapshot

# ---------------------------------------------------------------------------
# scroll_receipts.py
# ---------------------------------------------------------------------------


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_scroll_workspace(
    tmp_path: Path,
    *,
    surface_model: str = "winding-surface",
    device: str = "cuda:0",
    winding_tiles: str | None = None,
    with_surface: bool = True,
) -> tuple[Path, dict, dict]:
    root = tmp_path / f"scroll-{surface_model}-{device.replace(':', '_')}-{bool(winding_tiles)}"
    root.mkdir(parents=True)
    source = "/ct/scroll.zarr"
    model_path = "/models/winding.pt"
    params: dict = {
        "source": source,
        "surface_model": surface_model,
        "winding_model_path": model_path,
        "device": device,
    }
    if winding_tiles is not None:
        params["winding_tiles"] = winding_tiles
    needs_windows = surface_model == "winding-surface" and not winding_tiles

    plan_doc: dict = {
        "schema": "winding-scroll-plan-v1",
        "ct": {"source": source, "identity_sha256": "a" * 64, "level_spacing_um": 8.0},
        "grid": {"ratio": 2, "spacing_um": 16.0},
        "tiles": [{"id": "t0"}],
        "surface_model": surface_model,
    }
    if needs_windows:
        plan_doc["winding_surface"] = {
            "plan": scroll_receipts.SECTION,
            "manifest": scroll_receipts.MANIFEST,
            "windows": 1,
        }
    plan_raw = json.dumps(plan_doc).encode()
    (root / "TILES.json").write_bytes(plan_raw)
    plan_sha = _sha_bytes(plan_raw)
    expected_identity = {"plan_sha256": plan_sha}

    if needs_windows:
        ws_dir = root / "winding-surface"
        ws_dir.mkdir()
        win_doc = {
            "schema": "winding-surface-scroll-v1",
            "recipe": scroll_receipts.RECIPE,
            "ratio": 2,
            "voxel_spacing_um": 8.0,
            "model_path": model_path,
            "frame": "b" * 64,
            "origin_xyz": [1.0, 2.0, 3.0],
            "windows": [{"id": "w0000_0000_0000", "lo_zyx": [0, 0, 0], "shape_zyx": [4, 4, 4]}],
        }
        win_raw = json.dumps(win_doc).encode()
        (root / scroll_receipts.SECTION).write_bytes(win_raw)
        win_sha = _sha_bytes(win_raw)
        expected_identity["windows_sha256"] = win_sha

        if with_surface:
            tiles_dir = ws_dir / "tiles"
            tiles_dir.mkdir()
            tile_bytes = b"npz-tile-payload"
            (tiles_dir / "w0000_0000_0000.npz").write_bytes(tile_bytes)
            tile_sha = _sha_bytes(tile_bytes)

            run_identity = {
                "schema": "winding-python-run-v2",
                "plan_sha256": win_sha,
                "tiles_plan_sha256": plan_sha,
                "checkpoint_sha256": scroll_receipts.MODEL_SHA,
                "volume_sha256": "b" * 64,
                "implementation_sha256": "c" * 64,
                "interpreter_sha256": "d" * 64,
            }
            run_sha = digests.digest(run_identity)
            gpus = scroll_receipts.scroll_gpus(params)
            sidecar_device = "cpu" if gpus == "" else "cuda"
            sidecar = {
                "id": "w0000_0000_0000",
                "schema": "winding-python-window-v2",
                "run_sha256": run_sha,
                "profile": {"device": sidecar_device, "visible_devices": gpus or ""},
                "lo_zyx": [0, 0, 0],
                "shape_zyx": [4, 4, 4],
                "ct_sha256": "e" * 64,
                "sha256": tile_sha,
            }
            sidecar_raw = json.dumps(sidecar).encode()
            (tiles_dir / "w0000_0000_0000.json").write_bytes(sidecar_raw)
            records_sha = _sha_bytes(_sha_bytes(sidecar_raw).encode())

            manifest_doc = {
                "schema": "winding-tiles-v1",
                "model": scroll_receipts.RECIPE,
                "checkpoint_sha256": scroll_receipts.MODEL_SHA,
                "frame": "b" * 64,
                "spacing_xyz": [16.0, 16.0, 16.0],
                "voxel_um": 16.0,
                "tiles": [
                    {
                        "id": "w0000_0000_0000",
                        "path": "tiles/w0000_0000_0000.npz",
                        "shape_zyx": [2, 2, 2],
                        "origin_xyz": [1.0, 2.0, 3.0],
                        "sha256": tile_sha,
                    }
                ],
                "tile_signs": [1],
            }
            manifest_raw = json.dumps(manifest_doc).encode()
            (root / scroll_receipts.MANIFEST).write_bytes(manifest_raw)
            manifest_sha = _sha_bytes(manifest_raw)

            receipt_doc = {
                "schema": "winding-python-receipt-v2",
                "identity": run_identity,
                "manifest_sha256": manifest_sha,
                "records_sha256": records_sha,
            }
            (ws_dir / "winding_receipt.json").write_bytes(json.dumps(receipt_doc).encode())

    return root, params, expected_identity


def test_scroll_receipts_plan_surface_gpus_and_errors(tmp_path):
    # scroll_gpus matrix
    assert scroll_receipts.scroll_gpus({}) is None
    assert scroll_receipts.scroll_gpus({"device": "auto"}) is None
    assert scroll_receipts.scroll_gpus({"device": "cuda"}) is None
    assert scroll_receipts.scroll_gpus({"device": "cpu"}) == ""
    assert scroll_receipts.scroll_gpus({"device": "cuda:3"}) == "3"
    with pytest.raises(ValueError, match="unsupported scroll inference device"):
        scroll_receipts.scroll_gpus({"device": "mps"})

    # Lasagna plan (no winding_surface section)
    las_root, las_params, las_id = _make_scroll_workspace(tmp_path, surface_model="lasagna", with_surface=False)
    obs = scroll_receipts.observe_scroll(las_root, "wf.scroll_plan", {"exit_code": 0, "parameters": las_params})
    assert obs.execution_state == "COMPLETE" and obs.receipts["scroll_plan"] == las_id
    with pytest.raises(ValueError, match="original, published whole-scroll plan"):
        scroll_receipts.verify_scroll_plan(las_root, las_params, las_id)

    # Winding-surface plan + surface observation for cuda:0, cpu, and auto
    for dev in ("cuda:0", "cpu", "auto"):
        root, params, ident = _make_scroll_workspace(tmp_path, device=dev)
        assert scroll_receipts.verify_scroll_plan(root, params, ident) == ident
        obs_plan = scroll_receipts.observe_scroll(root, "wf.scroll_plan", {"exit_code": 0, "parameters": params})
        assert obs_plan.execution_state == "COMPLETE" and len(obs_plan.publications) == 2

        obs_surf = scroll_receipts.observe_scroll(
            root, "wf.scroll_surface", {"exit_code": 0, "parameters": params, "scroll_plan": ident}
        )
        assert obs_surf.execution_state == "COMPLETE"
        assert obs_surf.receipts["scroll_surface"]["tiles"] == 1

    # Failure cases in observe_scroll & helpers
    root, params, ident = _make_scroll_workspace(tmp_path / "failcase", device="cuda:0")

    # Non-zero exit / killed / stale scroll_plan
    assert (
        scroll_receipts.observe_scroll(root, "wf.scroll_plan", {"exit_code": 1, "parameters": params}).execution_state
        == "FAILED"
    )
    assert (
        scroll_receipts.observe_scroll(
            root, "wf.scroll_surface", {"exit_code": 0, "parameters": params, "scroll_plan": {"plan_sha256": "0" * 64}}
        ).execution_state
        == "FAILED"
    )

    # Symlink root rejected
    sym = tmp_path / "sym-scroll"
    sym.symlink_to(root)
    with pytest.raises(ValueError, match="invalid scroll output"):
        scroll_receipts._plan(sym, params)

    # Wrong document schema
    (root / "BAD.json").write_text(json.dumps({"schema": "wrong"}))
    with pytest.raises(ValueError, match="unexpected scroll receipt schema"):
        scroll_receipts._document(root, "BAD.json", "k", "expected")

    # Tamper records_sha256 -> publication changed
    rec_path = root / "winding-surface/winding_receipt.json"
    orig_rec = json.loads(rec_path.read_text())
    rec_path.write_text(json.dumps({**orig_rec, "records_sha256": "0" * 64}))
    _, _, sec = scroll_receipts._plan(root, params)
    with pytest.raises(ValueError, match="scroll publication changed"):
        scroll_receipts._surface(root, sec, ident, params)

    # Tamper tile sidecar sha256 -> tile does not match
    rec_path.write_text(json.dumps(orig_rec))
    tile_path = root / "winding-surface/tiles/w0000_0000_0000.npz"
    orig_tile = tile_path.read_bytes()
    tile_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="scroll tile does not match"):
        scroll_receipts._surface(root, sec, ident, params)
    tile_path.write_bytes(orig_tile)

    # Tamper manifest tile_signs -> invalid scroll surface manifest
    man_path = root / scroll_receipts.MANIFEST
    orig_man = json.loads(man_path.read_text())
    bad_man_raw = json.dumps({**orig_man, "tile_signs": [2]}).encode()
    man_path.write_bytes(bad_man_raw)
    rec_path.write_text(json.dumps({**orig_rec, "manifest_sha256": _sha_bytes(bad_man_raw)}))
    with pytest.raises(ValueError, match="invalid scroll surface manifest"):
        scroll_receipts._surface(root, sec, ident, params)

    # Tamper proof identity -> does not match plan
    rec_path.write_text(json.dumps({**orig_rec, "identity": {**orig_rec["identity"], "schema": "wrong"}}))
    with pytest.raises(ValueError, match="does not match the plan"):
        scroll_receipts._surface(root, sec, ident, params)

    # Unsafe window name -> unsafe or duplicate scroll window
    plan_sec = json.loads((root / scroll_receipts.SECTION).read_text())
    plan_sec["windows"] = [{"id": "badname", "lo_zyx": [0, 0, 0], "shape_zyx": [4, 4, 4]}]
    (root / scroll_receipts.SECTION).write_text(json.dumps(plan_sec))
    with pytest.raises(ValueError, match="unsafe or duplicate scroll window"):
        scroll_receipts._plan(root, params)

    # Invalid window inventory (wrong recipe)
    plan_sec["recipe"] = "wrong-recipe"
    (root / scroll_receipts.SECTION).write_text(json.dumps(plan_sec))
    with pytest.raises(ValueError, match="invalid scroll window inventory"):
        scroll_receipts._plan(root, params)

    # Invalid scroll plan (wrong source)
    with pytest.raises(ValueError, match="invalid scroll plan"):
        scroll_receipts._plan(root, {**params, "source": "/other"})


# ---------------------------------------------------------------------------
# zarr_field.py
# ---------------------------------------------------------------------------


def _make_zarr_bundle(*, compressed: bool = True, drop_zattrs: bool = False):
    revision = "a" * 40
    repo = "example/test-field"
    base_url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
    url = f"https://huggingface.co/datasets/{repo}"
    geometry = {
        "frame": "fixture/L0",
        "voxel_um": 8.64,
        "origin_xyz": [0.0, 0.0, 0.0],
        "spacing_xyz": [2.0, 2.0, 2.0],
        "shape_zyx": [2, 2, 2],
        "sheet_step": 1.0,
    }
    phi = np.ones((2, 2, 2), dtype="<f4")
    valid = np.ones((2, 2, 2), dtype="u1")
    codec = Blosc(cname="lz4", clevel=1, shuffle=Blosc.NOSHUFFLE) if compressed else None

    def enc_json(v):
        return (json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()

    def rec(raw):
        return {"bytes": len(raw), "sha256": _sha_bytes(raw)}

    arrays = {"phi": "field.zarr/phi", "valid": "field.zarr/valid"}
    desc = {
        "schema": "winding-field-zarr-v1",
        "geometry": geometry,
        "chunk_shape_zyx": [2, 2, 2],
        "arrays": arrays,
        "receipts": "receipts/{z}/{y}/{x}.json",
        "completion": "COMPLETE.json",
        "observation_support": {"available": False},
    }
    objs = {"field.json": enc_json(desc)}
    binding = _sha_bytes(objs["field.json"])
    for name, path in arrays.items():
        meta = {
            "zarr_format": 2,
            "shape": [2, 2, 2],
            "chunks": [2, 2, 2],
            "dtype": "<f4" if name == "phi" else "|u1",
            "compressor": codec.get_config() if codec else None,
            "filters": None,
            "fill_value": 0,
            "order": "C",
            "dimension_separator": ".",
        }
        objs[path + "/.zarray"] = enc_json(meta)
        if not drop_zattrs:
            objs[path + "/.zattrs"] = enc_json({"_ARRAY_DIMENSIONS": ["z", "y", "x"]})

    files, receipts = {}, {}
    for name, path in arrays.items():
        arr = phi if name == "phi" else valid
        raw = bytes(codec.encode(arr.tobytes())) if codec else arr.tobytes()
        objs[path + "/0.0.0"] = raw
        receipts[name] = files[path + "/0.0.0"] = rec(raw)
    rpath = "receipts/0/0/0.json"
    objs[rpath] = enc_json(
        {
            "schema": "winding-field-zarr-chunk-v1",
            "key": [0, 0, 0],
            "shape_zyx": [2, 2, 2],
            "binding": binding,
            "arrays": receipts,
        }
    )
    files[rpath] = rec(objs[rpath])
    objs["manifest.json"] = enc_json(
        {"schema": "winding-field-zarr-manifest-v1", "binding": binding, "chunks": [{"key": [0, 0, 0], "files": files}]}
    )
    objs["COMPLETE.json"] = enc_json(
        {
            "schema": "winding-field-zarr-complete-v1",
            "status": "DATA_UPLOAD_COMPLETE",
            "binding": binding,
            "manifest": rec(objs["manifest.json"]),
        }
    )

    def handle(request):
        if request.url.path == f"/api/datasets/{repo}/revision/main":
            return httpx.Response(200, json={"sha": revision, "private": False, "gated": False})
        if str(request.url).startswith(base_url):
            rel = str(request.url)[len(base_url) :]
            return httpx.Response(200, content=objs[rel]) if rel in objs else httpx.Response(404)
        return httpx.Response(404)

    return url, base_url, objs, httpx.Client(transport=httpx.MockTransport(handle))


def test_zarr_field_helpers_fetch_unpack_inspect_and_source_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("18.1.2.3", 443))]
    )

    # _json, _triple, _member, _record, _geometry, _array error branches
    with pytest.raises(ValueError, match="duplicate JSON key"):
        zarr_field._json(b'{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="nonfinite JSON constant"):
        zarr_field._json(b'{"a": NaN}')
    with pytest.raises(ValueError, match="JSON object"):
        zarr_field._json(b"[1, 2]")
    with pytest.raises(ValueError, match="ZYX triple"):
        zarr_field._triple([1, 2])
    with pytest.raises(ValueError, match="unsafe bundle member path"):
        zarr_field._member("../etc/passwd")
    with pytest.raises(ValueError, match="invalid stream object hash"):
        zarr_field._record({"sha256": "short", "bytes": 1})

    with pytest.raises(ValueError, match="explicit geometry frame"):
        zarr_field._geometry({"frame": " "})
    with pytest.raises(ValueError, match="positive finite geometry"):
        zarr_field._geometry({"frame": "f", "voxel_um": -1, "sheet_step": 1})
    with pytest.raises(ValueError, match="invalid geometry XYZ vector"):
        zarr_field._geometry(
            {"frame": "f", "voxel_um": 1, "sheet_step": 1, "origin_xyz": [0, 0, 0], "spacing_xyz": [1, 0, 1]}
        )
    with pytest.raises(ValueError, match="indexing capacity"):
        zarr_field._geometry(
            {
                "frame": "f",
                "voxel_um": 1,
                "sheet_step": 1,
                "origin_xyz": [0, 0, 0],
                "spacing_xyz": [1, 1, 1],
                "shape_zyx": [10**7, 10**7, 10**7],
            }
        )

    with pytest.raises(ValueError, match="unsupported Zarr dtype"):
        zarr_field._array({"shape": [2, 2, 2], "chunks": [2, 2, 2], "dtype": "bogus_dtype"})
    with pytest.raises(ValueError, match="unsupported Zarr v2 scalar"):
        zarr_field._array({"zarr_format": 3, "shape": [2, 2, 2], "chunks": [2, 2, 2], "dtype": "<f4"})

    # _safe_url DNS failure
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: (_ for _ in ()).throw(socket.gaierror("fail")))
    with pytest.raises(ValueError, match="stream host is unavailable"):
        zarr_field._safe_url("https://huggingface.co/datasets/a/b", dns=True)
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("18.1.2.3", 443))]
    )

    # _fetch errors: redirect with no location, HTTP 500, oversized content-length, redirect limit
    def mk_client(fn):
        return httpx.Client(transport=httpx.MockTransport(fn))

    with pytest.raises(ValueError, match="no destination"):
        zarr_field._fetch(mk_client(lambda r: httpx.Response(302)), "https://huggingface.co/a", 100)
    with pytest.raises(ValueError, match="HTTP 500"):
        zarr_field._fetch(mk_client(lambda r: httpx.Response(500)), "https://huggingface.co/a", 100)
    with pytest.raises(ValueError, match="exceeds byte budget"):
        zarr_field._fetch(
            mk_client(lambda r: httpx.Response(200, headers={"content-length": "9999"}, content=b"x")),
            "https://huggingface.co/a",
            10,
        )
    with pytest.raises(ValueError, match="redirect limit exceeded"):
        zarr_field._fetch(
            mk_client(lambda r: httpx.Response(302, headers={"location": "https://huggingface.co/loop"})),
            "https://huggingface.co/a",
            100,
        )

    # inspect_stream URL validation and optional .zattrs 404 + schema / malformed errors
    with pytest.raises(ValueError, match="public HF dataset"):
        zarr_field.inspect_stream("https://huggingface.co/models/a/b")
    with pytest.raises(ValueError, match="unsupported HF dataset URL"):
        zarr_field.inspect_stream("https://huggingface.co/datasets/a/b/blob/main")

    bad_rev_client = mk_client(lambda r: httpx.Response(200, json={"sha": "not-sha", "private": False, "gated": False}))
    with pytest.raises(ValueError, match="immutable commit"):
        zarr_field.inspect_stream("https://huggingface.co/datasets/a/b", client=bad_rev_client)

    bad_schema_client = mk_client(
        lambda r: (
            httpx.Response(200, json={"sha": "a" * 40, "private": False, "gated": False})
            if "/api/" in r.url.path
            else httpx.Response(200, content=b'{"schema":"other"}')
        )
    )
    with pytest.raises(ValueError, match="strong per-chunk identity"):
        zarr_field.inspect_stream("https://huggingface.co/datasets/a/b", client=bad_schema_client)

    malformed_client = mk_client(
        lambda r: (
            httpx.Response(200, json={"sha": "a" * 40, "private": False, "gated": False})
            if "/api/" in r.url.path
            else httpx.Response(200, content=b'{"schema":"winding-field-zarr-v1"}')
        )
    )
    with pytest.raises(ValueError, match="malformed stream bundle metadata"):
        zarr_field.inspect_stream("https://huggingface.co/datasets/a/b", client=malformed_client)

    # Valid bundle without .zattrs (exercises optional=True 404 branch)
    url, base_url, objs, client = _make_zarr_bundle(compressed=True, drop_zattrs=True)
    desc = zarr_field.inspect_stream(url, client=client)

    # _unpack mutation checks
    bad = copy.deepcopy(desc)
    bad["schema"] = "wrong"
    with pytest.raises(ValueError, match="unsupported stream descriptor schema"):
        zarr_field._unpack(bad)

    bad = copy.deepcopy(desc)
    bad["source"]["revision"] = "bad"
    with pytest.raises(ValueError, match="immutable HF commit"):
        zarr_field._unpack(bad)

    bad = copy.deepcopy(desc)
    bad["source"]["base_url"] = "https://huggingface.co/datasets/other/resolve/" + "a" * 40 + "/"
    with pytest.raises(ValueError, match="base URL differs"):
        zarr_field._unpack(bad)

    monkeypatch.setattr(zarr_field, "MAX_METADATA", 5)
    with pytest.raises(ValueError, match="aggregate stream metadata exceeds budget"):
        zarr_field._unpack(desc)
    monkeypatch.setattr(zarr_field, "MAX_METADATA", 8 << 20)

    bad = copy.deepcopy(desc)
    comp = json.loads(bad["metadata"]["COMPLETE.json"]["text"])
    comp["status"] = "PARTIAL"
    comp_raw = json.dumps(comp).encode()
    bad["metadata"]["COMPLETE.json"] = {
        "bytes": len(comp_raw),
        "sha256": _sha_bytes(comp_raw),
        "text": comp_raw.decode(),
    }
    with pytest.raises(ValueError, match="binding differs"):
        zarr_field._unpack(bad)

    bad = copy.deepcopy(desc)
    bad["geometry"]["sheet_step"] = 99.0
    with pytest.raises(ValueError, match="stream geometry differs"):
        zarr_field._unpack(bad)

    bad = copy.deepcopy(desc)
    bad["observation_available"] = True
    with pytest.raises(ValueError, match="observation support declaration"):
        zarr_field._unpack(bad)

    # Bad selection & bad _ARRAY_DIMENSIONS & out-of-grid chunk
    bad = copy.deepcopy(desc)
    fdoc = json.loads(bad["metadata"]["field.json"]["text"])
    fdoc["arrays"] = {"phi": "same", "valid": "same"}
    fraw = json.dumps(fdoc).encode()
    fsha = _sha_bytes(fraw)
    bad["metadata"]["field.json"] = {"bytes": len(fraw), "sha256": fsha, "text": fraw.decode()}
    for name in ("COMPLETE.json", "manifest.json"):
        doc = json.loads(bad["metadata"][name]["text"])
        doc["binding"] = fsha
        if name == "COMPLETE.json":
            doc["manifest"] = {
                "bytes": bad["metadata"]["manifest.json"]["bytes"],
                "sha256": bad["metadata"]["manifest.json"]["sha256"],
            }
        r = json.dumps(doc).encode()
        bad["metadata"][name] = {"bytes": len(r), "sha256": _sha_bytes(r), "text": r.decode()}
    # Fix COMPLETE.json manifest pointer after updating manifest.json
    comp = json.loads(bad["metadata"]["COMPLETE.json"]["text"])
    comp["manifest"] = {
        "bytes": bad["metadata"]["manifest.json"]["bytes"],
        "sha256": bad["metadata"]["manifest.json"]["sha256"],
    }
    r = json.dumps(comp).encode()
    bad["metadata"]["COMPLETE.json"] = {"bytes": len(r), "sha256": _sha_bytes(r), "text": r.decode()}
    with pytest.raises(ValueError, match="unambiguous scalar array"):
        zarr_field._unpack(bad)

    bad = copy.deepcopy(desc)
    zattrs_raw = json.dumps({"_ARRAY_DIMENSIONS": ["x", "y", "z"]}).encode()
    bad["metadata"]["field.zarr/phi/.zattrs"] = {
        "bytes": len(zattrs_raw),
        "sha256": _sha_bytes(zattrs_raw),
        "text": zattrs_raw.decode(),
    }
    with pytest.raises(ValueError, match="axes must be ZYX"):
        zarr_field._unpack(bad)

    bad = copy.deepcopy(desc)
    man = json.loads(bad["metadata"]["manifest.json"]["text"])
    man["chunks"][0]["key"] = [9, 9, 9]
    man_raw = json.dumps(man).encode()
    bad["metadata"]["manifest.json"] = {"bytes": len(man_raw), "sha256": _sha_bytes(man_raw), "text": man_raw.decode()}
    comp = json.loads(bad["metadata"]["COMPLETE.json"]["text"])
    comp["manifest"] = {"bytes": len(man_raw), "sha256": _sha_bytes(man_raw)}
    comp_raw = json.dumps(comp).encode()
    bad["metadata"]["COMPLETE.json"] = {
        "bytes": len(comp_raw),
        "sha256": _sha_bytes(comp_raw),
        "text": comp_raw.decode(),
    }
    with pytest.raises(ValueError, match="duplicate or out-of-grid"):
        zarr_field._unpack(bad)

    # ZarrFieldSource errors: malformed descriptor, symlink cache_dir (owned client), _evict unsafe object,
    # _object symlink, validate(hashes=True) symlink, _check removed dir, _receipt mismatch, _decode blosc/uncompressed
    with pytest.raises(ValueError, match="malformed stream descriptor"):
        zarr_field.ZarrFieldSource({"schema": zarr_field.SCHEMA}, cache_dir=tmp_path / "c0")

    real_cache = tmp_path / "real_cache"
    real_cache.mkdir()
    sym_cache = tmp_path / "sym_cache"
    sym_cache.symlink_to(real_cache)
    with pytest.raises(ValueError, match="must not contain symlinks"):
        zarr_field.ZarrFieldSource(desc, cache_dir=sym_cache)

    # Owned client close()
    src_owned = zarr_field.ZarrFieldSource(desc, cache_dir=tmp_path / "c_owned")
    src_owned.close()
    assert src_owned._closed is True

    # Unsafe cache dir entry matching hex-hex pattern in _evict
    bad_evict_dir = tmp_path / "c_evict"
    bad_evict_dir.mkdir()
    (bad_evict_dir / ("a" * 64 + "-" + "b" * 64)).mkdir()
    with pytest.raises(ValueError, match="unsafe stream cache object"):
        zarr_field.ZarrFieldSource(desc, cache_dir=bad_evict_dir, client=client)

    # Symlink at target cache path in _object and validate(hashes=True), plus removed cache root in _check
    cdir = tmp_path / "c_sym"
    with zarr_field.ZarrFieldSource(desc, cache_dir=cdir, client=client) as src:
        target = src._cache_path("field.zarr/phi/0.0.0")
        dummy = tmp_path / "dummy.bin"
        dummy.write_bytes(b"x")
        target.symlink_to(dummy)
        with pytest.raises(ValueError, match="unsafe stream cache symlink"):
            src._object("field.zarr/phi/0.0.0")
        with pytest.raises(ValueError, match="unsafe cached stream object"):
            src.validate(hashes=True)
        target.unlink()

        # _receipt mismatch vs manifest
        bad_receipt_raw = json.dumps(
            {
                "schema": "winding-field-zarr-chunk-v1",
                "key": [0, 0, 0],
                "shape_zyx": [2, 2, 2],
                "binding": desc["metadata"]["field.json"]["sha256"],
                "arrays": {
                    "phi": {"bytes": 1, "sha256": "0" * 64},
                    "valid": {"bytes": 1, "sha256": "0" * 64},
                },
            }
        ).encode()
        monkeypatch.setattr(src, "_object", lambda p: bad_receipt_raw)
        with pytest.raises(ValueError, match="chunk receipt differs from complete manifest"):
            src._receipt((0, 0, 0))

        # _decode truncated blosc (< 16 bytes) and corrupt blosc body
        monkeypatch.setattr(src, "_object", lambda p: b"short")
        with pytest.raises(ValueError, match="truncated Blosc chunk"):
            src._decode(src._arrays["phi"], (0, 0, 0))

        # Valid 16-byte blosc header (decoded=32, block=32, encoded=20) with corrupt payload bytes
        corrupt_blosc = (
            b"\x02\x01\x01\x04"
            + (32).to_bytes(4, "little")
            + (32).to_bytes(4, "little")
            + (20).to_bytes(4, "little")
            + b"\xff\xff\xff\xff"
        )
        monkeypatch.setattr(src, "_object", lambda p: corrupt_blosc)
        with pytest.raises(ValueError, match="Zarr chunk decode failed"):
            src._decode(src._arrays["phi"], (0, 0, 0))

        # Removed cache dir -> _check fails
        cdir.rmdir()
        with pytest.raises(ValueError, match="stream cache directory changed"):
            src._check()

    # Uncompressed bundle with wrong decoded size
    u_url, _, _, u_client = _make_zarr_bundle(compressed=False)
    u_desc = zarr_field.inspect_stream(u_url, client=u_client)
    with zarr_field.ZarrFieldSource(u_desc, cache_dir=tmp_path / "c_uncomp", client=u_client) as usrc:
        monkeypatch.setattr(usrc, "_object", lambda p: b"too-short")
        with pytest.raises(ValueError, match="decoded chunk shape/size differs"):
            usrc._decode(usrc._arrays["phi"], (0, 0, 0))


# ---------------------------------------------------------------------------
# recipes.py
# ---------------------------------------------------------------------------


def test_recipes_validation_resolution_and_payloads(monkeypatch):
    with pytest.raises(KeyError, match="unknown recipe"):
        recipes.get_recipe("does.not.exist")

    caps_cpu = base.Capabilities("/bin/python", "/bin/wf", cuda_available=False, mps_available=False)
    caps_mps = base.Capabilities("/bin/python", "/bin/wf", cuda_available=False, mps_available=True)

    # resolve_recipe_parameters: prepared native skips device resolution; auto selects mps/cpu
    prep_recipe = recipes.get_recipe("prepared.build.npy")
    resolved_native = recipes.resolve_recipe_parameters(prep_recipe, {"engine": "native"}, caps_cpu)
    assert resolved_native["engine"] == "native" and "device" not in resolved_native

    demo_recipe = recipes.get_recipe("ct.demo.classical")
    assert recipes.resolve_recipe_parameters(demo_recipe, {}, caps_mps)["device"] == "mps"
    assert recipes.resolve_recipe_parameters(demo_recipe, {}, caps_cpu)["device"] == "cpu"

    # _ct_metadata_issues: PREDICTOR_DTYPE, LASAGNA_DTYPE, QUAL_SPACING, QUAL_SHAPE
    ct_issues = recipes._ct_metadata_issues(
        {"prediction": "qual-v2"},
        {"ct": {"dtype": "float32", "spacing_xyz_um": [5.0, 10.0, 10.0], "shape_zyx": [4, 16, 16]}},
    )
    assert {"PREDICTOR_DTYPE", "LASAGNA_DTYPE", "QUAL_SPACING", "QUAL_SHAPE"} <= {i.code for i in ct_issues}

    # prepared.field.surfaces: missing field+config, then invalid field metadata/spacing/origin/levels
    pfs = recipes.get_recipe("prepared.field.surfaces")
    res_missing = recipes.validate_recipe(pfs, {"output": "/tmp/o"}, caps_cpu)
    assert "FIELD_REQUIRED" in {e.code for e in res_missing.errors}

    res_bad_field = recipes.validate_recipe(
        pfs,
        {
            "output": "/tmp/o",
            "field": "res:1",
            "spacing_xyz": [-1, 1, 1],
            "origin_xyz": [0, float("nan"), 0],
            "levels": [1.0, 1.0],
        },
        caps_cpu,
        inputs={"field": {"kind": "other", "shape_zyx": [1, 2], "verification_scope": "METADATA_ONLY"}},
    )
    assert {"FIELD_KIND", "FIELD_SHAPE", "FIELD_HASH", "FIELD_SPACING", "FIELD_ORIGIN", "FIELD_LEVELS"} <= {
        e.code for e in res_bad_field.errors
    }

    # ct_source & prediction_inputs conflicts
    ct_r = recipes.get_recipe("ct.run.ct-only.qual-v2.native")
    res_ct = recipes.validate_recipe(
        ct_r,
        {
            "local": True,
            "fibres": "/afv",
            "model_path": "/m.pt",
            "lasagna_input": "/las",
            "lasagna_model_path": "/lm.pt",
        },
        caps_cpu,
    )
    assert {"SOURCE_REQUIRED", "LOCAL_WITHOUT_SOURCE", "AFV_MODEL_CONFLICT", "LASAGNA_IMPORT_CONFLICT"} <= {
        e.code for e in res_ct.errors
    }
    res_geom = recipes.validate_recipe(ct_r, {"source": "/ct", "fibres_geometry": "/g.json"}, caps_cpu)
    assert "GEOMETRY_WITHOUT_AFV" in {e.code for e in res_geom.errors}

    # bounded_preparation rules
    br = recipes.get_recipe("ct.run.qual-v2.bounded.native")
    assert "BOUNDED_REQUIRED" in {
        e.code for e in recipes.validate_recipe(br, {"source": "/ct", "bounded_preparation": False}, caps_cpu).errors
    }
    res_b = recipes.validate_recipe(
        br,
        {
            "source": "/ct",
            "bounded_preparation": True,
            "prediction": "sd2",
            "stride": 2,
            "fibres": "/afv",
            "roi": [1, 8, 0, 8, 0, 8],
        },
        caps_cpu,
    )
    assert {"BOUNDED_PREDICTOR", "BOUNDED_STRIDE", "BOUNDED_FIBRES", "BOUNDED_SPACING", "BOUNDED_ALIGNMENT"} <= {
        e.code for e in res_b.errors
    }

    # original_flattening rules
    orig_r = recipes.get_recipe("ct.run.qual-v2.original")
    res_orig = recipes.validate_recipe(orig_r, {"source": "/ct", "surface_output": "tifxyz"}, caps_cpu)
    assert {"ORIGINAL_TIFXYZ_CONFLICT", "FLATTENING_CONFIG_REQUIRED"} <= {e.code for e in res_orig.errors}

    # direct_tifxyz non-linux worker
    caps_darwin = base.Capabilities(
        "/bin/python", "/bin/wf", cuda_available=False, runtime_profiles={"linux": {"platform": "darwin"}}
    )
    tif_r = recipes.get_recipe("ct.run.qual-v2.tifxyz")
    assert "RUNTIME_PLATFORM" in {e.code for e in recipes.validate_recipe(tif_r, {"source": "/ct"}, caps_darwin).errors}

    # export_flattening rules
    exp_slim = recipes.get_recipe("export.sheets.slim.sheet")
    res_exp = recipes.validate_recipe(
        exp_slim,
        {"source": "/ct", "output": "/o", "flattening_method": "original", "field_config": "/fc", "mesh_bundle": "/mb"},
        caps_cpu,
    )
    assert {"FLATTENING_MIX", "LEVELS_REQUIRED", "INPUT_CONFLICT", "FLATTENING_CONFIG_REQUIRED"} <= {
        e.code for e in res_exp.errors
    }
    res_exp2 = recipes.validate_recipe(
        exp_slim, {"source": "/ct", "output": "/o", "mesh_bundle": "/mb", "levels": [1.0]}, caps_cpu
    )
    assert "LEVELS_FORBIDDEN" in {e.code for e in res_exp2.errors}

    # range_bounds rules
    rng_r = recipes.get_recipe("range.extract")
    assert "RANGE_ORDER" in {
        e.code
        for e in recipes.validate_recipe(
            rng_r, {"config": "/c", "output": "/o", "w_range": ["5", "2"]}, caps_cpu
        ).errors
    }
    assert "RANGE_DECIMAL" in {
        e.code
        for e in recipes.validate_recipe(
            rng_r, {"config": "/c", "output": "/o", "w_range": ["bad", "2"]}, caps_cpu
        ).errors
    }
    assert "RANGE_BOUNDS" in {
        e.code
        for e in recipes.validate_recipe(rng_r, {"config": "/c", "output": "/o", "w_range": ["1"]}, caps_cpu).errors
    }

    # uvw rules
    uvw_r = recipes.get_recipe("export.uvw")
    res_uvw = recipes.validate_recipe(
        uvw_r,
        {
            "field_config": "/fc",
            "reference_sheet": "/rs",
            "source": "/ct",
            "output": "/o",
            "levels": [],
            "canvas_samples": 1,
            "workers": 9,
        },
        caps_cpu,
    )
    assert {"UVW_LEVELS", "UVW_CANVAS", "UVW_WORKERS"} <= {e.code for e in res_uvw.errors}

    # constant_sheet.flatten & admin.tifxyz_build
    cs_r = recipes.get_recipe("constant_sheet.flatten")
    assert "APPRUN_REQUIRED" in {
        e.code for e in recipes.validate_recipe(cs_r, {"prepared": "/p", "output": "/o"}, caps_cpu).errors
    }
    tb_r = recipes.get_recipe("admin.tifxyz_build")
    assert "CUDA_UNAVAILABLE" in {
        e.code for e in recipes.validate_recipe(tb_r, {"backend": "cuda", "output": "/o"}, caps_cpu).errors
    }

    # recipe_payload for tifxyz_build, patch_continue, prepared_mesh, and spiral operation
    p_tb = recipes.recipe_payload(tb_r)
    assert p_tb["parameters"]["properties"]["compiler"]["readOnly"] is True
    p_pc = recipes.recipe_payload(recipes.get_recipe("patch.continue"))
    assert p_pc["parameters"]["properties"]["source_identity_sha256"]["pattern"] == "^[0-9a-f]{64}$"
    p_pm = recipes.recipe_payload(recipes.get_recipe("prepared.mesh"))
    if "then_flatten" in p_pm["parameters"]["properties"]:
        assert p_pm["parameters"]["properties"]["then_flatten"]["type"] == "boolean"

    # Spiral readOnly check in recipe_payload with mocked SPIRAL_OPERATIONS & adapter
    fake_adapter = SimpleNamespace(
        contract={"contract_version": "v1"},
        parameter_schema=lambda: {
            "type": "object",
            "properties": {"cache": {"type": "string"}, "resume": {"type": "boolean"}},
            "required": [],
        },
    )
    monkeypatch.setattr(recipes, "SPIRAL_OPERATIONS", {"wf.calibrate_spiral"})
    monkeypatch.setattr(recipes, "get_adapter", lambda op: fake_adapter)
    spiral_r = recipes.Recipe("spiral.test", "Spiral", "wf.calibrate_spiral", "range", "desc")
    sp = recipes.recipe_payload(spiral_r)
    assert sp["parameters"]["properties"]["cache"]["readOnly"] is True
    assert sp["parameters"]["properties"]["resume"]["readOnly"] is True


# ---------------------------------------------------------------------------
# field_rules.py
# ---------------------------------------------------------------------------


def test_field_rules_scroll_winding_long_pairs_mps_and_spiral():
    assert field_rules.local_devices(["cuda:0", " ", "cpu"]) == ["cuda:0", "cpu"]
    assert field_rules.local_devices("cpu, cuda:1") == ["cpu", "cuda:1"]
    assert field_rules.local_devices(123) is None

    assert field_rules.winding_surface({"surface_model": "winding-surface"}) is True
    assert field_rules.winding_surface({"surface_model": "lasagna"}) is False
    assert field_rules.winding_surface({"winding_tiles": "/tiles"}) is True

    # scroll_plan model issues
    assert "LASAGNA_INPUT_REQUIRED" in {
        i.code for i in field_rules.field_rule_issues("wf.scroll_plan", {"surface_model": "lasagna"})
    }
    assert "WINDING_REQUIRED" in {
        i.code
        for i in field_rules.field_rule_issues(
            "wf.scroll_plan",
            {"surface_model": "lasagna", "coarse": "/c", "lasagna_input": "/l", "winding_tile_size": 128},
        )
    }
    assert "WINDING_LASAGNA_CONFLICT" in {
        i.code
        for i in field_rules.field_rule_issues(
            "wf.scroll_plan", {"surface_model": "winding-surface", "lasagna_downsample": 2}
        )
    }
    assert "WINDING_TILES_CONFLICT" in {
        i.code
        for i in field_rules.field_rule_issues(
            "wf.scroll_plan",
            {"surface_model": "winding-surface", "winding_tiles": "/t", "winding_model_path": "/m"},
        )
    }
    assert "WINDING_TILE_SIZE" in {
        i.code
        for i in field_rules.field_rule_issues(
            "wf.scroll_plan",
            {"surface_model": "winding-surface", "winding_tile_size": 64, "winding_tile_stride": 64},
        )
    }
    assert (
        field_rules.field_rule_issues(
            "wf.scroll_plan", {"surface_model": "winding-surface", "winding_tile_size": 128, "winding_tile_stride": 64}
        )
        == []
    )

    # _long_pair_issues
    assert [i.code for i in field_rules._long_pair_issues({"fibre_long_lags_um": [10.0, 5.0]})] == ["LONG_PAIR_LAGS"]
    assert [
        i.code for i in field_rules._long_pair_issues({"fibre_long_lags_um": [5.0, 10.0], "fibre_long_weight": 0})
    ] == ["LONG_PAIR_WEIGHT"]
    assert [
        i.code for i in field_rules._long_pair_issues({"fibre_long_lags_um": [5.0, 10.0], "fibre_long_weight": 1.0})
    ] == ["LONG_PAIR_SCOPE"]
    assert (
        field_rules._long_pair_issues(
            {"fibre_long_lags_um": [5.0, 10.0], "fibre_long_weight": 1.0, "field_coarse_factor": 4}
        )
        == []
    )

    # field_local_devices MPS unavailable
    caps = base.Capabilities("/bin/python", "/bin/wf", cuda_available=False, mps_available=False)
    mps_issues = field_rules.field_rule_issues(
        "wf.run", {"field_coarse_factor": 2, "field_colours": 8, "field_local_devices": "mps"}, caps
    )
    assert "ACCELERATOR_UNAVAILABLE" in {i.code for i in mps_issues}

    # export_run_issues stages != all
    assert "EXPORT_RUN_FIXED" in {
        i.code for i in field_rules.export_run_issues({"run": "run:1", "levels": [1.0], "stages": "mesh"})
    }

    # surface_rule_issues for spiral & cut_range
    assert {i.code for i in field_rules.surface_rule_issues("wf.correct_field", {"turns": [5, 2]})} == {
        "FIELD_REQUIRED",
        "CORRECTION_INPUT",
        "TURN_ORDER",
    }
    assert (
        field_rules.surface_rule_issues("wf.correct_field", {"config": "/c", "fibres_afv": "/f", "turns": [1, 3]}) == []
    )
    assert [i.code for i in field_rules.surface_rule_issues("wf.cut_range", {"z_samples": 1, "overlap_ticks": -1})] == [
        "CUT_LIMIT",
        "CUT_LIMIT",
    ]


# ---------------------------------------------------------------------------
# publications.py
# ---------------------------------------------------------------------------


def test_publications_classification_discovery_verify_and_observe(tmp_path, monkeypatch):
    # _valid_shape & _classify edge cases
    assert publications._classify("RUN.json", {"status": "  ", "config": {}, "stages": {}}) == "unknown_receipt"
    assert publications._classify("FIELD.json", {"status": "FIELD_READY", "geometry": {}}) == "field_receipt"
    assert publications._classify("READY.json", {"status": "OK"}) == "tifxyz_marker"
    assert publications._classify("OTHER.json", {"status": "COMPLETE", "config": {}, "stages": {}}) == "run_receipt"
    assert (
        publications._classify("OTHER.json", {"status": "FIELD_READY", "geometry": {}, "checkpoint_sha256": "a" * 64})
        == "field_receipt"
    )
    assert publications._classify("OTHER.json", {"unrelated": 1}) == "unknown_receipt"

    # _read_candidate: symlink, OSError, oversized, invalid JSON, spiral & range receipts
    ws = tmp_path / "ws"
    ws.mkdir()
    real_f = tmp_path / "real.json"
    real_f.write_text('{"status": "OK"}')
    (ws / "READY.json").symlink_to(real_f)
    assert publications._read_candidate(ws / "READY.json", ws) is None
    (ws / "READY.json").unlink()

    (ws / "SHEET.json").write_bytes(b"\xff\xfe not-json")
    bad_pub = publications._read_candidate(ws / "SHEET.json", ws)
    assert bad_pub is not None and bad_pub.kind == "unparsed_receipt" and bad_pub.verified is False

    # Oversized receipt
    (ws / "ATLAS.json").write_text('{"files": []}')
    monkeypatch.setattr(publications, "MAX_RECEIPT_BYTES", 2)
    big_pub = publications._read_candidate(ws / "ATLAS.json", ws)
    assert big_pub is not None and big_pub.verified is False and "budget" in (big_pub.reason or "")
    monkeypatch.setattr(publications, "MAX_RECEIPT_BYTES", 64 << 20)

    # OSError during read
    orig_read = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (_ for _ in ()).throw(OSError("perm")) if self.name == "ATLAS.json" else orig_read(self),
    )
    assert publications._read_candidate(ws / "ATLAS.json", ws) is None
    monkeypatch.setattr(Path, "read_bytes", orig_read)

    # Verified spiral_calibration, field_correction, spiral_turns, range_pieces
    (ws / "SPIRAL-CALIBRATION.json").write_text(
        json.dumps({"schema": "winding-spiral-calibration-v1", "settings": {}, "umbilicus": {}, "apply_estimates": {}})
    )
    (ws / "CORRECTION.json").write_text(
        json.dumps(
            {"schema": "winding-field-correction-v1", "status": "GAIN", "binding": {}, "score": 1.0, "sha256": "a" * 64}
        )
    )
    (ws / "SPIRAL.json").write_text(
        json.dumps(
            {
                "status": "SPIRAL_READY",
                "version": "spiral-grid-v1",
                "recipe_sha256": "a" * 64,
                "turns_requested": [0, 0],
                "turns_written": 1,
                "per_turn": [{}],
            }
        )
    )
    (ws / "PIECES.json").write_text(
        json.dumps({"schema": "winding-range-pieces-v1", "status": "PIECES_READY", "faces": 10, "pieces": []})
    )
    for fname in ("SPIRAL-CALIBRATION.json", "CORRECTION.json", "SPIRAL.json", "PIECES.json"):
        pub = publications._read_candidate(ws / fname, ws)
        assert pub is not None and pub.verified is True

    # discover on non-existent dir, skipped dirs, dotfiles, symlinks, and iterdir OSError
    assert publications.discover(tmp_path / "missing") == []
    (ws / ".hidden").mkdir()
    (ws / "cache").mkdir()
    (ws / "sub").mkdir()
    (ws / "sub/READY.json").write_text(json.dumps({"status": "OK"}))
    found = publications.discover(ws)
    assert any(p.relative_path == "sub/READY.json" for p in found)

    orig_iterdir = Path.iterdir
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda self: (_ for _ in ()).throw(OSError("denied")) if self.name == "sub" else orig_iterdir(self),
    )
    assert isinstance(publications.discover(ws), list)
    monkeypatch.setattr(Path, "iterdir", orig_iterdir)

    # verify() safe vs unsafe relative path
    p_ok = base.Publication("sub/RUN.json", "a" * 64, 10, "run_receipt", None, True)
    assert publications.verify(p_ok).verified is True
    p_abs = base.Publication("/etc/passwd", "a" * 64, 10, "run_receipt", None, True)
    assert publications.verify(p_abs).verified is False
    p_dot = base.Publication("../escape.json", "a" * 64, 10, "run_receipt", None, True)
    assert publications.verify(p_dot).verified is False

    # _load invalid JSON returns None
    bad_json = ws / "BROKEN.json"
    bad_json.write_text("{bad")
    assert publications._load(bad_json) is None

    # observe_workspace: scroll delegation + execution/numerical/publication states
    scroll_adapter = base.OperationAdapter({"operation_id": "wf.scroll_plan", "parameters": {}})
    scroll_obs = publications.observe_workspace(ws, scroll_adapter, {"exit_code": 1, "parameters": {}})
    assert scroll_obs.execution_state == "FAILED" and scroll_obs.requested_goal == "wf.scroll_plan"

    for status_val, expected_exec in (
        ("STARTING", "RUNNING"),
        ("PAUSED", "PAUSED"),
        ("PARTIAL", "PARTIAL"),
        ("BLOCKED", "BLOCKED"),
        ("CUSTOM_STATE", "CUSTOM_STATE"),
    ):
        d = tmp_path / f"obs-{status_val}"
        d.mkdir()
        (d / "RUN.json").write_text(json.dumps({"status": status_val, "config": {}, "stages": {}}))
        res = publications.observe_workspace(d, None, {"status": "RUNNING" if status_val == "STARTING" else "DONE"})
        assert res.execution_state == expected_exec

    # publication_state PENDING when RUNNING and no publications
    d_pend = tmp_path / "obs-pending"
    d_pend.mkdir()
    (d_pend / "RUN.json").write_text(json.dumps({"status": "RUNNING"}))
    # Remove RUN.json from discover by simulating no recognized publications? No, RUN.json without config/stages is UNVERIFIED;
    # test PENDING when FIELD.json is absent and attempt is RUNNING with empty dir -> NONE;
    # when status is RUNNING via mocked _load and discover=[] -> PENDING
    monkeypatch.setattr(publications, "discover", lambda *a, **k: [])
    res_pend = publications.observe_workspace(d_pend, None, {"status": "RUNNING"})
    assert res_pend.publication_state == "PENDING"
    monkeypatch.undo()

    # FIELD.json PAUSED -> INCOMPLETE, GLOBAL_RESIDUAL.json True -> VERIFIED, False -> NOT_CONVERGED
    d_num = tmp_path / "obs-num"
    d_num.mkdir()
    (d_num / "FIELD.json").write_text(json.dumps({"status": "PAUSED", "geometry": {}}))
    assert publications.observe_workspace(d_num, None, {}).numerical_state == "INCOMPLETE"
    (d_num / "GLOBAL_RESIDUAL.json").write_text(json.dumps({"global_converged": True}))
    assert publications.observe_workspace(d_num, None, {}).numerical_state == "VERIFIED"
    (d_num / "GLOBAL_RESIDUAL.json").write_text(json.dumps({"global_converged": False}))
    assert publications.observe_workspace(d_num, None, {}).numerical_state == "NOT_CONVERGED"


# ---------------------------------------------------------------------------
# generic.py
# ---------------------------------------------------------------------------


def test_generic_validation_and_compilation_edges():
    contract = {
        "operation_id": "wf.prepared_build",
        "invocation": ["prepared", "build"],
        "execution": "console",
        "positionals": ["action", "targets"],
        "options": ["choice", "flt", "ints", "strs", "pth", "txt", "flag_false", "opt_bool"],
        "parameters": {
            "action": {"dest": "action", "required": True, "default": "build", "option_strings": []},
            "targets": {"dest": "targets", "value_kind": "list", "option_strings": [], "required": True},
            "choice": {"dest": "choice", "choices": ["a", "b"], "flag": "--choice", "option_strings": ["--choice"]},
            "flt": {"dest": "flt", "value_kind": "float", "flag": "--flt", "option_strings": ["--flt"]},
            "ints": {
                "dest": "ints",
                "value_kind": "int_list",
                "nargs": 2,
                "flag": "--ints",
                "option_strings": ["--ints"],
            },
            "strs": {"dest": "strs", "value_kind": "list", "flag": "--strs", "option_strings": ["--strs"]},
            "pth": {"dest": "pth", "value_kind": "path", "flag": "--pth", "option_strings": ["--pth"]},
            "txt": {"dest": "txt", "value_kind": "string", "flag": "--txt", "option_strings": ["--txt"]},
            "flag_false": {
                "dest": "flag_false",
                "value_kind": "bool",
                "action": "storefalse",
                "flag": "--no-x",
                "option_strings": ["--no-x"],
            },
            "opt_bool": {
                "dest": "opt_bool",
                "value_kind": "bool",
                "action": "booleanoptional",
                "flag": "--opt",
                "option_strings": ["--opt", "--no-opt"],
            },
        },
    }
    adapter = base.OperationAdapter(contract)

    # Non-dict request -> INVALID_BODY
    assert [e.code for e in generic.validate_parameters(adapter, "bad").errors] == ["INVALID_BODY"]

    # _validate_one None return
    errs: list[base.Issue] = []
    assert generic._validate_one("x", {}, None, errs) is None and not errs

    # Trigger INVALID_CHOICE, float/int_list/list/path/string errors, while omitting `action` on prepared
    res = generic.validate_parameters(
        adapter,
        {
            "targets": ["t1"],
            "choice": "z",
            "flt": float("nan"),
            "ints": [1, "bad"],
            "strs": [123],
            "pth": "   ",
            "txt": 999,
        },
    )
    codes = {e.code for e in res.errors}
    assert {"INVALID_CHOICE", "INVALID_TYPE", "INVALID_PATH"} <= codes
    assert "MISSING_PARAMETER" not in codes

    # NUL byte in path
    res_nul = generic.validate_parameters(adapter, {"targets": ["t1"], "pth": "/a\x00b"})
    assert "INVALID_PATH" in {e.code for e in res_nul.errors}

    # _format_scalar for bool & float
    assert generic._format_scalar(True) == "true"
    assert generic._format_scalar(False) == "false"
    assert generic._format_scalar(1.5) == "1.5"

    # compile_parameters missing required parameter raises ValueError
    with pytest.raises(ValueError, match="missing required parameter: targets"):
        generic.compile_parameters(adapter, {}, "ns")

    # compile_parameters with positional list, storefalse (False & True), booleanoptional (True & False)
    cmd1 = generic.compile_parameters(adapter, {"targets": ["a", "b"], "flag_false": False, "opt_bool": True}, "ns")
    assert cmd1.argv == ["winding-field", "prepared", "build", "a", "b", "--no-x", "--opt"]
    cmd2 = generic.compile_parameters(adapter, {"targets": ["a"], "flag_false": True, "opt_bool": False}, "ns")
    assert cmd2.argv == ["winding-field", "prepared", "build", "a", "--no-opt"]

    # wf.scroll_surface uses effective["plan"] as output_path
    ss_adapter = base.OperationAdapter(
        {
            "operation_id": "wf.scroll_surface",
            "invocation": ["scroll", "surface"],
            "positionals": ["plan"],
            "options": [],
            "parameters": {"plan": {"dest": "plan", "value_kind": "path", "required": True, "option_strings": []}},
        }
    )
    ss_cmd = generic.compile_parameters(ss_adapter, {"plan": "/runs/plan1"}, "ns")
    assert ss_cmd.output_path == "/runs/plan1"


# ---------------------------------------------------------------------------
# mesh_extract.py & native_mesh.py
# ---------------------------------------------------------------------------


def test_mesh_extract_and_native_mesh_error_branches(tmp_path, monkeypatch):
    # mesh_extract._read_bound: oversized regular file (> limit) and hash mismatch
    f = tmp_path / "f.bin"
    f.write_bytes(b"hello")
    with pytest.raises(ValueError, match="bounded regular file"):
        mesh_extract._read_bound(f, limit=2)
    with pytest.raises(ValueError, match="hash differs"):
        mesh_extract._read_bound(f, expected="0" * 64)

    # _checkpoint_lease: dir lock & replaced lock
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / ".writer.lock").mkdir()
    with pytest.raises(ValueError, match="regular file"):
        with mesh_extract._checkpoint_lease(ckpt_dir / "ckpt.json"):
            pass
    (ckpt_dir / ".writer.lock").rmdir()
    lock_file = ckpt_dir / ".writer.lock"
    lock_file.write_bytes(b"")
    with mesh_extract._checkpoint_lease(ckpt_dir / "ckpt.json") as check:
        lock_file.unlink()
        lock_file.write_bytes(b"new-inode")
        with pytest.raises(ValueError, match="writer lease changed"):
            check()

    # _BoundSource.__getattr__
    bs = mesh_extract._BoundSource(SimpleNamespace(identity={"a": 1}, shape=(2, 2, 2)), {"b": 2}, lambda: None)
    assert bs.shape == (2, 2, 2)

    # _resume_stop error branches
    out = tmp_path / "mesh_out"
    out.mkdir()
    stop_f = out / "STOP"
    stop_f.write_text("stop")
    # Hardlinked STOP -> st_nlink != 1
    os.link(stop_f, out / "STOP_HARDLINK")
    with pytest.raises(ValueError, match="owned regular file"):
        mesh_extract._resume_stop(out, bs, {})
    (out / "STOP_HARDLINK").unlink()

    # Directory .mesh.lock
    (out / ".mesh.lock").mkdir()
    with pytest.raises(ValueError, match="mesh writer lease must be a regular file"):
        mesh_extract._resume_stop(out, bs, {})
    (out / ".mesh.lock").rmdir()
    (out / ".mesh.lock").write_bytes(b"")

    # Symlink mesh.sqlite & mismatched binding & changed STOP during validate
    geom = {"origin_xyz": [0, 0, 0], "spacing_xyz": [1, 1, 1], "shape_zyx": [2, 2, 2]}
    cfg = {"geometry": geom, "levels": [0.0], "execution": {"tile": 2}}
    binding = {
        "schema": "winding-mesh-db-v1",
        "metadata": geom,
        "identity": {"source": bs.identity, "levels": [0.0], "tile": 2},
    }
    (out / "RUN.json").write_text(json.dumps(binding))
    real_db = tmp_path / "real.sqlite"
    real_db.write_bytes(b"")
    (out / "mesh.sqlite").symlink_to(real_db)
    with pytest.raises(ValueError, match="mesh database must be a regular file"):
        mesh_extract._resume_stop(out, bs, cfg)
    (out / "mesh.sqlite").unlink()

    with sqlite3.connect(out / "mesh.sqlite") as db:
        db.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO meta VALUES('binding', ?)", (json.dumps({"different": True}),))
    with pytest.raises(ValueError, match="database binding differs"):
        mesh_extract._resume_stop(out, bs, cfg)

    with sqlite3.connect(out / "mesh.sqlite") as db:
        db.execute("UPDATE meta SET value=? WHERE key='binding'", (json.dumps(binding),))

    class _MutatingSource:
        identity = bs.identity

        def validate(self):
            stop_f.write_text("changed-during-validate")

    with pytest.raises(ValueError, match="STOP changed during resume"):
        mesh_extract._resume_stop(out, _MutatingSource(), cfg)

    # run_mesh config errors
    bad_cfg = tmp_path / "cfg_no_field.json"
    bad_cfg.write_text(json.dumps({"schema": "winding-surfaces-v1", "levels": [0.0], "geometry": geom}))
    with pytest.raises(ValueError, match="frozen field configuration"):
        mesh_extract.run_mesh(bad_cfg, tmp_path / "o1")

    chunks_cfg = tmp_path / "cfg_chunks.json"
    chunks_cfg.write_text(
        json.dumps(
            {
                "schema": "winding-surfaces-v1",
                "levels": [0.0],
                "geometry": geom,
                "field": {"kind": "chunks", "path": str(ckpt_dir / "ckpt.json")},
            }
        )
    )
    with pytest.raises(ValueError, match="must not modify source checkpoint directory"):
        mesh_extract.run_mesh(chunks_cfg, ckpt_dir / "sub_out")

    zarr_extra_cfg = tmp_path / "cfg_zarr_extra.json"
    zarr_extra_cfg.write_text(
        json.dumps(
            {
                "schema": "winding-surfaces-v1",
                "levels": [0.0],
                "geometry": geom,
                "field": {"kind": "zarr", "path": str(f), "sha256": _sha_bytes(b"hello"), "extra": 1},
            }
        )
    )
    with pytest.raises(ValueError, match="local stream descriptor path and sha256"):
        mesh_extract.run_mesh(zarr_extra_cfg, tmp_path / "o2")

    bad_cache_desc = tmp_path / "stream_desc.json"
    bad_cache_raw = json.dumps({"geometry": geom, "cache": {"bad_key": 1}}).encode()
    bad_cache_desc.write_bytes(bad_cache_raw)
    zarr_cache_cfg = tmp_path / "cfg_zarr_cache.json"
    zarr_cache_cfg.write_text(
        json.dumps(
            {
                "schema": "winding-surfaces-v1",
                "levels": [0.0],
                "geometry": geom,
                "field": {"kind": "zarr", "path": str(bad_cache_desc), "sha256": _sha_bytes(bad_cache_raw)},
            }
        )
    )
    with pytest.raises(ValueError, match="invalid stream cache budgets"):
        mesh_extract.run_mesh(zarr_cache_cfg, tmp_path / "o3")

    # mesh_extract.main exit codes (2 for ImportError, 1 for RuntimeError, 0 for success)
    monkeypatch.setattr(mesh_extract, "run_mesh", lambda *a, **k: (_ for _ in ()).throw(ImportError("no mod")))
    assert mesh_extract.main(["--config", str(bad_cfg), "--output", str(out)]) == 2
    monkeypatch.setattr(mesh_extract, "run_mesh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert mesh_extract.main(["--config", str(bad_cfg), "--output", str(out)]) == 1
    monkeypatch.setattr(mesh_extract, "run_mesh", lambda *a, **k: {"status": "MESH_READY"})
    assert mesh_extract.main(["--config", str(bad_cfg), "--output", str(out)]) == 0

    # native_mesh.binary() relative path & STUDIO_TEST_ENGINE fallback
    monkeypatch.setenv("STUDIO_MESH_ENGINE", "relative/bin")
    with pytest.raises(ValueError, match="absolute path"):
        native_mesh.binary()
    fake_exe = tmp_path / "sprezzatura-mesh"
    fake_exe.write_bytes(b"#!/bin/sh\n")
    monkeypatch.delenv("STUDIO_MESH_ENGINE", raising=False)
    monkeypatch.setenv("STUDIO_TEST_ENGINE", str(tmp_path / "sprezzatura-native"))
    assert native_mesh.binary() == fake_exe

    # native_mesh.load_surface_config error branches
    for idx, (doc, pattern) in enumerate(
        [
            ({"schema": "wrong"}, "Invalid surface schema"),
            (
                {"schema": "winding-surfaces-v1", "execution": {"tile": 0}, "levels": [0.0], "geometry": geom},
                "Invalid mesh budget",
            ),
            ({"schema": "winding-surfaces-v1", "levels": [], "geometry": geom}, "Invalid levels"),
            (
                {
                    "schema": "winding-surfaces-v1",
                    "levels": [0.0],
                    "geometry": {"origin_xyz": [0, 0, 0], "spacing_xyz": [1, 1, 1], "shape_zyx": [1, 2, 2]},
                },
                "Invalid mesh geometry",
            ),
        ]
    ):
        p = tmp_path / f"surf-bad-{idx}.json"
        p.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=pattern):
            native_mesh.load_surface_config(p)

    # native_mesh.FieldSource errors (npy dtype, oversized ckpt, bad ckpt geom, unsupported kind, bad chunk extent, hash mismatch)
    bad_npy = tmp_path / "bad.npy"
    np.save(bad_npy, np.zeros((2, 2, 2), dtype=np.int32))
    with pytest.raises(ValueError, match="Unexpected array shape or dtype"):
        native_mesh.FieldSource(
            {"kind": "npy", "path": str(bad_npy), "sha256": digests.file_sha256(bad_npy)}, geom, cache_bytes=1024
        )

    with pytest.raises(ValueError, match="Unsupported field source"):
        native_mesh.FieldSource(
            {"kind": "bogus", "path": str(bad_npy), "sha256": digests.file_sha256(bad_npy)}, geom, cache_bytes=1024
        )

    with pytest.raises(ValueError, match="Field source changed"):
        native_mesh.FieldSource({"kind": "npy", "path": str(bad_npy), "sha256": "0" * 64}, geom, cache_bytes=1024)

    big_ckpt = tmp_path / "big_ckpt.json"
    with big_ckpt.open("wb") as fh:
        fh.truncate((32 << 20) + 1)
    monkeypatch.setattr(native_mesh, "file_sha256", lambda p: "a" * 64 if p == big_ckpt else digests.file_sha256(p))
    with pytest.raises(ValueError, match="Oversized checkpoint"):
        native_mesh.FieldSource({"kind": "chunks", "path": str(big_ckpt), "sha256": "a" * 64}, geom, cache_bytes=1024)
    monkeypatch.setattr(native_mesh, "file_sha256", digests.file_sha256)

    ckpt_bad_geom = tmp_path / "ckpt_bad_geom.json"
    ckpt_bad_geom.write_text(json.dumps({"shape": [9, 9, 9], "identity": {"source_identity": {"geometry": geom}}}))
    with pytest.raises(ValueError, match="Invalid checkpoint geometry"):
        native_mesh.FieldSource(
            {"kind": "chunks", "path": str(ckpt_bad_geom), "sha256": digests.file_sha256(ckpt_bad_geom)},
            geom,
            cache_bytes=1024,
        )

    # chunks read: bad chunk extent, missing chunk skipped, chunk hash mismatch
    ckpt_ok = tmp_path / "ckpt_ok.json"
    chunk_bin = tmp_path / "c0.bin"
    chunk_bin.write_bytes(b"payload")
    ckpt_doc = {
        "shape": [2, 2, 2],
        "chunk": 0,
        "chunks": {},
        "identity": {"source_identity": {"geometry": geom}},
    }
    ckpt_ok.write_text(json.dumps(ckpt_doc))
    fs = native_mesh.FieldSource(
        {"kind": "chunks", "path": str(ckpt_ok), "sha256": digests.file_sha256(ckpt_ok)}, geom, cache_bytes=1024
    )
    with pytest.raises(ValueError, match="Bad checkpoint extent"):
        fs.read((0, 0, 0), (2, 2, 2))

    ckpt_doc["chunk"] = 2
    ckpt_ok.write_text(json.dumps(ckpt_doc))
    fs2 = native_mesh.FieldSource(
        {"kind": "chunks", "path": str(ckpt_ok), "sha256": digests.file_sha256(ckpt_ok)}, geom, cache_bytes=1024
    )
    phi_z, val_z = fs2.read((0, 0, 0), (2, 2, 2))
    assert phi_z.shape == (2, 2, 2) and not val_z.any()

    ckpt_doc["chunks"] = {"0-0-0": {"path": "c0.bin", "bytes": len(b"payload"), "sha256": "0" * 64}}
    ckpt_ok.write_text(json.dumps(ckpt_doc))
    fs3 = native_mesh.FieldSource(
        {"kind": "chunks", "path": str(ckpt_ok), "sha256": digests.file_sha256(ckpt_ok)}, geom, cache_bytes=1024
    )
    with pytest.raises(ValueError, match="Checkpoint hash mismatch"):
        fs3.read((0, 0, 0), (2, 2, 2))

    # extract_mesh error branches: symlink output, resume mismatch, insufficient space, subprocess fail, stop after level, changed exe
    good_npy = tmp_path / "good.npy"
    np.save(good_npy, np.zeros((2, 2, 2), dtype=np.float32))
    src_npy = native_mesh.FieldSource(
        {"kind": "npy", "path": str(good_npy), "sha256": digests.file_sha256(good_npy)}, geom, cache_bytes=1024
    )
    sym_out = tmp_path / "sym_mesh_out"
    sym_out.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Unsafe output"):
        native_mesh.extract_mesh(
            src_npy, sym_out, [0.0], tile=2, level_batch=1, resume=False, stop=lambda: False, reserve_bytes=0
        )

    # Insufficient staging space
    with pytest.raises(ValueError, match="Insufficient staging space"):
        native_mesh.extract_mesh(
            src_npy,
            tmp_path / "o_space",
            [0.0],
            tile=2,
            level_batch=1,
            resume=False,
            stop=lambda: False,
            reserve_bytes=1 << 60,
        )

    # Resume with changed RUN.json identity
    res_dir = tmp_path / "o_resume"
    res_dir.mkdir()
    (res_dir / ".mesh.lock").write_bytes(b"")
    (res_dir / "RUN.json").write_text('{"different": true}')
    with pytest.raises(ValueError, match="Changed mesh identity"):
        native_mesh.extract_mesh(
            src_npy, res_dir, [0.0], tile=2, level_batch=1, resume=True, stop=lambda: False, reserve_bytes=0
        )

    # Subprocess failure
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, stdout=b"", stderr=b"mesh-err")
    )
    with pytest.raises(ValueError, match="mesh-err"):
        native_mesh.extract_mesh(
            src_npy,
            tmp_path / "o_fail",
            [0.0],
            tile=2,
            level_batch=1,
            resume=False,
            stop=lambda: False,
            reserve_bytes=0,
        )

    # Stop triggered right after subprocess level extraction
    stop_calls = iter([False, True])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **k: (
            Path(args[3]).write_text("v 0 0 0\n"),
            subprocess.CompletedProcess(args, 0, stdout=b'{"faces": 1}', stderr=b""),
        )[1],
    )
    paused = native_mesh.extract_mesh(
        src_npy,
        tmp_path / "o_stop",
        [0.0],
        tile=2,
        level_batch=1,
        resume=False,
        stop=lambda: next(stop_calls),
        reserve_bytes=0,
    )
    assert paused["status"] == "CHECKPOINTED_STOP"

    # Executable changed during extract_mesh
    def mutate_exe(args, **k):
        Path(args[3]).write_text("v 0 0 0\n")
        fake_exe.write_bytes(b"#!/bin/sh\n# mutated\n")
        return subprocess.CompletedProcess(args, 0, stdout=b'{"faces": 1}', stderr=b"")

    monkeypatch.setattr(subprocess, "run", mutate_exe)
    with pytest.raises(ValueError, match="Changed mesh executable"):
        native_mesh.extract_mesh(
            src_npy, tmp_path / "o_mut", [0.0], tile=2, level_batch=1, resume=False, stop=lambda: False, reserve_bytes=0
        )


# ---------------------------------------------------------------------------
# base.py, native.py, stages.py, registry.py, module_receipts.py
# ---------------------------------------------------------------------------


def test_base_adapter_edges(tmp_path):
    mod_adapter = base.OperationAdapter(
        {
            "operation_id": "wf.custom_mod",
            "execution": "module",
            "module": "winding_field.mod",
            "invocation": [],
            "positionals": ["source"],
            "options": ["device", "output"],
            "parameters": {
                "source": {"dest": "source", "value_kind": "path", "required": True, "option_strings": []},
                "device": {
                    "dest": "device",
                    "value_kind": "string",
                    "flag": "--device",
                    "option_strings": ["--device"],
                },
                "output": {"dest": "output", "value_kind": "path", "flag": "--output", "option_strings": ["--output"]},
            },
        }
    )
    assert "source" in mod_adapter.input_schema()["properties"]
    assert mod_adapter.compatibility_rules() == []
    assert mod_adapter.coverage()["adapter"] == "OperationAdapter"

    caps_none = base.Capabilities(
        python_executable=None, cli_executable=None, cuda_available=False, mps_available=False, online=False
    )
    res = mod_adapter.preflight({"source": "https://example.com/ct", "device": "mps"}, caps_none)
    assert {"ACCELERATOR_UNAVAILABLE", "RUNTIME_UNAVAILABLE", "OFFLINE_REMOTE_SOURCE"} <= {e.code for e in res.errors}

    # workspace_policy existing (missing) and new (exists)
    mod_adapter.workspace_policy = "existing"
    res_ex = mod_adapter.preflight({"source": "/ct", "output": str(tmp_path / "nope")}, caps_none)
    assert "OUTPUT_MISSING" in {e.code for e in res_ex.errors}

    existing_dir = tmp_path / "already"
    existing_dir.mkdir()
    mod_adapter.workspace_policy = "new"
    res_new = mod_adapter.preflight({"source": "/ct", "output": str(existing_dir)}, caps_none)
    assert "OUTPUT_EXISTS" in {e.code for e in res_new.errors}


def test_native_edges(tmp_path):
    # _parse_json nesting limit (>= 128) and RecursionError
    with pytest.raises(ValueError, match="excessive JSON nesting"):
        native._parse_json(("[" * 130 + "]" * 130).encode())
    with pytest.raises(ValueError, match="excessive JSON nesting"):
        native._parse_json(("[" * 2000 + "]" * 2000).encode())

    # profile_ready KeyError / TypeError
    assert native.profile_ready({"native": {}}) is False
    assert native.profile_ready({"native": None}) is False

    # native_issue: NATIVE_OVERRIDE (and prefetch=False allowed) + NATIVE_VERIFY_BUDGET
    good_id = {
        "platform": "linux/amd64",
        "variant": "cuda",
        "image_id": "sha256:" + "a" * 64,
        "revision": "1" * 40,
        "sdk": {"sha256": "b" * 64},
        "native_verifier_sha256": "c" * 64,
        "sdk_inventory_sha256": "d" * 64,
        "native": {"status": "PASS", "revision": "1" * 40, "sdk_sha256": "b" * 64, "binary_sha256": "e" * 64},
    }
    ad_build = base.OperationAdapter({"operation_id": "wf.prepared_build", "parameters": {}})
    ad_build.runtime_identity = good_id
    assert (
        native.native_issue(ad_build, {"engine": "native", "config": "/c", "native_iterations": 10, "prefetch": False})
        is None
    )
    assert (
        native.native_issue(ad_build, {"engine": "native", "config": "/c", "extra_flag": 1}).code == "NATIVE_OVERRIDE"
    )

    ad_verify = base.OperationAdapter({"operation_id": "wf.prepared_verify", "parameters": {}})
    ad_verify.runtime_identity = good_id
    assert (
        native.native_issue(ad_verify, {"engine": "native", "config": "/c", "native_iterations": 10}).code
        == "NATIVE_VERIFY_BUDGET"
    )

    # _valid_metrics invalid axes
    bad_axes_cfg = tmp_path / "axes.json"
    bad_axes_cfg.write_text(json.dumps({"grid": {"shape_zyx": [0, 2, 2]}}))
    receipt_stub = {
        "verification": {"rtol": 1e-5, "fixed_storage_max_error": 0, "residual_l2": 0, "rhs_l2": 1},
        "relative_residual": 0,
        "residual_norm": 0,
        "energy": 0,
        "plan": {},
        "implementation_sha256": {},
    }
    assert native._valid_metrics(receipt_stub, bad_axes_cfg) is False

    # observe: missing native-source.json & receipt mismatch
    out = tmp_path / "nat_out"
    out.mkdir()
    stdout = tmp_path / "stdout.json"
    stdout.write_text(json.dumps({"generation_sha256": "a" * 64, "converged": True}))
    obs1 = native.observe(out, stdout, bad_axes_cfg, good_id, 0)
    assert obs1.execution_state == "FAILED" and "invalid native source" in (obs1.reason or "")

    (out / "native-source.json").write_text("{}")
    obs2 = native.observe(out, stdout, bad_axes_cfg, good_id, 0)
    assert obs2.execution_state == "FAILED"

    # bind_config error branches
    sym_cfg = tmp_path / "sym_cfg.json"
    sym_cfg.symlink_to(bad_axes_cfg)
    with pytest.raises(ValueError, match="bounded local prepared JSON"):
        native.bind_config({"config": {"path": str(sym_cfg)}})

    bad_schema_cfg = tmp_path / "bad_schema.json"
    bad_schema_cfg.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError, match="winding-field-run-v1"):
        native.bind_config({"config": {"path": str(bad_schema_cfg)}})

    bad_obs_cfg = tmp_path / "bad_obs.json"
    bad_obs_cfg.write_text(json.dumps({"schema": "winding-field-run-v1", "observations": {"target": {}}}))
    with pytest.raises(ValueError, match="target, weights and observed"):
        native.bind_config({"config": {"path": str(bad_obs_cfg)}})

    bad_res_cfg = tmp_path / "bad_res.json"
    bad_res_cfg.write_text(
        json.dumps(
            {
                "schema": "winding-field-run-v1",
                "observations": {
                    "target": {"path": "t.npy", "sha256": "not-sha"},
                    "weights": {"path": "w.npy", "sha256": "a" * 64},
                    "observed": {"path": "o.npy", "sha256": "a" * 64},
                },
            }
        )
    )
    t_f = tmp_path / "t.npy"
    t_f.write_bytes(b"x")
    with pytest.raises(ValueError, match="invalid prepared resource target"):
        native.bind_config(
            {
                "config": {"path": str(bad_res_cfg)},
                "target": {"path": str(t_f)},
                "weights": {"path": str(t_f)},
                "observed": {"path": str(t_f)},
            }
        )


def test_stages_registry_and_module_receipts_edges(tmp_path, monkeypatch):
    # stages.stage_host
    assert stages.stage_host("wf.prepare") == "wf.run"
    assert stages.stage_host("wf.nonexistent") is None

    # Execute stages.py in an isolated namespace with spiral + scroll_surface in contract
    fake_contract = SimpleNamespace(
        operations={
            "wf.scroll_surface": {},
            "wf.cut_range": {},
            "wf.correct_field": {},
            "wf.calibrate_spiral": {},
            "wf.extract_spiral": {},
        }
    )
    fake_path = tmp_path / "contract.json"
    fake_path.write_text("{}")
    monkeypatch.setattr(snapshot, "contract_path", lambda: fake_path)
    monkeypatch.setattr(snapshot, "load_contract", lambda: fake_contract)
    ns = runpy.run_path(stages.__file__)
    assert "wf.scroll_surface" in ns["STAGE_OPERATIONS"]["wf.scroll_plan"]
    assert "wf.cut_range" in ns["RUN_REFERENCES"]
    assert "wf.extract_spiral" in ns["RUN_REFERENCES"]
    assert ns["OPERATION_FORBIDDEN_PARAMETERS"]["wf.cut_range"] == {"cache", "resume"}

    # registry: PENDING coverage branch, Registry.get KeyError, Registry.operations()
    monkeypatch.undo()
    pending_adapter = registry.StudioAdapter({"operation_id": "wf.unwired_op", "parameters": {}})
    cov = pending_adapter.coverage()
    assert cov["implementation_status"] == "PENDING" and cov["endpoint"] == ""

    reg = registry.registry()
    with pytest.raises(KeyError, match="no adapter for wf.nope"):
        reg.get("wf.nope")
    assert isinstance(reg.operations(), dict) and "wf.run" in reg.operations()

    # module_receipts: _read empty/dir/changed-size, _file_sha empty/dir
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="invalid module file type or size"):
        module_receipts._read(empty, 100)
    with pytest.raises(ValueError, match="invalid continuation file"):
        module_receipts._file_sha(empty)

    nonempty = tmp_path / "nonempty.bin"
    nonempty.write_bytes(b"abc")
    real_fstat = os.fstat
    monkeypatch.setattr(
        os,
        "fstat",
        lambda fd: SimpleNamespace(st_mode=real_fstat(fd).st_mode, st_size=10),
    )
    with pytest.raises(ValueError, match="module file changed"):
        module_receipts._read(nonempty, 100)
