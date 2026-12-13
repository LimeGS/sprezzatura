"""A module's own verified output governs success, independently of legacy run receipts."""

import hashlib
import json

import pytest
from studio_adapters.module_receipts import PREDICATE_SOURCES
from studio_adapters.publications import observe_workspace
from studio_adapters.registry import registry

SOURCE = b'{"test":"source"}'
SOURCE_SHA = hashlib.sha256(SOURCE).hexdigest()


def write_accelerator(root):
    library = b"synthetic bytes for checksum tests"
    (root / "predicates.so").write_bytes(library)
    data = {
        "schema": "winding-field-tifxyz-accelerator-v1",
        "abi": 1,
        "max_rows": 65536,
        "backend": "cpu",
        "platform": {"machine": "x86_64", "system": "Linux"},
        "library": "predicates.so",
        "library_bytes": len(library),
        "library_sha256": hashlib.sha256(library).hexdigest(),
        "sources": PREDICATE_SOURCES,
        "compiler": {"command": ["/usr/bin/c++"], "version": "test"},
    }
    (root / "accelerator.json").write_text(json.dumps(data))
    return data


def observe(root, operation="wf.tifxyz_build", **changes):
    params = {
        "backend": "cpu",
        "compiler": "c++",
        "source_export": "/registered/export",
        "source_identity_sha256": SOURCE_SHA,
    }
    return (
        registry().get(operation).observe(root, {"status": "EXITED", "exit_code": 0, "parameters": params, **changes})
    )


def test_unbound_workspace_cannot_publish_a_module_from_its_files_alone(tmp_path):
    write_accelerator(tmp_path)
    observed = observe_workspace(tmp_path, None, {"status": "EXITED", "exit_code": 0})
    assert observed.execution_state == "EXITED"
    assert observed.publication_state == "NONE"
    assert not observed.publications


def test_run_receipts_still_apply_to_regular_jobs_only(tmp_path):
    (tmp_path / "RUN.json").write_text('{"status":"COMPLETE","config":{},"stages":{}}')
    assert observe(tmp_path, "wf.run").publication_state == "PUBLISHED"
    for op in ("wf.tifxyz_build", "wf.patch_continue"):
        result = observe(tmp_path, op)
        assert result.execution_state == "FAILED" and not result.publications


@pytest.mark.parametrize(
    "invalid",
    [
        {"abi": True},
        {"schema": "other"},
        {"backend": "cuda"},
        {"max_rows": 65536.0},
        {"library": "../predicates.so"},
        {"library_bytes": False},
        {"library_bytes": 50},
        {"library_sha256": "0" * 64},
        {"sources": {}},
        {"compiler": {"version": "x", "command": ["/usr/bin/unknown"]}},
        {"platform": {"system": "other", "machine": "x86_64"}},
        {"extra_key": True},
    ],
)
def test_malformed_accelerator(tmp_path, invalid):
    original = write_accelerator(tmp_path)
    (tmp_path / "accelerator.json").write_text(json.dumps(original | invalid))
    assert observe(tmp_path).publication_state == "UNVERIFIED"


def test_module_requires_complete_unmodified_regular_files(tmp_path):
    write_accelerator(tmp_path)
    assert observe(tmp_path).publication_state == "PUBLISHED"
    assert observe(tmp_path, exit_code=1).execution_state == "FAILED"
    assert observe(tmp_path, killed=True).execution_state == "FAILED"
    manifest = tmp_path / "accelerator.json"
    saved = manifest.read_bytes()
    manifest.write_bytes(b'{"abi":1,' + saved[1:])
    assert observe(tmp_path).execution_state == "FAILED"
    manifest.write_bytes(saved)
    for name in ("accelerator.json", "predicates.so"):
        path = tmp_path / name
        moved = path.rename(tmp_path / "other")
        assert observe(tmp_path).execution_state == "FAILED"
        path.symlink_to(moved)
        assert observe(tmp_path).execution_state == "FAILED"
        path.unlink()
        moved.rename(path)
    library = tmp_path / "predicates.so"
    library.write_bytes(b"x" * library.stat().st_size)
    assert observe(tmp_path).execution_state == "FAILED"


def test_patch_continuation_requires_final_root_receipt_and_matching_source(tmp_path):
    op = "wf.patch_continue"
    tile = {"directory": "tile-000000000-000000000", "rendering": {"CT_observed_pixels": 2}}
    data = {
        "status": "PATCHES_READY_DIAGNOSTIC",
        "physical_acceptance": False,
        "levels": [{"rendering": {"CT_observed_pixels": 2, "tiles": [tile]}}],
        "identity": {
            "continuation": {"source": "/registered/export", "identity_sha256": SOURCE_SHA, "tile_receipts": {}}
        },
        "files": {"SOURCE-IDENTITY.json": SOURCE_SHA},
        "raster_continuation": {"reused": 0, "rendered": 1},
    }
    nested = tmp_path / "patches"
    nested.mkdir()
    (nested / "PATCHES.json").write_text(json.dumps(data))
    assert observe(tmp_path, op).execution_state == "FAILED"
    path = tmp_path / "PATCHES.json"
    path.write_text(json.dumps(data))
    assert observe(tmp_path, op).execution_state == "FAILED"
    ledger = b"synthetic ledger"
    (tmp_path / "ct-chunks.sqlite").write_bytes(ledger)
    (nested / "SOURCE-IDENTITY.json").write_bytes(SOURCE)
    data["ct_ledger_sha256"] = hashlib.sha256(ledger).hexdigest()
    path.write_text(json.dumps(data))
    result = observe(tmp_path, op)
    assert result.publication_state == "PUBLISHED" and result.physical_review == "UNVALIDATED"
    assert [item.relative_path for item in result.publications] == ["PATCHES.json"]
    for tiles, pixels in [
        ([], 100),
        ("a", 2),
        ([tile], 100),
        ([tile, tile], 4),
        ([tile | {"rendering": {"CT_observed_pixels": True}}], 1),
        ([tile, {"directory": "tile-000000000-000000001", "rendering": {"CT_observed_pixels": -1}}], 1),
    ]:
        changed = {
            "levels": [{"rendering": {"CT_observed_pixels": pixels, "tiles": tiles}}],
            "raster_continuation": {"reused": 0, "rendered": len(tiles)},
        }
        path.write_text(json.dumps(data | changed))
        assert observe(tmp_path, op).publication_state == "UNVERIFIED"
    data["status"] = "PATCHES_EMPTY_DIAGNOSTIC"
    data["levels"][0]["rendering"]["CT_observed_pixels"] = 0
    tile["rendering"]["CT_observed_pixels"] = 0
    path.write_text(json.dumps(data))
    assert observe(tmp_path, op).publication_state == "PUBLISHED"
    for file in (nested / "SOURCE-IDENTITY.json", tmp_path / "ct-chunks.sqlite"):
        original = file.read_bytes()
        file.write_bytes(b"corrupt")
        assert observe(tmp_path, op).execution_state == "FAILED"
        file.write_bytes(original)
    data["identity"]["continuation"]["identity_sha256"] = "b" * 64
    path.write_text(json.dumps(data))
    assert observe(tmp_path, op).execution_state == "FAILED"
