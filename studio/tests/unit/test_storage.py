"""Path safety, payload budgets and SSRF policy."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from studio_api import storage
from studio_api.errors import ApiError


def test_traversal_is_rejected_even_if_the_target_exists(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret").write_text("x")
    for relative in ("../secret", "/etc/passwd", "a/../../secret"):
        with pytest.raises(ApiError) as error:
            storage.secure_join(root, relative, must_exist=True)
        assert error.value.code == "UNSAFE_PATH"


def test_nul_byte_is_rejected(tmp_path):
    with pytest.raises(ApiError):
        storage.secure_join(tmp_path, "a\x00b")


def test_symlink_inside_a_managed_root_is_rejected(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "real").mkdir()
    os.symlink(root / "real", root / "link")
    with pytest.raises(ApiError) as error:
        storage.secure_join(root, "link", must_exist=True)
    assert error.value.code == "SYMLINK_REJECTED"


def test_import_paths_outside_every_root_are_refused(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ApiError) as error:
        storage.secure_import_path([allowed], str(outside))
    assert error.value.code == "IMPORT_OUTSIDE_ROOTS"


def test_symlinked_import_payload_is_refused(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    target = allowed / "payload.bin"
    target.write_bytes(b"data")
    os.symlink(target, allowed / "alias.bin")
    with pytest.raises(ApiError) as error:
        storage.secure_import_path([allowed], str(allowed / "alias.bin"))
    assert error.value.code == "SYMLINK_REJECTED"


def test_object_npy_is_rejected_as_pickle_payload(tmp_path):
    path = tmp_path / "evil.npy"
    np.save(path, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ApiError) as error:
        storage.npy_header(path)
    assert error.value.code == "PICKLE_REJECTED"


def test_npz_member_traversal_is_rejected(tmp_path):
    import zipfile

    path = tmp_path / "evil.npz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../escape.npy", b"x")
    with pytest.raises(ApiError) as error:
        storage.npz_manifest(path)
    assert error.value.code == "UNSAFE_ARCHIVE"


def test_remote_urls_block_ssrf_targets():
    with pytest.raises(ApiError) as error:
        storage.validate_remote_url("http://127.0.0.1/data", ["127.0.0.1"])
    assert error.value.code == "SSRF_BLOCKED"
    with pytest.raises(ApiError) as error:
        storage.validate_remote_url("http://169.254.169.254/latest/meta-data", [])
    assert error.value.code == "SSRF_BLOCKED"
    with pytest.raises(ApiError) as error:
        storage.validate_remote_url("http://example.org/data", [])
    assert error.value.code == "INSECURE_REMOTE"
    with pytest.raises(ApiError):
        storage.validate_remote_url("file:///etc/passwd", [])


def test_file_digest_respects_the_budget(tmp_path):
    path = tmp_path / "big.bin"
    path.write_bytes(b"x" * 64)
    with pytest.raises(ApiError) as error:
        storage.file_sha256(path, limit=16)
    assert error.value.code == "PAYLOAD_TOO_LARGE"


def test_direct_zarr_preserves_dataset_and_global_calibration(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_PREVIEW_ROOTS", str(tmp_path))
    (tmp_path / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": [2, 3, 4], "dtype": "|u1"}))
    (tmp_path / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "datasets": [
                            {
                                "path": "",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [9, 9, 9]},
                                    {"type": "translation", "translation": [1, 2, 3]},
                                ],
                            }
                        ],
                        "coordinateTransformations": [{"type": "scale", "scale": [2, 2, 2]}],
                    }
                ]
            }
        )
    )
    metadata = storage.zarr_metadata(tmp_path)
    assert metadata["spacing_zyx"] == [18, 18, 18]
    assert metadata["origin_zyx"] == [2, 4, 6]


def test_zarr_dataset_cannot_escape_its_registered_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_PREVIEW_ROOTS", str(tmp_path))
    root = tmp_path / "root"
    root.mkdir()
    (root / ".zarray").write_text('{"shape":[2,2,2]}')
    (root / ".zattrs").write_text('{"multiscales":[{"datasets":[{"path":"../outside"}]}]}')
    with pytest.raises(ApiError) as error:
        storage.zarr_metadata(root)
    assert error.value.code == "UNSAFE_PATH"


def test_import_alias_is_a_controlled_rejection_not_valueerror(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    (root / "data").write_bytes(b"original")
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ApiError) as error:
        storage.secure_import_path([root], str(alias / "data"))
    assert error.value.status_code in (403, 422)


def test_tree_bytes_cache_hits_and_preserves_symlink_skipping(tmp_path, monkeypatch):
    from studio_api.services import storage_admin

    storage_admin.invalidate_tree_bytes_cache()
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "a.bin").write_bytes(b"12345")
    os.symlink(tree / "sub" / "a.bin", tree / "sub" / "link.bin")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "huge.bin").write_bytes(b"x" * 1024)
    os.symlink(outside, tree / "symdir")

    walks: list[str] = []
    real_walk = os.walk

    def counting_walk(top, *args, **kwargs):
        walks.append(os.fspath(top))
        return real_walk(top, *args, **kwargs)

    monkeypatch.setattr(os, "walk", counting_walk)

    assert storage_admin._tree_bytes(tree) == 5
    assert len(walks) == 1
    assert storage_admin._tree_bytes(tree) == 5
    assert len(walks) == 1


def test_tree_bytes_cache_invalidates_on_mtime_tag_bypass_and_explicit_call(tmp_path, monkeypatch):
    from studio_api.services import storage_admin

    storage_admin.invalidate_tree_bytes_cache()
    tree = tmp_path / "ws"
    sub = tree / "sub"
    sub.mkdir(parents=True)
    (sub / "a.bin").write_bytes(b"12345")

    walks = 0
    real_walk = os.walk

    def counting_walk(top, *args, **kwargs):
        nonlocal walks
        walks += 1
        return real_walk(top, *args, **kwargs)

    monkeypatch.setattr(os, "walk", counting_walk)

    assert storage_admin._tree_bytes(tree, cache_tag="v1") == 5
    assert walks == 1
    assert storage_admin._tree_bytes(tree, cache_tag="v1") == 5
    assert walks == 1

    # Adding a file inside a subdirectory changes the subdirectory mtime_ns
    (sub / "b.bin").write_bytes(b"6789012")
    st = sub.stat()
    os.utime(sub, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert storage_admin._tree_bytes(tree, cache_tag="v1") == 12
    assert walks == 2

    # Tag change forces re-walk even when directory mtime is unchanged
    assert storage_admin._tree_bytes(tree, cache_tag="v2") == 12
    assert walks == 3

    # use_cache=False bypasses and evicts the cached entry (active workspace behavior)
    assert storage_admin._tree_bytes(tree, use_cache=False, cache_tag="v2") == 12
    assert walks == 4
    assert storage_admin._tree_bytes(tree, cache_tag="v2") == 12
    assert walks == 5

    # Explicit invalidation by path or ancestor path evicts the entry
    storage_admin.invalidate_tree_bytes_cache(tree)
    assert storage_admin._tree_bytes(tree, cache_tag="v2") == 12
    assert walks == 6
    storage_admin.invalidate_tree_bytes_cache(tmp_path)
    assert storage_admin._tree_bytes(tree, cache_tag="v2") == 12
    assert walks == 7


def test_tree_bytes_cache_is_bounded_lru(tmp_path, monkeypatch):
    from studio_api.services import storage_admin

    storage_admin.invalidate_tree_bytes_cache()
    monkeypatch.setattr(storage_admin, "_TREE_BYTES_CACHE_MAX_ENTRIES", 3)

    dirs = []
    for idx in range(5):
        d = tmp_path / f"d{idx}"
        d.mkdir()
        (d / "f.bin").write_bytes(b"x" * (idx + 1))
        dirs.append(d)
        assert storage_admin._tree_bytes(d) == idx + 1

    assert len(storage_admin._TREE_BYTES_CACHE) == 3
    cached_keys = set(storage_admin._TREE_BYTES_CACHE.keys())
    assert cached_keys == {os.path.abspath(d) for d in dirs[-3:]}


def _write_zarr_v2_level(level_dir, *, shape=(4, 5, 6), chunks=(2, 2, 2), dtype="<u2"):
    level_dir.mkdir(parents=True, exist_ok=True)
    (level_dir / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": list(shape),
                "chunks": list(chunks),
                "dtype": dtype,
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "order": "C",
                "dimension_separator": ".",
            }
        )
    )


def test_array_info_accepts_valid_single_segment_levels(tmp_path):
    from studio_api.services import artifacts as artifacts_service

    store = tmp_path / "vol.zarr"
    _write_zarr_v2_level(store / "0", shape=(4, 5, 6), chunks=(2, 2, 2), dtype="<u2")
    _write_zarr_v2_level(store / "s0", shape=(2, 3, 4), chunks=(1, 1, 1), dtype="<f4")

    info_0 = artifacts_service.array_info(store, level="0")
    assert info_0["level"] == "0"
    assert info_0["shape_zyx"] == [4, 5, 6]
    assert info_0["chunks_zyx"] == [2, 2, 2]
    assert info_0["dtype"] == "<u2"
    assert set(info_0["levels"]) == {"0", "s0"}

    info_s0 = artifacts_service.array_info(store, level="s0")
    assert info_s0["level"] == "s0"
    assert info_s0["shape_zyx"] == [2, 3, 4]
    assert info_s0["dtype"] == "<f4"


def test_array_info_rejects_unsafe_levels_and_symlinks(tmp_path):
    from studio_api.services import artifacts as artifacts_service

    store = tmp_path / "store.zarr"
    _write_zarr_v2_level(store / "0", shape=(4, 4, 4))
    _write_zarr_v2_level(store / "a" / "b", shape=(2, 2, 2))
    outside = tmp_path / "outside.zarr"
    _write_zarr_v2_level(outside / "0", shape=(9, 8, 7), dtype="<f4")
    os.symlink(outside / "0", store / "escape_link")
    os.symlink(store / "0", store / "internal_link")

    for bad_level in (
        "",
        ".",
        "..",
        "../outside.zarr/0",
        str(outside / "0"),
        "a/b",
        "a\\b",
        "..\\outside.zarr",
        "0\x00",
    ):
        with pytest.raises(ApiError) as error:
            artifacts_service.array_info(store, level=bad_level)
        assert error.value.status_code == 422, bad_level
        assert error.value.code == "UNSAFE_PATH", bad_level

    with pytest.raises(ApiError) as escape_err:
        artifacts_service.array_info(store, level="escape_link")
    assert escape_err.value.status_code == 422
    assert escape_err.value.code in {"UNSAFE_PATH", "SYMLINK_REJECTED"}

    with pytest.raises(ApiError) as internal_err:
        artifacts_service.array_info(store, level="internal_link")
    assert internal_err.value.status_code == 422
    assert internal_err.value.code == "SYMLINK_REJECTED"


def test_array_info_missing_level_returns_not_a_zarr_store_without_raw_paths(tmp_path):
    from studio_api.services import artifacts as artifacts_service

    store = tmp_path / "store.zarr"
    _write_zarr_v2_level(store / "0", shape=(4, 4, 4))

    with pytest.raises(ApiError) as error:
        artifacts_service.array_info(store, level="9")
    assert error.value.status_code == 422
    assert error.value.code == "NOT_A_ZARR_STORE"
    assert str(tmp_path) not in error.value.message
