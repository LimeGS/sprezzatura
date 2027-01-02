"""Direct unit tests for shared path-safety and metadata helpers in studio_contracts.files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from studio_api import storage as api_storage
from studio_api.errors import ApiError
from studio_contracts import files as contract_files
from studio_contracts.files import MAX_METADATA_READ, FileSafetyError
from studio_science import files as science_files
from studio_science.errors import ScienceError


def test_file_safety_error_defaults_and_reexports():
    err = FileSafetyError("UNSAFE_PATH", "bad path")
    assert str(err) == "bad path"
    assert err.code == "UNSAFE_PATH"
    assert err.message == "bad path"
    assert err.status == 422
    assert err.field_path is None

    err_with_meta = FileSafetyError("NOT_FOUND", "missing", status=404, field_path="path")
    assert err_with_meta.status == 404
    assert err_with_meta.field_path == "path"

    assert MAX_METADATA_READ == 8 << 20
    assert api_storage.MAX_METADATA_READ == MAX_METADATA_READ
    assert science_files.MAX_METADATA_READ == MAX_METADATA_READ


def test_reject_parts_valid_and_invalid():
    contract_files._reject_parts("subdir/file.json")

    with pytest.raises(FileSafetyError) as exc:
        contract_files._reject_parts("bad\x00name")
    assert exc.value.code == "UNSAFE_PATH"
    assert exc.value.status == 422
    assert exc.value.field_path is None

    for relative in ("/etc/passwd", "../secret", "a/../../secret"):
        with pytest.raises(FileSafetyError) as exc:
            contract_files._reject_parts(relative)
        assert exc.value.code == "UNSAFE_PATH"
        assert exc.value.status == 422
        assert exc.value.field_path == "path"


def test_secure_join_coerces_str_root_and_enforces_safety(tmp_path):
    root = tmp_path / "managed"
    root.mkdir()
    sub = root / "nested" / "item.txt"
    sub.parent.mkdir()
    sub.write_text("ok")

    assert contract_files.secure_join(root, "nested/item.txt", must_exist=True) == sub.resolve()
    assert contract_files.secure_join(str(root), "nested/item.txt", must_exist=True) == sub.resolve()
    assert (
        contract_files.secure_join(str(root), "future/file.txt", must_exist=False)
        == (root / "future" / "file.txt").resolve()
    )

    with pytest.raises(FileSafetyError) as exc:
        contract_files.secure_join(root, "missing/sub", must_exist=True)
    assert exc.value.code == "NOT_FOUND"
    assert exc.value.status == 404
    assert exc.value.field_path is None

    with pytest.raises(FileSafetyError) as exc:
        contract_files.secure_join(tmp_path / "nonexistent", "", must_exist=True)
    assert exc.value.code == "NOT_FOUND"
    assert exc.value.status == 404
    assert exc.value.field_path is None

    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (root / "escape").symlink_to(outside)
    with pytest.raises(FileSafetyError) as exc:
        contract_files.secure_join(root, "escape")
    assert exc.value.code == "UNSAFE_PATH"
    assert exc.value.status == 422
    assert exc.value.field_path == "path"

    (root / "internal_link").symlink_to(sub)
    with pytest.raises(FileSafetyError) as exc:
        contract_files.secure_join(root, "internal_link")
    assert exc.value.code == "SYMLINK_REJECTED"
    assert exc.value.status == 422
    assert exc.value.field_path == "path"


def test_json_receipt_valid_size_limit_and_invalid_json(tmp_path):
    valid = tmp_path / "receipt.json"
    valid.write_text('{"ok": true}')
    assert contract_files.json_receipt(valid) == {"kind": "json", "payload": {"ok": True}, "raw": {"ok": True}}

    with pytest.raises(FileSafetyError) as exc:
        contract_files.json_receipt(valid, limit=4)
    assert exc.value.code == "RECEIPT_TOO_LARGE"
    assert exc.value.status == 413
    assert exc.value.field_path is None

    malformed = tmp_path / "malformed.json"
    malformed.write_bytes(b"{bad")
    with pytest.raises(FileSafetyError) as exc:
        contract_files.json_receipt(malformed)
    assert exc.value.code == "INVALID_JSON"
    assert exc.value.status == 422
    assert isinstance(exc.value.__cause__, json.JSONDecodeError)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\x80\x81")
    with pytest.raises(FileSafetyError) as exc:
        contract_files.json_receipt(bad_utf8)
    assert exc.value.code == "INVALID_JSON"
    assert exc.value.status == 422
    assert isinstance(exc.value.__cause__, UnicodeDecodeError)


def test_npy_header_v1_v2_str_path_and_rejections(tmp_path):
    v1 = tmp_path / "v1.npy"
    np.save(v1, np.zeros((2, 3), dtype="<f4"))
    expected = {"kind": "npy", "shape": [2, 3], "dtype": "<f4", "fortran": False}
    assert contract_files.npy_header(v1) == expected
    assert contract_files.npy_header(str(v1)) == expected

    v2 = tmp_path / "v2.npy"
    with Path(v2).open("wb") as handle:
        np.lib.format.write_array_header_2_0(handle, {"descr": "<u2", "fortran_order": True, "shape": (4, 5)})
    assert contract_files.npy_header(v2) == {"kind": "npy", "shape": [4, 5], "dtype": "<u2", "fortran": True}

    v3 = tmp_path / "v3.npy"
    v3.write_bytes(b"\x93NUMPY\x03\x00\x00\x00")
    with pytest.raises(FileSafetyError) as exc:
        contract_files.npy_header(v3)
    assert exc.value.code == "UNSUPPORTED_NPY"
    assert exc.value.status == 422
    assert exc.value.field_path is None

    obj = tmp_path / "obj.npy"
    np.save(obj, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(FileSafetyError) as exc:
        contract_files.npy_header(obj)
    assert exc.value.code == "PICKLE_REJECTED"
    assert exc.value.status == 422
    assert exc.value.field_path is None


def test_service_wrappers_preserve_error_contracts(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    real = root / "real.txt"
    real.write_text("ok")
    (root / "link.txt").symlink_to(real)

    with pytest.raises(ApiError) as api_err:
        api_storage.secure_join(root, "../escape")
    assert api_err.value.status_code == 422
    assert api_err.value.code == "UNSAFE_PATH"
    assert api_err.value.field_path == "path"

    with pytest.raises(ApiError) as api_nul:
        api_storage._reject_parts("a\x00b")
    assert api_nul.value.status_code == 422
    assert api_nul.value.code == "UNSAFE_PATH"
    assert api_nul.value.field_path is None

    with pytest.raises(ApiError) as api_sym:
        api_storage.secure_join(root, "link.txt")
    assert api_sym.value.status_code == 422
    assert api_sym.value.code == "SYMLINK_REJECTED"
    assert api_sym.value.field_path == "path"

    with pytest.raises(ScienceError) as sci_err:
        science_files._reject_parts("../escape")
    assert sci_err.value.status == 422
    assert sci_err.value.code == "UNSAFE_PATH"

    with pytest.raises(ScienceError) as sci_sym:
        science_files.secure_join(root, "link.txt")
    assert sci_sym.value.status == 422
    assert sci_sym.value.code == "SYMLINK_REJECTED"
