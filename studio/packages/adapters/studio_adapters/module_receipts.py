"""Read only the final, operation-specific receipts of Studio module jobs."""

import hashlib
import os
import re
import stat
from pathlib import Path

from .base import Observation, Publication
from .native import _parse_json

# The API image has no scientific package. Pin the same three sources checked by
# winding_field.tifxyz_predicates._native. The installed-wheel build test guards drift.
PREDICATE_SOURCES = {
    "predicates.cpp": "cb075c8236bb78a9caa22fb0c5aa8154b5a101eb9cca488df4518fd6c58391ce",
    "predicates.cu": "1ee95548c5c4e8f26d65354f45fbd88c7008614eec33548056f78fff1465a61c",
    "predicates.h": "d4a73a54a67a5b775705e61942b43188c8f92c7da2bc00e4654d826fe32679a4",
}
MODULE_OPERATIONS = {"wf.tifxyz_build", "wf.patch_continue"}


def _read(path: Path, limit: int) -> bytes:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("invalid module file type or size")
        raw = stream.read(info.st_size + 1)
        if len(raw) != info.st_size:
            raise ValueError("module file changed")
        return raw


def _publication(name, raw, kind, schema=None):
    return Publication(name, hashlib.sha256(raw).hexdigest(), len(raw), kind, schema, True)


def _file_sha(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError("invalid continuation file")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _accelerator(root, parameters):
    raw = _read(root / "accelerator.json", 65536)
    data = _parse_json(raw)
    if not (
        isinstance(data, dict)
        and set(data)
        == {
            "schema",
            "abi",
            "backend",
            "max_rows",
            "library",
            "library_sha256",
            "library_bytes",
            "sources",
            "platform",
            "compiler",
        }
        and data["schema"] == "winding-field-tifxyz-accelerator-v1"
        and type(data["abi"]) is int
        and data["abi"] == 1
        and type(data["max_rows"]) is int
        and data["max_rows"] == 65536
        and data["backend"] == parameters["backend"] in ("cpu", "cuda")
        and data["platform"] == {"system": "Linux", "machine": "x86_64"}
        and data["sources"] == PREDICATE_SOURCES
        and data["library"] == "predicates.so"
        and type(data["library_bytes"]) is int
        and 0 < data["library_bytes"] <= 32 << 20
        and isinstance(data["compiler"]["command"], list)
        and data["compiler"]["command"]
        and Path(data["compiler"]["command"][0]).name == parameters["compiler"]
        and isinstance(data["compiler"]["version"], str)
        and data["compiler"]["version"]
    ):
        raise ValueError("accelerator does not match the pinned image build")
    # Never load a worker-produced binary into the control process.
    library = _publication("predicates.so", _read(root / "predicates.so", data["library_bytes"]), "tifxyz_library")
    if (
        library.bytes != data["library_bytes"]
        or library.sha256 != data["library_sha256"]
        or _read(root / "accelerator.json", 65536) != raw
    ):
        raise ValueError("accelerator manifest or library changed")
    manifest = _publication("accelerator.json", raw, "tifxyz_accelerator", data["schema"])
    return [manifest, library], {"accelerator": data}


def _patches(root, parameters):
    # The nested patches/PATCHES.json precedes the ledger commit. Only the root
    # receipt binds the ledger and the source identity to this continuation.
    raw = _read(root / "PATCHES.json", 64 << 20)
    data = _parse_json(raw)
    continuation = data["identity"]["continuation"]
    counts = data["raster_continuation"]
    (level,) = data["levels"]
    rendering = level["rendering"]
    pixels = rendering["CT_observed_pixels"]
    tiles = rendering["tiles"]
    reused = continuation["tile_receipts"]
    if not isinstance(tiles, list) or not isinstance(reused, dict):
        raise ValueError("invalid tile inventory")
    observed = 0
    names = set()
    for tile in tiles:
        name = tile["directory"]
        count = tile["rendering"]["CT_observed_pixels"]
        if not re.fullmatch(r"tile-\d{9}-\d{9}", name) or name in names or type(count) is not int or count < 0:
            raise ValueError("invalid or duplicate continuation tile")
        names.add(name)
        observed += count
    source = parameters["source_identity_sha256"]
    if not (
        data["physical_acceptance"] is False
        and type(pixels) is int
        and pixels == observed
        and reused.keys() <= names
        and all(re.fullmatch("[0-9a-f]{64}", value) for value in reused.values())
        and data["status"] == ("PATCHES_READY_DIAGNOSTIC" if pixels else "PATCHES_EMPTY_DIAGNOSTIC")
        and continuation["source"] == parameters["source_export"]
        and re.fullmatch("[0-9a-f]{64}", source)
        and continuation["identity_sha256"] == data["files"]["SOURCE-IDENTITY.json"] == source
        and re.fullmatch("[0-9a-f]{64}", data["ct_ledger_sha256"])
        and not (root / "patches").is_symlink()
        and _file_sha(root / "patches" / "SOURCE-IDENTITY.json") == source
        and _file_sha(root / "ct-chunks.sqlite") == data["ct_ledger_sha256"]
        and type(counts["rendered"]) is int
        and counts["rendered"] >= 0
        and type(counts["reused"]) is int
        and counts["reused"] == len(reused)
        and counts["rendered"] + counts["reused"] == len(tiles)
    ):
        raise ValueError("invalid patch continuation receipt")
    return [_publication("PATCHES.json", raw, "patches_receipt")], {
        "patches": {"status": data["status"], "raster_continuation": counts}
    }


def observe_module(root: Path, operation: str, attempt: dict) -> Observation:
    try:
        if (
            root.is_symlink()
            or attempt.get("exit_code") != 0
            or attempt.get("killed")
            or (root / "FAILED.json").exists()
        ):
            raise ValueError("module job did not complete successfully")
        check = _accelerator if operation == "wf.tifxyz_build" else _patches
        publications, receipts = check(root, attempt["parameters"])
        return Observation("COMPLETE", operation, "PUBLISHED", "UNMEASURED", "UNVALIDATED", {}, publications, receipts)
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError) as error:
        return Observation("FAILED", operation, "UNVERIFIED", "UNMEASURED", "UNVALIDATED", {}, [], {}, str(error))
