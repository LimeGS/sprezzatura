"""CT selection and provenance-preserving binding of existing local Lasagna."""

from __future__ import annotations

import hashlib
import json
import math
from importlib.resources import files
from pathlib import Path

from sqlalchemy.orm import Session
from studio_contracts.digests import digest

from ..errors import ApiError
from ..settings import Settings
from ..storage import json_receipt, secure_import_path
from .coverage import _public_source, ct_frame, lasagna_boxes

# Match the installed CLI's LasagnaInput.document budget, including generated JSON.
LASAGNA_METADATA_LIMIT = 4 << 20


def selected_ct(session: Session, project_id: str, request: dict) -> dict:
    from .resources import resolve_revision_path

    revision = request.get("stream_ct_revision_id")
    public = request.get("stream_scroll") or request.get("stream_scan")
    if revision and public:
        raise ApiError(422, "CT_SELECTION_CONFLICT", "Select one CT acquisition, not both a revision and public scan")
    parameters = {}
    if revision:
        source = str(resolve_revision_path(session, project_id, revision))
    else:
        parameters = {"scroll": request.get("stream_scroll"), "scan": request.get("stream_scan")}
        source = _public_source(parameters)
        catalog = json.loads(files("studio_api").joinpath("public_scans.json").read_text())
        parameters["voxel_um"] = next(
            s["voxel_um"] for s in catalog if s["scroll"] == parameters["scroll"] and s["scan"] == parameters["scan"]
        )
    return ct_frame(source, parameters)


def materialize_local_binding(
    session: Session, project_id: str, request: dict, source: Path, destination: Path, config: Settings
) -> dict:
    from .import_roots import effective_import_roots
    from .lasagna_stream import CHANNELS, _ome_geometry, validate_channel_array
    from .resources import _registered_dependencies, payload_sha

    with source.open("rb") as stream:
        original = stream.read(LASAGNA_METADATA_LIMIT + 1)
    if len(original) > LASAGNA_METADATA_LIMIT:
        raise ApiError(413, "RECEIPT_TOO_LARGE", "Lasagna manifest exceeds the metadata budget")
    manifest = json.loads(original)
    if manifest.get("version") != 2 or set(manifest.get("groups", {})) != set(CHANNELS):
        raise ApiError(
            422, "LASAGNA_MANIFEST_REQUIRED", "CT binding requires a Lasagna v2 manifest with cos, grad_mag, nx and ny"
        )
    ct = selected_ct(session, project_id, request)
    if manifest.get("ct_source") is not None:
        if manifest["ct_source"] != ct:
            raise ApiError(422, "LASAGNA_CT_MISMATCH", "Producer CT identity differs from the selected CT")
        binding = "PRODUCER_IDENTITY"
    else:
        if not request.get("confirm_ct_binding"):
            raise ApiError(
                422, "LASAGNA_BINDING_REQUIRED", "Confirm that this Lasagna uses the selected CT's native base grid"
            )
        binding = "USER_CONFIRMED"
    for key in ("source_to_base", "grad_mag_encode_scale", "grad_mag_factor"):
        value = manifest.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ApiError(422, "LASAGNA_CALIBRATION", "Lasagna calibration factors must be positive finite numbers")
    roots = effective_import_roots(session, project_id, config)
    inspection = {"kind": "json", "payload": manifest}
    dependencies = _registered_dependencies(source, inspection, config, roots)
    original_sha = hashlib.sha256(original).hexdigest()
    actual, size = payload_sha(source, limit=LASAGNA_METADATA_LIMIT)
    if actual != original_sha:
        raise ApiError(409, "REGISTERED_PAYLOAD_CHANGED", "Lasagna manifest changed during import")
    dependencies.append({"path": str(source), "requested_path": str(source), "sha256": original_sha, "bytes": size})
    normalized = {**manifest, "ct_source": ct, "groups": {}}
    for name, group in manifest["groups"].items():
        level = group.get("scaledown")
        if type(level) is not int or not 0 <= level <= 16 or group.get("channels") != [name]:
            raise ApiError(422, "LASAGNA_CHANNEL_GRID", "Invalid channel/scaledown declaration")
        _, array_path = secure_import_path(roots, str(source.parent / group["zarr"]))
        array = json_receipt(array_path / ".zarray", limit=LASAGNA_METADATA_LIMIT)["payload"]
        validate_channel_array(array, level, ct)
        attrs_path = array_path.parent / ".zattrs"
        attrs = json_receipt(attrs_path, limit=LASAGNA_METADATA_LIMIT)["payload"] if attrs_path.is_file() else None
        _ome_geometry(attrs, array_path.name, 2**level, ct)
        direct_path = array_path / ".zattrs"
        direct = json_receipt(direct_path, limit=LASAGNA_METADATA_LIMIT)["payload"] if direct_path.is_file() else None
        if direct and direct.get("multiscales"):
            raise ApiError(422, "LASAGNA_DIRECT_ARRAY_REQUIRED", "Lasagna groups must name direct arrays")
        expected = group.get("metadata_sha256")
        if expected is not None and expected != digest([attrs, direct, array]):
            raise ApiError(422, "LASAGNA_METADATA_MISMATCH", "Channel metadata differs from the declared snapshot")
        normalized["groups"][name] = {**group, "zarr": str(array_path)}
    if manifest.get("provenance"):
        _, provenance = secure_import_path(roots, str(source.parent / manifest["provenance"]))
        json_receipt(provenance, limit=LASAGNA_METADATA_LIMIT)
        normalized["provenance"] = str(provenance)
    normalized["studio_local"] = {"ct_binding": binding, "original_sha256": original_sha}
    serialized = json.dumps(normalized, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(serialized) > LASAGNA_METADATA_LIMIT:
        raise ApiError(413, "RECEIPT_TOO_LARGE", "Bound Lasagna manifest exceeds the CLI's 4 MiB metadata budget")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "original.lasagna.json").write_bytes(original)
    path = destination / "bound.lasagna.json"
    path.write_bytes(serialized)
    lasagna_boxes(path, ct)
    return {
        "kind": "json",
        "payload": normalized,
        "local_lasagna_binding": True,
        "ct_binding": binding,
        "registered_dependencies": dependencies,
    }
