"""Validate stage receipts, physical coverage and published exports."""

import json
import sqlite3


from .util import digest, file_sha


def snapshot_exports(root, stage):
    patterns = {
        "prepare": [
            "lasagna/**/*",
            "LASAGNA.json",
            "lasagna-source/IDENTITY.json",
            "lasagna-source/WORK.json",
            "lasagna-source/input.sqlite",
            # Streamed manifests import into lasagna-import; reuse requires its provenance.
            "lasagna-import/IDENTITY.json",
            "lasagna-import/document-*.json",
            "WINDING_SURFACE.json",
            "winding-surface-source/IDENTITY.json",
            "winding-surface-source/WORK.json",
            "winding-surface-source/winding_tiles.json",
            "winding-surface-import/IDENTITY.json",
            "coarse/IDENTITY.json",
            "coarse/COARSE.json",
            "coarse/CALIBRATION.json",
        ],
        "fibres": ["fibres/*.afv", "fibres/AFV_CUTS.json"],
        "field": [],
        "mesh": ["meshes/*.obj"],
        "flatten": ["flat/*.obj", "flat/*.png", "flat/atlas.sqlite"],
        "surfaces": [
            "surfaces/NATIVE.json",
            "surfaces/LEVELS.json",
            "surfaces/level-*/LEVEL.json",
            "surfaces/level-*/IDENTITY.json",
            "surfaces/level-*/work.sqlite",
        ],
        "tifxyz": ["tifxyz/**/*"],
        "original": [
            "original/IDENTITY.json",
            "original/ORIGINAL.json",
            "original/publications.sqlite",
            "original/level-*/**/*",
        ],
    }
    with sqlite3.connect(root / "products.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS exports (path TEXT PRIMARY KEY,stage TEXT,sha TEXT)")
        for pattern in patterns[stage]:
            for path in root.glob(pattern):
                if stage == "tifxyz" and path.name in (".lock", "STOP"):
                    continue
                if path.is_file():
                    db.execute(
                        "INSERT OR REPLACE INTO exports VALUES (?,?,?)",
                        (str(path.relative_to(root)), stage, file_sha(path)),
                    )


def _validate_products(root, state, stop=None, volume=None, *, verified_fibres=None):
    from .artifacts import Tiles
    from .lasagna import validate_retained as validate_lasagna
    from .winding_surface import validate_retained as validate_winding
    from .afv import validate_retained as validate_afv

    validate_lasagna(root, state.get("config", {}), volume=volume)
    validate_winding(root, state.get("config", {}), volume=volume)
    bounded = state.get("config", {}).get("bounded_preparation", False)
    if (
        bounded
        and not state.get("config", {}).get("lasagna_input")
        and (root / "PREPARED.json").exists()
    ):
        from .bounded_pipeline import runtime_identity, checkpoint

        meta = json.loads((root / "PREPARED.json").read_bytes())
        if meta["producer_identity"]["runtime"] != runtime_identity(
            state["config"].get("lasagna_python")
        ):
            raise ValueError("bounded Lasagna runtime changed")
        checkpoint(
            state["config"].get("lasagna_model_path"),
            state["config"].get("offline", False),
            prediction="lasagna",
        )
    if state.get("config", {}).get("fibres"):
        validate_afv(root, state["config"], verified_source=verified_fibres)
    if state["stages"]:
        with sqlite3.connect(
            (root / "products.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        ) as db:
            for name, sha in db.execute("SELECT path,sha FROM exports"):
                path = root / name
                if not path.is_file() or file_sha(path) != sha:
                    raise ValueError("export product changed or missing: " + name)
    for stage, record in state["stages"].items():
        if file_sha(root / record["receipt"]) != record["sha256"]:
            raise ValueError("stage receipt changed: " + stage)
    if "prepare" in state["stages"]:
        maps = Tiles(root / ("coarse/maps" if bounded else "maps"))
        expected = json.loads((root / "PREPARED.json").read_bytes())["tiles_sha256"]
        actual = maps.identity()
        maps.close()
        if expected != actual:
            raise ValueError("prepared maps changed")
    if "fibres" in state["stages"]:
        expected = json.loads((root / "FIBRES.json").read_bytes())
        if file_sha(root / "fibres/fibres.sqlite") != expected["sha256"]:
            raise ValueError("fibres changed")
        if bounded and expected.get("method") != "external-afv":
            for name in ("raw", "candidates"):
                if file_sha(root / "fibres" / f"{name}.sqlite") != expected[f"{name}_sha256"]:
                    raise ValueError("bounded fibre inventory changed: " + name)
        if (
            "probabilities_sha256" in expected
            and file_sha(root / "fibres/probabilities.npy") != expected["probabilities_sha256"]
        ):
            raise ValueError("spline probabilities changed")
    if "field" in state["stages"]:
        from .field import open_field

        with open_field(root) as source:
            source.validate(hashes=True)
    if "mesh" in state["stages"]:
        from .surface_mesh import MeshReader

        reader = MeshReader(root / "meshes")
        reader.close()
    if "original" in state["stages"] and volume is not None:
        from .flattening.original_pipeline import verify_missing_ct

        for record in json.loads((root / "ORIGINAL.json").read_bytes())["levels"]:
            verify_missing_ct(volume, record)
    if "flatten" in state["stages"]:
        # Immutable chart payload hashes are checked by the normal stage resume.
        db = sqlite3.connect((root / "flat/atlas.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            for name, sha in db.execute("SELECT name,sha FROM charts"):
                if file_sha(root / "flat" / (name + ".npz")) != sha:
                    raise ValueError("flat chart changed")
        finally:
            db.close()
    if "surfaces" in state["stages"]:
        from .native_pipeline import run_native

        native = json.loads((root / "surfaces/NATIVE.json").read_bytes())
        receipt = json.loads((root / "SURFACES.json").read_bytes())
        if digest(native) != receipt["identity_sha256"] or native["field_sha256"] != file_sha(
            root / "FIELD.json"
        ):
            raise ValueError("native publication identity changed")
        return run_native(root, state["config"], stop=stop)
    if "tifxyz" in state["stages"]:
        from .tifxyz import verify_export

        result = verify_export(root / "tifxyz", stop=stop)
        if result["status"] not in (
            "TIFXYZ_VERIFIED",
            "TIFXYZ_PARTIAL_VERIFIED",
            "PAUSED",
            "BLOCKED",
            "FAILED",
        ):
            raise ValueError("unexpected tifxyz verification result")
        if result["status"] in ("TIFXYZ_VERIFIED", "TIFXYZ_PARTIAL_VERIFIED"):
            config = state["config"]
            record = state["stages"]["tifxyz"]
            marker_sha = _tifxyz_ready(
                root / "tifxyz",
                result,
                config["tifxyz_request_sha256"],
                config["tifxyz_request"].get("coverage_policy", "strict"),
            )
            status = "READY" if result["status"] == "TIFXYZ_VERIFIED" else "PARTIAL"
            if (
                record.get(status.lower() + "_sha256") != marker_sha
                or record.get("status") != status
                or record.get("coverage_complete") is not (status == "READY")
            ):
                raise ValueError("tifxyz stage publication differs")
        return result


def _tifxyz_ready(out, result, request_sha, coverage_policy="strict"):
    """Bind child publication and quality before registering or resuming its stage."""
    from .tifxyz import FLAGS, READER, _audit_status
    from .tifxyz_field import read_metadata

    markers = [
        out / name
        for name in ("READY.json", "PARTIAL.json")
        if (out / name).exists() or (out / name).is_symlink()
    ]
    if len(markers) != 1:
        raise ValueError("tifxyz requires exactly one READY/PARTIAL publication marker")
    marker, marker_record = read_metadata(markers[0])
    status = markers[0].stem
    complete = status == "READY"
    receipt, receipt_record = read_metadata(out / "TIFXYZ.json")
    identity, _ = read_metadata(out / "EXPORT.json")
    for value in (result, marker, receipt, identity):
        if any(type(value.get(k)) is not type(v) or value.get(k) != v for k, v in FLAGS.items()):
            raise ValueError("tifxyz acceptance flags differ")
    expected_verify = "TIFXYZ_VERIFIED" if complete else "TIFXYZ_PARTIAL_VERIFIED"
    if (
        result.get("status") not in (status, expected_verify)
        or any(
            value.get("coverage_complete") is not complete for value in (result, marker, receipt)
        )
        or marker.get("status") != status
        or receipt.get("status") != status
        or marker.get("tifxyz_sha256") != receipt_record["sha256"]
        or marker.get("identity_sha256") != digest(identity)
        or receipt.get("identity_sha256") != digest(identity)
        or receipt.get("reader") != READER
        or identity.get("reader") != READER
        or identity.get("effective_settings", {}).get("request_sha256") != request_sha
    ):
        raise ValueError("tifxyz publication binding/quality differs")
    settings = identity["effective_settings"]
    policy = settings.get("coverage_policy", "strict")
    if (
        policy not in ("strict", "allow_partial")
        or policy != coverage_policy
        or (not complete and policy != "allow_partial")
    ):
        raise ValueError("tifxyz partial publication requires explicit allow_partial policy")
    levels = receipt.get("levels")
    requested = settings.get("levels")
    if (
        not isinstance(levels, list)
        or not levels
        or not isinstance(requested, list)
        or len(levels) != len(requested)
    ):
        raise ValueError("tifxyz level count differs")
    all_complete = True
    for index, item in enumerate(levels):
        if (
            not isinstance(item, dict)
            or item.get("status") not in ("READY", "PARTIAL")
            or item.get("coverage_complete") is not (item["status"] == "READY")
            or item.get("segment") != f"level-{index:04d}"
            or item.get("level") != requested[index]
        ):
            raise ValueError("tifxyz level quality/selection differs")
        verified, verified_record = read_metadata(out / item["segment"] / "VERIFIED.json")
        if (
            any(
                verified.get(k) != item[k] or type(verified.get(k)) is not type(item[k])
                for k in ("status", "coverage_complete")
            )
            or any(
                type(verified.get(k)) is not type(v) or verified.get(k) != v
                for k, v in FLAGS.items()
            )
            or item.get("manifest", {}).get("files", {}).get("VERIFIED.json", {}).get("sha256")
            != verified_record["sha256"]
        ):
            raise ValueError("tifxyz VERIFIED quality/binding differs")
        if _audit_status(verified.get("audit", {}), policy) != item["status"]:
            raise ValueError("tifxyz audit/publication quality differs")
        all_complete = all_complete and item["coverage_complete"]
    if complete != all_complete:
        raise ValueError("tifxyz aggregate coverage differs")
    return marker_record["sha256"]
