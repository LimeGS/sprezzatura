"""CT, Lasagna and AFV geometry semantics and declared-coverage arithmetic.

Runs only in the science service inside the CLI image; the API reaches it over
HTTP (``studio_api.services.science``) and never imports this module.
"""

from __future__ import annotations

import json
import math
import sqlite3
from functools import lru_cache
from pathlib import Path
from time import time

import httpx
import numpy as np
from numcodecs.blosc import list_compressors
from studio_contracts.digests import digest

from .errors import ScienceError
from .files import MAX_METADATA_READ, json_receipt, npy_header, secure_join

PUBLIC_ROOT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MAX_REGIONS = 128
_COVERAGE_ERRORS = (
    ValueError,
    OverflowError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OSError,
    sqlite3.Error,
    httpx.HTTPError,
)


def _coverage_error(error, parameter):
    message = (
        str(error)
        if isinstance(error, ValueError)
        else "Cannot resolve input coverage; check acquisition metadata and CT availability."
    )
    return {"code": "COVERAGE_UNKNOWN", "message": message, "field_path": parameter}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _shape(value):
    _require(
        isinstance(value, list) and len(value) == 3 and all(type(n) is int and 0 < n <= 2**31 for n in value),
        "Invalid 3-D grid shape.",
    )
    return value


def _vector(value):
    _require(
        isinstance(value, list)
        and len(value) == 3
        and all(type(n) in (int, float) and math.isfinite(n) for n in value),
        "Invalid physical geometry.",
    )
    return np.asarray(value, dtype=float)


def _whole(shape):
    return [n for size in shape for n in (0, size)]


def _boxes(value, shape):
    _require(isinstance(value, list) and len(value) <= MAX_REGIONS, "Coverage must contain at most 128 boxes.")
    for box in value:
        _require(
            isinstance(box, list) and len(box) == 6 and all(type(n) is int for n in box),
            "Coverage boxes must be integer half-open ZYX bounds.",
        )
        _require(
            all(0 <= box[2 * i] < box[2 * i + 1] <= shape[i] for i in range(3)),
            "Coverage box lies outside its declared grid.",
        )
    return value


def _intersection(a, b):
    box = [n for i in range(3) for n in (max(a[2 * i], b[2 * i]), min(a[2 * i + 1], b[2 * i + 1]))]
    return box if all(box[i] < box[i + 1] for i in (0, 2, 4)) else None


def merge_regions(regions: list) -> list:
    regions = sorted({tuple(box) for box in regions})
    previous = None
    while previous != regions:
        previous = regions[:]
        for axis in (0, 2, 4):
            merged = []
            for box in sorted(regions, key=lambda b: (b[:axis] + b[axis + 2 :], b[axis])):
                if (
                    merged
                    and merged[-1][:axis] + merged[-1][axis + 2 :] == box[:axis] + box[axis + 2 :]
                    and box[axis] <= merged[-1][axis + 1]
                ):
                    last = list(merged.pop())
                    last[axis + 1] = max(last[axis + 1], box[axis + 1])
                    merged.append(tuple(last))
                else:
                    merged.append(box)
            regions = sorted(merged)
    return [list(box) for box in regions]


@lru_cache(maxsize=64)
def _remote_json(url: str, minute: int):
    # Only server-resolved objects in the public bucket; redirects cannot expand SSRF scope.
    _require(url.startswith(PUBLIC_ROOT), "CT source is not in the public S3 catalog.")
    with httpx.stream("GET", url, timeout=10, follow_redirects=False) as response:
        if response.status_code == 404:
            return None
        response.raise_for_status()
        raw = bytearray()
        for chunk in response.iter_bytes():
            raw.extend(chunk)
            _require(len(raw) <= MAX_METADATA_READ, "CT metadata exceeds the read budget.")
    return json.loads(raw)


def _ct_frame(source, parameters):
    _require(parameters.get("level", 0) == 0, "Custom coverage currently requires native CT level 0.")
    remote = source.startswith(PUBLIC_ROOT)

    def read(name):
        if remote:
            return _remote_json(source.rstrip("/") + "/" + name, int(time() // 60))
        path = secure_join(Path(source), name)
        return json_receipt(path)["payload"] if path.is_file() else None

    raw_attrs = read(".zattrs")
    attrs = raw_attrs or {}
    array = read("0/.zarray")
    array_path = "0" if array else ""
    array = array or read(".zarray")
    _require(isinstance(array, dict) and array.get("zarr_format") == 2, "Coverage needs a Zarr v2 CT grid.")
    shape = _shape(array.get("shape"))
    spacing, origin = np.ones(3), np.zeros(3)
    units = [None] * 3
    if attrs.get("multiscales"):
        ms = attrs["multiscales"][0]
        axes = ms.get("axes", [{"name": a} for a in "zyx"])
        _require([a if isinstance(a, str) else a["name"] for a in axes] == list("zyx"), "CT axes must be ZYX.")
        selected = next((d for d in ms["datasets"] if d["path"] == array_path), None)
        _require(selected is not None, "Native CT level has no declared geometry.")
        for transform in selected.get("coordinateTransformations", []) + ms.get("coordinateTransformations", []):
            if transform["type"] == "scale":
                factor = _vector(transform["scale"])
                spacing *= factor
                origin *= factor
            elif transform["type"] == "translation":
                origin += _vector(transform["translation"])
            else:
                raise ValueError("Unsupported CT geometry transform.")
        units = [a.get("unit") if isinstance(a, dict) else None for a in axes]
    factors = {"micrometer": 1.0, "micrometre": 1.0, "um": 1.0, "nanometer": 0.001, "millimeter": 1000.0, "meter": 1e6}
    if all(u in factors for u in units):
        factor = np.asarray([factors[u] for u in units])
    else:
        _require(
            units == [None] * 3 and type(parameters.get("voxel_um")) in (int, float),
            "CT physical units are missing; declare voxel_um.",
        )
        factor = np.full(3, parameters["voxel_um"])
    spacing, origin = spacing * factor, origin * factor
    _require(np.isfinite([spacing, origin]).all() and (spacing > 0).all(), "Invalid CT physical geometry.")
    # Compute this in the science image. Never trust a reader ID from a manifest.
    try:
        from vc_reader.reader import ArrayMeta, ObjectStore, ZarrReader, decode_chunk
        from winding_field.ct_reader import runtime_identity

        _require(
            all(callable(api) for api in (ArrayMeta, ObjectStore, ZarrReader, decode_chunk)),
            "Incomplete native CT reader API.",
        )
        native_runtime = runtime_identity()
    except (ImportError, OSError) as error:
        raise ValueError("Current CLI and native CT reader required for CT identity.") from error
    return {
        "backend": "vc_reader-zarr-v2-checked-v1",
        "native_runtime": native_runtime,
        "source": source,
        "shape": shape,
        "spacing_xyz": spacing[::-1].tolist(),
        "origin_xyz": origin[::-1].tolist(),
        "level": 0,
        "metadata_sha256": digest([raw_attrs, array]),
    }


def _source(value):
    _require(isinstance(value, str) and bool(value), "Input has no CT source binding; declare its acquisition.")
    return value.rstrip("/").replace("s3://vesuvius-challenge-open-data/", PUBLIC_ROOT)


def _lasagna(path, ct):
    _require(path.is_file(), "Select a Lasagna v2 JSON manifest, not its enclosing directory.")
    manifest = json_receipt(path)["payload"]
    _require(manifest.get("version") == 2, "Lasagna v2 manifest required.")
    _require(
        isinstance(manifest.get("ct_source"), dict) and manifest["ct_source"] == ct,
        "Lasagna requires the selected CT's full Volume.identity object in ct_source, including its metadata digest.",
    )
    shape = _shape(manifest.get("base_shape_zyx"))
    _require(shape == ct["shape"], "ROI-local Lasagna grids are not supported by the current CT reader.")
    for key, expected in (("world_origin_xyz_um", "origin_xyz"), ("world_spacing_xyz_um", "spacing_xyz")):
        if key in manifest:
            _require(
                np.allclose(_vector(manifest[key]), ct[expected], rtol=0, atol=1e-6),
                "Lasagna physical frame differs from CT.",
            )
    _require(
        not any(manifest.get(key) for key in ("mask", "masks", "valid_mask", "coverage_mask")),
        "Masked coverage requires explicit mask-aware bounds; an outer box is not sufficient.",
    )
    groups = manifest.get("groups", {})
    _require(
        isinstance(groups, dict) and not any(name in groups for name in ("mask", "validity")),
        "Lasagna validity-mask groups require mask-aware coverage; crop boxes alone are insufficient.",
    )
    crops = manifest.get("crops", [[0, 0, 0, *shape[::-1]]])
    _require(isinstance(crops, list) and len(crops) <= MAX_REGIONS, "Lasagna coverage exceeds 128 crops.")
    boxes = []
    for crop in crops:
        _require(
            isinstance(crop, list) and len(crop) == 6 and all(type(n) is int for n in crop), "Invalid Lasagna crop."
        )
        x, y, z, w, h, d = crop
        boxes.append([z, z + d, y, y + h, x, x + w])
    return _boxes(boxes, shape)


def _fibres(path, ct):
    _require(path.suffix.lower() == ".afv", "Select an AFV with embedded frame and acquisition coverage.")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1 << 20)
        sizes = db.execute(
            "SELECT length(CAST(key AS BLOB)), length(CAST(value AS BLOB)) FROM metadata LIMIT 65"
        ).fetchall()
        _require(
            len(sizes) <= 64
            and all(type(k) is int and type(v) is int and k + v <= 1 << 20 for k, v in sizes)
            and sum(k + v for k, v in sizes) <= MAX_METADATA_READ,
            "AFV header exceeds read budget.",
        )
        rows = db.execute("SELECT key, value FROM metadata LIMIT 65").fetchall()
    header = {key: json.loads(value) for key, value in rows}
    _require(header.get("complete") is True, "AFV acquisition is incomplete.")
    coverage = header.get("coverage")
    _require(
        isinstance(coverage, dict), "AFV has no acquisition coverage declaration; sparse fibre bounds are not coverage."
    )
    frame, root = header.get("frame", {}), header.get("root", {})
    original = frame.get("source", {})
    _require(_source(original.get("source")) == _source(ct["source"]), "AFV belongs to a different CT source.")
    if "source" in root:
        _require(_source(root["source"]) == _source(ct["source"]), "AFV root conflicts with its acquisition frame.")
    _require(
        frame.get("coordinate_order") == "XYZ"
        and frame.get("units") == "selected-source voxels"
        and frame.get("level") == original.get("level") == 0
        and original.get("shape") == ct["shape"]
        and root.get("coordinate_base_shape_zyx") == ct["shape"]
        and root.get("coordinate_units") == "voxel"
        and root.get("coordinate_order") == "XYZ"
        and root.get("vc_open_data_source_coordinate_level") == 0,
        "AFV has incompatible coordinate metadata.",
    )
    for key, expected in (("origin_xyz_um", "origin_xyz"), ("spacing_xyz_um", "spacing_xyz")):
        _require(
            np.allclose(_vector(frame.get(key)), ct[expected], rtol=0, atol=1e-6)
            and frame.get(key) == original.get(expected),
            "AFV physical frame differs from CT.",
        )
    _require(coverage.get("coordinate_frame") == "selected-source", "AFV coverage must use its selected-source grid.")
    return _boxes(coverage.get("boxes_zyx"), ct["shape"])


def _ome_geometry(attrs: dict | None, selected: str, scale: int, ct: dict) -> None:
    if not attrs or not attrs.get("multiscales"):
        return
    scales = attrs["multiscales"]
    if not isinstance(scales, list) or len(scales) != 1:
        raise ValueError("Ambiguous Lasagna OME geometry")
    ms = scales[0]
    axes = ms.get("axes", [])
    if [a if isinstance(a, str) else a.get("name") for a in axes] != list("zyx"):
        raise ValueError("Lasagna OME axes must be ZYX")
    datasets = [d for d in ms.get("datasets", []) if d.get("path") == selected]
    if len(datasets) != 1:
        raise ValueError("Lasagna OME metadata does not declare the selected channel level")
    pitch, origin = np.ones(3), np.zeros(3)
    for transform in datasets[0].get("coordinateTransformations", []) + ms.get("coordinateTransformations", []):
        value = _vector(transform.get(transform.get("type")))
        if transform.get("type") == "scale":
            pitch *= value
            origin *= value
        elif transform.get("type") == "translation":
            origin += value
        else:
            raise ValueError("Unsupported Lasagna OME transform")
    units = [a.get("unit") if isinstance(a, dict) else None for a in axes]
    if units in ([None] * 3, ["pixel"] * 3):
        expected, expected_origin = np.full(3, scale), np.zeros(3)
    elif units in (["micrometer"] * 3, ["micrometre"] * 3, ["um"] * 3):
        expected, expected_origin = np.asarray(ct["spacing_xyz"])[::-1] * scale, np.asarray(ct["origin_xyz"])[::-1]
    else:
        raise ValueError("Unsupported Lasagna OME units")
    if not np.allclose(pitch, expected, rtol=1e-7, atol=1e-7) or not np.allclose(
        origin, expected_origin, rtol=0, atol=1e-7
    ):
        raise ValueError("Lasagna OME geometry conflicts with the selected CT base grid")


def validate_channel_array(array: dict, level: int, ct: dict) -> None:
    shape = [(size + 2**level - 1) // 2**level for size in ct["shape"]]
    if (
        array.get("zarr_format") != 2
        or array.get("shape") != shape
        or array.get("dtype") != "|u1"
        or array.get("fill_value") != 0
    ):
        raise ScienceError("STREAM_CHANNEL_GRID", "Channel grid does not match the manifest base grid and scaledown")
    chunks, codec = array.get("chunks"), array.get("compressor")
    if (
        not isinstance(chunks, list)
        or len(chunks) != 3
        or any(type(n) is not int or n <= 0 for n in chunks)
        or math.prod(chunks) > 256 << 20
        or array.get("filters") not in (None, [])
        or array.get("order") not in ("C", "F")
        or array.get("dimension_separator", ".") not in (".", "/")
    ):
        raise ScienceError(
            "STREAM_CODEC_OR_CHUNK", "Invalid channel layout/filter or chunk exceeding the 256 MiB decode budget"
        )
    if codec is not None and (
        not isinstance(codec, dict)
        or codec.get("id") != "blosc"
        or set(codec) - {"id", "cname", "clevel", "shuffle", "blocksize"}
        or codec.get("cname", "lz4") not in list_compressors()
        or type(codec.get("clevel", 5)) is not int
        or not 0 <= codec.get("clevel", 5) <= 9
        or type(codec.get("shuffle", 1)) is not int
        or codec.get("shuffle", 1) not in (0, 1, 2)
        or type(codec.get("blocksize", 0)) is not int
        or not 0 <= codec.get("blocksize", 0) <= 256 << 20
    ):
        raise ScienceError("STREAM_CODEC_OR_CHUNK", "Lasagna supports raw or validated Blosc channels only")


def zarr_metadata(root: Path) -> dict | None:
    zattrs = secure_join(root, ".zattrs")
    level = secure_join(root, "0/.zarray")
    if not level.is_file():
        level = secure_join(root, ".zarray")
    if not zattrs.is_file() or not level.is_file():
        return None
    if zattrs.stat().st_size > MAX_METADATA_READ or level.stat().st_size > MAX_METADATA_READ:
        raise ScienceError("METADATA_TOO_LARGE", "Zarr metadata exceeds the read budget")
    attrs = json.loads(zattrs.read_text())
    array = json.loads(level.read_text())
    if array.get("zarr_format", 2) != 2:
        raise ScienceError("UNSUPPORTED_ZARR", "only portable Zarr v2 is supported")
    shape = array.get("shape") or []
    if len(shape) not in (2, 3) or not all(isinstance(item, int) and item >= 0 for item in shape):
        raise ScienceError("INVALID_ARRAY_SHAPE", "Zarr shape must be 2D or 3D")
    datasets = (attrs.get("multiscales") or [{}])[0].get("datasets") or []
    multiscales = []
    for index, dataset in enumerate(datasets):
        zarray_path = secure_join(root, str(Path(str(dataset.get("path", index))) / ".zarray"))
        entry = {"path": dataset.get("path", str(index))}
        if zarray_path.is_file():
            data = json_receipt(zarray_path)["payload"]
            entry.update(shape=data.get("shape"), chunks=data.get("chunks"), dtype=data.get("dtype"))
        multiscales.append(entry)
    selected = level.parent.relative_to(root).as_posix()
    selected = "" if selected == "." else selected
    dataset = next((item for item in datasets if item.get("path") == selected), {})
    transforms = (dataset.get("coordinateTransformations") or []) + (
        (attrs.get("multiscales") or [{}])[0].get("coordinateTransformations") or []
    )
    spacing = np.ones(len(shape))
    origin = np.zeros(len(shape))
    for transform in transforms:
        value = np.asarray(transform.get(transform.get("type")), dtype=float)
        if value.shape != (len(shape),) or not np.isfinite(value).all():
            raise ScienceError("INVALID_ZARR_TRANSFORM", "Zarr coordinate transform must be a finite axis vector")
        if transform.get("type") == "scale":
            spacing *= value
            origin *= value
        elif transform.get("type") == "translation":
            origin += value
        else:
            raise ScienceError("INVALID_ZARR_TRANSFORM", "unsupported Zarr coordinate transform")
    return {
        "kind": "ct_zarr" if len(shape) == 3 else "image_zarr",
        "zarr_format": 2,
        "shape_zyx": shape,
        "chunks_zyx": array.get("chunks"),
        "dtype": array.get("dtype"),
        "compressor": array.get("compressor"),
        "fill_value": array.get("fill_value"),
        "multiscales": multiscales,
        "spacing_zyx": spacing.tolist(),
        "origin_zyx": origin.tolist(),
        "attrs": attrs if len(json.dumps(attrs)) <= 65536 else {"truncated": True},
    }


def coverage(paths: dict, parameters: dict, source: str | None = None) -> dict:
    """Declared coverage of the selected inputs in native CT voxels.

    ``paths`` maps parameter names to resolved revision paths; ``source`` is the
    CT source (revision path or public URL) when no ``source`` revision exists.
    Input names and revision ids are added by the API.
    """
    paths = {key: Path(value) for key, value in paths.items()}
    result = {"status": "none", "regions": [], "inputs": [], "errors": []}
    parameter = "source"
    try:
        if "field" in paths:
            _require(set(paths) == {"field"}, "Field extraction uses only its intrinsic grid, not CT-aligned cropping.")
            shape = _shape(npy_header(paths["field"])["shape"])
            return {**result, "status": "intrinsic", "shape_zyx": shape, "regions": [_whole(shape)]}
        custom = [p for p in ("lasagna_input", "fibres") if p in paths or parameters.get(p)]
        if not custom:
            return result
        source = str(paths["source"]) if "source" in paths else source
        _require(isinstance(source, str) and bool(source), "Select a public CT from the Studio catalog.")
        ct = _ct_frame(source, parameters)
        result.update(shape_zyx=ct["shape"], ct_source=source)
        regions = [_whole(ct["shape"])]
        for parameter in custom:
            _require(parameter in paths, "Custom inputs must reference a registered resource revision.")
            result["inputs"].append({"parameter": parameter})
            try:
                boxes = (
                    _lasagna(paths[parameter], ct) if parameter == "lasagna_input" else _fibres(paths[parameter], ct)
                )
            except _COVERAGE_ERRORS as error:
                result["errors"].append(_coverage_error(error, parameter))
                continue
            result["inputs"][-1]["regions"] = boxes
            regions = sorted({tuple(box) for a in regions for b in boxes if (box := _intersection(a, b))})
            _require(len(regions) <= MAX_REGIONS, "Coverage intersection exceeds 128 regions; simplify declarations.")
        if result["errors"]:
            return {**result, "status": "unknown", "regions": []}
        result.update(status="known", regions=merge_regions(regions))
        if not regions:
            result.update(
                status="incompatible",
                errors=[
                    {
                        "code": "COVERAGE_EMPTY",
                        "message": "Selected inputs have no shared coverage.",
                        "field_path": "roi",
                    }
                ],
            )
    except _COVERAGE_ERRORS as error:
        result.update(status="unknown", regions=[], errors=[_coverage_error(error, parameter)])
    return result


def ct_frame(source: str, parameters: dict) -> dict:
    return _ct_frame(source, parameters)


def lasagna_boxes(path: str, ct: dict) -> list:
    return _lasagna(Path(path), ct)


def ome_geometry(attrs: dict | None, selected: str, scale: int, ct: dict) -> None:
    _ome_geometry(attrs, selected, scale, ct)


def channel_array(array: dict, level: int, ct: dict) -> None:
    validate_channel_array(array, level, ct)


def zarr_inventory(root: str) -> dict | None:
    return zarr_metadata(Path(root))
