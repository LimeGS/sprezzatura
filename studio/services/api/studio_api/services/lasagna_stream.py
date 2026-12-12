"""Metadata-only imports of public Lasagna fields; channel payloads remain remote."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import httpx
from sqlalchemy.orm import Session
from studio_contracts.digests import digest

from ..errors import ApiError
from ..storage import MAX_METADATA_READ, validate_remote_url
from . import science

BUCKET = "https://huggingface.co/buckets/SharpMeow/lasagna-fields/resolve/"
CHANNELS = ("cos", "grad_mag", "nx", "ny")


def validate_url(url: str, *, redirect: bool = False) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    allowed = (
        url.startswith(BUCKET)
        if not redirect
        else (host in {"huggingface.co", "hf.co"} or host.endswith((".huggingface.co", ".hf.co")))
    )
    if (
        not allowed
        or parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
        or parsed.fragment
        or (parsed.query and not redirect)
        or "%" in parsed.path
        or any(p in {".", ".."} for p in unquote(parsed.path).split("/"))
    ):
        raise ApiError(
            422,
            "UNSAFE_STREAM_URL",
            "Use a public Lasagna Fields bucket URL without credentials, query parameters or path traversal",
        )
    return validate_remote_url(url, [])


def fetch_json(url: str, *, optional: bool = False) -> tuple[dict | None, bytes]:
    for _ in range(6):
        validate_url(url, redirect=True)
        with httpx.stream(
            "GET", url, timeout=20, follow_redirects=False, headers={"Accept-Encoding": "identity"}
        ) as response:
            if response.status_code in {301, 302, 303, 307, 308}:
                url = urljoin(url, response.headers.get("location", ""))
                continue
            if response.status_code == 404 and optional:
                return None, b""
            if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
                raise ApiError(
                    422,
                    "STREAM_METADATA_UNAVAILABLE",
                    "Remote Lasagna metadata is unavailable or has unsupported encoding",
                )
            raw = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                raw.extend(chunk)
                if len(raw) > MAX_METADATA_READ:
                    raise ApiError(413, "STREAM_METADATA_TOO_LARGE", "Lasagna metadata exceeds the read budget")
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as error:
            raise ApiError(422, "INVALID_STREAM_METADATA", "Invalid remote JSON metadata") from error
        if not isinstance(value, dict):
            raise ApiError(422, "INVALID_STREAM_METADATA", "Remote metadata must be a JSON object")
        return value, bytes(raw)
    raise ApiError(422, "STREAM_REDIRECT_LIMIT", "Too many metadata redirects")


def _ome_geometry(attrs: dict | None, selected: str, scale: int, ct: dict) -> None:
    """OME pitch/origin of a Lasagna channel against the CT base grid (checked in the CLI image)."""
    science.call("geometry.ome", attrs=attrs, selected=selected, scale=scale, ct=ct)


def validate_channel_array(array: dict, level: int, ct: dict) -> None:
    """Channel grid, dtype and codec against the manifest base grid (checked in the CLI image)."""
    science.call("geometry.channel", array=array, level=level, ct=ct)


def materialize_stream(session: Session, project_id: str, request: dict, destination: Path) -> tuple[Path, dict]:
    from .coverage import lasagna_boxes
    from .lasagna_binding import selected_ct

    source_url = validate_url(request.get("source_url") or "")
    if not urlsplit(source_url).path.endswith(".lasagna.json"):
        raise ApiError(
            422, "LASAGNA_MANIFEST_REQUIRED", "Paste the .lasagna.json URL, not a TAR archive or Zarr channel"
        )
    ct = selected_ct(session, project_id, request)
    snapshots = {}
    total = 0

    def load(url, *, optional=False):
        nonlocal total
        value, raw = fetch_json(url, optional=optional)
        total += len(raw)
        if total > MAX_METADATA_READ:
            raise ApiError(413, "STREAM_METADATA_TOO_LARGE", "Combined Lasagna metadata exceeds 8 MiB")
        if raw:
            snapshots[url] = raw
        return value

    def member(relative):
        if (
            not isinstance(relative, str)
            or not relative
            or "%" in relative
            or any(p in {".", ".."} for p in relative.split("/"))
        ):
            raise ApiError(422, "UNSAFE_STREAM_MEMBER", "Invalid Lasagna metadata/channel path")
        url = validate_url(urljoin(source_url, relative))
        if not url.startswith(source_url.rsplit("/", 1)[0] + "/"):
            raise ApiError(
                422, "UNSAFE_STREAM_MEMBER", "Lasagna channels and provenance must stay in the selected field folder"
            )
        return url

    manifest = load(source_url)
    try:
        for key in ("source_to_base", "grad_mag_encode_scale", "grad_mag_factor"):
            value = manifest.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(key)
    except (ValueError, OverflowError) as error:
        raise ApiError(
            422, "STREAM_CALIBRATION", "Lasagna calibration factors must be positive finite numbers"
        ) from error
    original = snapshots[source_url]
    if manifest.get("ct_source") is not None:
        if manifest["ct_source"] != ct:
            raise ApiError(422, "STREAM_CT_MISMATCH", "Producer CT identity differs from the selected CT")
        binding = "PRODUCER_IDENTITY"
    else:
        if not request.get("confirm_ct_binding"):
            raise ApiError(
                422, "STREAM_BINDING_REQUIRED", "Confirm that this Lasagna uses the selected CT's native base grid"
            )
        binding = "USER_CONFIRMED"
    normalized = {**manifest, "ct_source": ct, "required_transport": "vc_reader.DiskCache"}
    groups = manifest.get("groups")
    if not isinstance(groups, dict) or set(groups) != set(CHANNELS):
        raise ApiError(
            422, "STREAM_CHANNELS", "Lasagna requires cos, grad_mag, nx and ny without unsupported validity masks"
        )
    normalized["groups"] = {}
    for name in CHANNELS:
        group = groups[name]
        level = group.get("scaledown")
        if type(level) is not int or not 0 <= level <= 16 or group.get("channels") != [name]:
            raise ApiError(422, "STREAM_CHANNEL_GRID", "Invalid Lasagna channel/scaledown declaration")
        url = member(group.get("zarr"))
        array = load(url + "/.zarray")
        validate_channel_array(array, level, ct)
        direct = load(url + "/.zattrs", optional=True)
        attrs = load(url.rsplit("/", 1)[0] + "/.zattrs", optional=True)
        if direct and direct.get("multiscales"):
            raise ApiError(422, "STREAM_CHANNEL_GRID", "Lasagna groups must name direct arrays, not pyramid roots")
        _ome_geometry(attrs, url.rsplit("/", 1)[1], 2**level, ct)
        normalized["groups"][name] = {**group, "zarr": url, "metadata_sha256": digest([attrs, direct, array])}
    if manifest.get("provenance"):
        provenance_url = member(manifest["provenance"])
        load(provenance_url)
        normalized["provenance"] = str(destination / "provenance.json")
    else:
        provenance_url = None
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "original.lasagna.json").write_bytes(original)
    if provenance_url:
        (destination / "provenance.json").write_bytes(snapshots[provenance_url])
    metadata = destination / "metadata"
    metadata.mkdir()
    for index, raw in enumerate(snapshots.values()):
        (metadata / f"{index}.json").write_bytes(raw)
    normalized["studio_stream"] = {
        "source_url": source_url,
        "ct_binding": binding,
        "transport": "vc_reader.DiskCache",
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "metadata_sha256": {url: hashlib.sha256(raw).hexdigest() for url, raw in snapshots.items()},
    }
    path = destination / "stream.lasagna.json"
    path.write_text(json.dumps(normalized, sort_keys=True, allow_nan=False))
    lasagna_boxes(path, ct)
    return path, {
        "kind": "json",
        "payload": normalized,
        "streaming_lasagna": True,
        "source_url": source_url,
        "ct_binding": binding,
        "metadata_bytes": total,
    }
