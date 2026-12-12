"""Pinned, read-only public HF Zarr v2 crops for the existing mesh extractor.

Descriptors contain bounded exact metadata snapshots, never field payloads.
Serial readers retain no decoded chunks; memory_bytes bounds crop + IO/decode
working buffers. Give each reader its own cache directory.
"""

from __future__ import annotations

import hashlib
import ipaddress
import itertools
import json
import math
import os
import re
import socket
import struct
import uuid
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import httpx
import numpy as np
from numcodecs import Blosc
from numcodecs import __version__ as codec_version
from numcodecs.blosc import VERSION_STRING, list_compressors

MAX_METADATA = 8 << 20
MAX_CHUNK = 32 << 20
SCHEMA = "studio-zarr-stream-v1"


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("nonfinite JSON constant")

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError("metadata must be a JSON object")
    return value


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid integer byte count or dimension")
    return value


def _triple(value, minimum=0):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3:
        raise ValueError("expected a ZYX triple")
    return tuple(_integer(int(n) if isinstance(n, np.integer) else n, minimum) for n in value)


def _member(path):
    if (
        not isinstance(path, str)
        or len(path) > 1024
        or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", path)
        or any(p in {".", ".."} for p in path.split("/"))
    ):
        raise ValueError("unsafe bundle member path")
    return path


def _safe_url(url, *, redirect=False, dns=False):
    p = urlsplit(url)
    path = unquote(p.path, errors="strict") if redirect else p.path
    host = p.hostname or ""
    allowed = host in {"huggingface.co", "hf.co"}
    if redirect:
        allowed |= host.endswith((".huggingface.co", ".hf.co"))
    if (
        not allowed
        or p.scheme != "https"
        or p.username
        or p.password
        or p.port not in (None, 443)
        or p.fragment
        or (p.query and not redirect)
        or "%" in path
        or "\\" in path
        or any(c.isspace() or ord(c) < 32 for c in url)
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in path)
        or any(part in {".", ".."} for part in path.split("/"))
    ):
        raise ValueError("unsafe stream URL; use a public HTTPS Hugging Face dataset without credentials")
    if dns:
        try:
            addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except socket.gaierror:
            raise ValueError("stream host is unavailable") from None
        if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
            raise ValueError("private stream network destination")
    return url


def _fetch(client, url, limit, *, optional=False):
    # Redirect locations and signed queries are never persisted or included in errors.
    try:
        for _ in range(6):
            _safe_url(url, redirect=True, dns=True)
            with client.stream(
                "GET", url, follow_redirects=False, timeout=20, headers={"Accept-Encoding": "identity"}, auth=None
            ) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("stream redirect has no destination")
                    url = urljoin(url, location)
                    continue
                if optional and response.status_code == 404:
                    return None
                if response.status_code != 200:
                    raise ValueError("stream object unavailable (HTTP " + str(response.status_code) + ")")
                if response.headers.get("content-encoding", "identity") != "identity":
                    raise ValueError("encoded HTTP responses are unsupported")
                length = response.headers.get("content-length")
                if length is not None and (not length.isdigit() or int(length) > limit):
                    raise ValueError("stream response exceeds byte budget")
                raw = bytearray()
                for block in response.iter_bytes(chunk_size=65536):
                    if len(raw) + len(block) > limit:
                        raise ValueError("stream response exceeds byte budget")
                    raw.extend(block)
                return bytes(raw)
    except httpx.HTTPError:
        raise ValueError("stream transport failed") from None
    raise ValueError("stream redirect limit exceeded")


def _record(value, *, limit=MAX_CHUNK):
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", value["sha256"])
        or _integer(value.get("bytes"), 1) > limit
    ):
        raise ValueError("invalid stream object hash/byte count")
    return {"bytes": value["bytes"], "sha256": value["sha256"]}


def _verify(raw, record):
    if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("stream object hash/byte count differs")
    return raw


def _geometry(value):
    if not isinstance(value, dict) or not isinstance(value.get("frame"), str) or not value["frame"].strip():
        raise ValueError("explicit geometry frame is required")
    for key in ("voxel_um", "sheet_step"):
        n = value.get(key)
        if type(n) not in (int, float) or not math.isfinite(n) or n <= 0:
            raise ValueError("positive finite geometry units/calibration required")
    for key in ("origin_xyz", "spacing_xyz"):
        v = value.get(key)
        if (
            not isinstance(v, list)
            or len(v) != 3
            or any(type(n) not in (int, float) or not math.isfinite(n) for n in v)
            or (key == "spacing_xyz" and any(n <= 0 for n in v))
        ):
            raise ValueError("invalid geometry XYZ vector")
    shape = _triple(value.get("shape_zyx"), 1)
    if math.prod(shape) > np.iinfo(np.intp).max:
        raise ValueError("geometry shape exceeds indexing capacity")
    return shape


def _array(meta, *, mask=False):
    shape, chunks = _triple(meta.get("shape"), 1), _triple(meta.get("chunks"), 1)
    try:
        dtype = np.dtype(meta.get("dtype"))
    except (TypeError, ValueError):
        raise ValueError("unsupported Zarr dtype") from None
    if (
        meta.get("zarr_format") != 2
        or not isinstance(meta.get("dtype"), str)
        or dtype.kind not in ("bu" if mask else "iuf")
        or dtype.itemsize > 8
        or (mask and dtype.itemsize != 1)
        or math.prod(chunks) * dtype.itemsize > MAX_CHUNK
        or meta.get("order") not in ("C", "F")
        or meta.get("dimension_separator", ".") not in ("/", ".")
        or meta.get("filters") not in (None, [])
    ):
        raise ValueError("unsupported Zarr v2 scalar/mask layout, filters or chunk size")
    compressor = meta.get("compressor")
    codec = None
    if compressor is not None:
        if (
            not isinstance(compressor, dict)
            or compressor.get("id") != "blosc"
            or compressor.keys() - {"id", "cname", "clevel", "shuffle", "blocksize"}
            or compressor.get("cname", "lz4") not in list_compressors()
            or type(compressor.get("clevel", 5)) is not int
            or not 0 <= compressor.get("clevel", 5) <= 9
            or type(compressor.get("shuffle", 1)) is not int
            or compressor.get("shuffle", 1) not in (0, 1, 2)
            or type(compressor.get("blocksize", 0)) is not int
            or not 0 <= compressor.get("blocksize", 0) <= MAX_CHUNK
        ):
            raise ValueError("unsupported or unsafe Zarr compressor")
        codec = Blosc(**{k: v for k, v in compressor.items() if k != "id"})
    return dict(shape=shape, chunks=chunks, dtype=dtype, codec=codec, meta=meta)


def _unpack(descriptor):
    if descriptor.get("schema") != SCHEMA:
        raise ValueError("unsupported stream descriptor schema")
    source = descriptor["source"]
    _safe_url(source["url"])
    _safe_url(source["base_url"])
    repo = _member(source["repo_id"])
    revision = source["revision"]
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("stream requires an immutable HF commit")
    prefix = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
    if not source["base_url"].startswith(prefix) or not source["base_url"].endswith("/"):
        raise ValueError("stream base URL differs from pinned repository/commit")
    metadata, total = {}, 0
    for path, snapshot in descriptor["metadata"].items():
        _member(path)
        raw = snapshot["text"].encode("utf-8")
        total += len(raw)
        if total > MAX_METADATA:
            raise ValueError("aggregate stream metadata exceeds budget")
        metadata[path] = _json(_verify(raw, _record(snapshot, limit=MAX_METADATA)))
    field, complete, manifest = (metadata[n] for n in ("field.json", "COMPLETE.json", "manifest.json"))
    binding = descriptor["metadata"]["field.json"]["sha256"]
    if (
        field.get("schema") != "winding-field-zarr-v1"
        or field.get("completion") != "COMPLETE.json"
        or field.get("receipts") != "receipts/{z}/{y}/{x}.json"
        or complete.get("schema") != "winding-field-zarr-complete-v1"
        or complete.get("status") != "DATA_UPLOAD_COMPLETE"
        or complete.get("binding") != binding
        or manifest.get("schema") != "winding-field-zarr-manifest-v1"
        or manifest.get("binding") != binding
        or _record(complete["manifest"], limit=MAX_METADATA)
        != _record(descriptor["metadata"]["manifest.json"], limit=MAX_METADATA)
    ):
        raise ValueError("field/completion/manifest binding differs")
    shape = _geometry(field["geometry"])
    if descriptor["geometry"] != field["geometry"]:
        raise ValueError("stream geometry differs from source")
    selection = field["arrays"]
    if (
        not isinstance(selection, dict)
        or "phi" not in selection
        or selection.keys() - {"phi", "valid", "observed"}
        or len(set(selection.values())) != len(selection)
    ):
        raise ValueError("explicit unambiguous scalar array selection required")
    observation = field.get("observation_support", {}).get("available", "observed" in selection)
    if type(observation) is not bool or descriptor.get("observation_available") is not observation:
        raise ValueError("observation support declaration differs")
    arrays = {}
    for name, path in selection.items():
        _member(path)
        if name == "observed":
            continue  # An unavailable sentinel is neither fetched nor used as support.
        arrays[name] = _array(metadata[path + "/.zarray"], mask=name != "phi")
        arrays[name]["path"] = path
        attrs = metadata.get(path + "/.zattrs", {})
        if attrs.get("_ARRAY_DIMENSIONS", list("zyx")) != list("zyx"):
            raise ValueError("Zarr axes must be ZYX")
        if arrays[name]["shape"] != shape or arrays[name]["chunks"] != _triple(field["chunk_shape_zyx"], 1):
            raise ValueError("array/mask grid differs from field geometry")
    chunks, records = {}, {}
    for row in manifest["chunks"]:
        key = _triple(row["key"])
        if key in chunks or any(k * c >= n for k, c, n in zip(key, arrays["phi"]["chunks"], shape)):
            raise ValueError("duplicate or out-of-grid manifest chunk")
        files = row["files"]
        receipt = "receipts/" + "/".join(map(str, key)) + ".json"
        expected = {receipt}
        for name, path in selection.items():
            separator = arrays.get(name, arrays["phi"])["meta"].get("dimension_separator", ".")
            expected.add(path + "/" + separator.join(map(str, key)))
        if set(files) != expected:
            raise ValueError("manifest chunk ownership differs")
        for path, record in files.items():
            _member(path)
            records[path] = _record(record, limit=MAX_METADATA if path == receipt else MAX_CHUNK)
        chunks[key] = files
    if len(chunks) != math.prod((n + c - 1) // c for n, c in zip(shape, arrays["phi"]["chunks"])):
        raise ValueError("incomplete chunk manifest")
    return field, arrays, chunks, records


def inspect_stream(url: str, client: httpx.Client | None = None) -> dict:
    """Inspect a public dataset (or resolve/tree URL), freeze a commit and metadata.

    Other hosts/unversioned ordinary arrays are intentionally rejected: no safe
    per-object strong identity is available from those URLs alone.
    """
    _safe_url(url)
    parts = urlsplit(url).path.strip("/").split("/")
    if len(parts) < 3 or parts[0] != "datasets":
        raise ValueError("use a public HF dataset or pinned bundle field.json URL")
    repo, revision, folder = "/".join(parts[1:3]), "main", ""
    _member(repo)
    if len(parts) > 3:
        if len(parts) < 5 or parts[3] not in ("tree", "resolve"):
            raise ValueError("unsupported HF dataset URL")
        revision = _member(parts[4])
        rest = parts[5:]
        if rest and rest[-1] == "field.json":
            rest.pop()
        folder = (_member("/".join(rest)) + "/") if rest else ""
    owned = client is None
    client = client or httpx.Client(trust_env=False)
    try:
        if re.fullmatch("[0-9a-f]{40}", revision) is None:
            info = _json(_fetch(client, f"https://huggingface.co/api/datasets/{repo}/revision/{revision}", 1 << 20))
            if info.get("private") is not False or info.get("gated") not in (False, None):
                raise ValueError("only public ungated datasets are supported")
            revision = info["sha"]
        if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("HF did not resolve an immutable commit")
        base = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{folder}"
        snapshots, total = {}, 0

        def load(path, *, optional=False):
            nonlocal total
            path = _member(path)
            raw = _fetch(client, base + path, MAX_METADATA - total, optional=optional)
            if raw is None:
                return {}
            total += len(raw)
            snapshots[path] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), text=raw.decode("utf-8"))
            return _json(raw)

        field = load("field.json")
        if field.get("schema") != "winding-field-zarr-v1":
            raise ValueError("unsupported field bundle; strong per-chunk identity required")
        load("COMPLETE.json")
        load("manifest.json")
        for name, path in field["arrays"].items():
            if name == "observed":
                continue
            load(_member(path) + "/.zarray")
            load(path + "/.zattrs", optional=True)
        descriptor = dict(
            schema=SCHEMA,
            source=dict(url=url, repo_id=repo, revision=revision, base_url=base),
            geometry=field["geometry"],
            metadata=snapshots,
            observation_available=field.get("observation_support", {}).get("available", "observed" in field["arrays"]),
        )
        _unpack(descriptor)
        return descriptor
    except (KeyError, TypeError, AttributeError, OverflowError):
        raise ValueError("malformed stream bundle metadata") from None
    finally:
        if owned:
            client.close()


class ZarrFieldSource:
    """Owned float64 half-open ZYX crops and finite, declared valid support.

    validate(hashes=True) verifies retained cached payloads, NOT a volume scan.
    Every fetched/cached encoded object is hash-checked before decode, and each
    touched spatial chunk's publication receipt is bound to the manifest.
    """

    def __init__(self, descriptor, *, cache_dir, cache_bytes=512 << 20, memory_bytes=64 << 20, client=None):
        try:
            self._descriptor = _json(json.dumps(descriptor, allow_nan=False))
            _, self._arrays, _, self._records = _unpack(self._descriptor)
        except (KeyError, TypeError, AttributeError, OverflowError):
            raise ValueError("malformed stream descriptor metadata") from None
        self._disk_budget, self._memory_budget = _integer(cache_bytes), _integer(memory_bytes, 1)
        geometry = self._descriptor["geometry"]
        self.shape = _geometry(geometry)
        self.origin, self.spacing = (np.array(geometry[k], dtype=np.float64) for k in ("origin_xyz", "spacing_xyz"))
        self.origin.flags.writeable = self.spacing.flags.writeable = False
        self.voxel_um, self.sheet_step = geometry["voxel_um"], geometry["sheet_step"]
        self._implementation = dict(
            sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            numpy=np.__version__,
            numcodecs=codec_version,
            blosc=VERSION_STRING,
        )
        self._closed, self._receipts = False, set()
        self._owned = client is None
        self._client = client or httpx.Client(trust_env=False)
        self._root = Path(cache_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        if any(p.is_symlink() for p in (self._root, *self._root.parents)):
            if self._owned:
                self._client.close()
            raise ValueError("cache path must not contain symlinks")
        # No lock files or sidecars: cache contents are only atomic verified objects.
        self._prefix = hashlib.sha256(json.dumps(self._descriptor, sort_keys=True).encode()).hexdigest()
        self._evict(0)

    @property
    def identity(self):
        return dict(
            field=dict(kind="zarr", stream=deepcopy(self._descriptor)),
            geometry=deepcopy(self._descriptor["geometry"]),
            implementation=deepcopy(self._implementation),
        )

    def _check(self):
        if self._closed:
            raise RuntimeError("field source is closed")
        if self._root.is_symlink() or not self._root.is_dir():
            raise ValueError("stream cache directory changed")

    def _cache_path(self, path):
        return self._root / (self._prefix + "-" + self._records[path]["sha256"])

    def _evict(self, extra):
        entries = []
        for path in self._root.iterdir():
            if re.fullmatch("[0-9a-f]{64}-[0-9a-f]{64}", path.name):
                if path.is_symlink() or not path.is_file():
                    raise ValueError("unsafe stream cache object")
                entries.append((path.stat().st_mtime_ns, path, path.stat().st_size))
        total = sum(n for _, _, n in entries)
        for _, path, size in sorted(entries):
            if total + extra <= self._disk_budget:
                break
            path.unlink()
            total -= size

    def _object(self, path):
        self._check()
        record = self._records[path]
        target = self._cache_path(path)
        if target.is_symlink():
            raise ValueError("unsafe stream cache symlink")
        if target.exists():
            with target.open("rb") as stream:
                raw = stream.read(record["bytes"] + 1)
            _verify(raw, record)
            os.utime(target, None)
            return raw
        raw = _verify(_fetch(self._client, self._descriptor["source"]["base_url"] + path, record["bytes"]), record)
        if len(raw) <= self._disk_budget:
            self._evict(len(raw))
            pending = target.with_name(target.name + "." + uuid.uuid4().hex + ".pending")
            try:
                with pending.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
        return raw

    def _receipt(self, key):
        if key in self._receipts:
            return
        path = "receipts/" + "/".join(map(str, key)) + ".json"
        receipt = _json(self._object(path))
        logical = [min(c, n - k * c) for k, c, n in zip(key, self._arrays["phi"]["chunks"], self.shape)]
        if (
            receipt.get("schema") != "winding-field-zarr-chunk-v1"
            or receipt.get("key") != list(key)
            or receipt.get("shape_zyx") != logical
            or receipt.get("binding") != self._descriptor["metadata"]["field.json"]["sha256"]
        ):
            raise ValueError("chunk receipt binding or geometry differs")
        for name, array in self._arrays.items():
            suffix = array["meta"].get("dimension_separator", ".").join(map(str, key))
            if _record(receipt["arrays"][name]) != self._records[array["path"] + "/" + suffix]:
                raise ValueError("chunk receipt differs from complete manifest")
        self._receipts.add(key)

    def _decode(self, array, key):
        suffix = array["meta"].get("dimension_separator", ".").join(map(str, key))
        raw = self._object(array["path"] + "/" + suffix)
        edge = tuple(min(c, n - k * c) for k, c, n in zip(key, array["chunks"], self.shape))
        sizes = {math.prod(s) * array["dtype"].itemsize: s for s in (edge, array["chunks"])}
        if array["codec"] is not None:
            if len(raw) < 16:
                raise ValueError("truncated Blosc chunk")
            decoded, block, encoded = struct.unpack_from("<III", raw, 4)
            if decoded not in sizes or encoded != len(raw) or block > decoded:
                raise ValueError("Blosc decoded chunk shape/size differs")
            try:
                data = array["codec"].decode(raw)
            except (RuntimeError, ValueError):
                raise ValueError("Zarr chunk decode failed") from None
        else:
            data = raw
        if len(data) not in sizes:
            raise ValueError("decoded chunk shape/size differs")
        return np.frombuffer(data, dtype=array["dtype"]).reshape(sizes[len(data)], order=array["meta"]["order"])

    def validate(self, *, hashes=False):
        self._check()
        if hashes:
            for path, record in self._records.items():
                cached = self._cache_path(path)
                if cached.exists() or cached.is_symlink():
                    if cached.is_symlink():
                        raise ValueError("unsafe cached stream object")
                    with cached.open("rb") as stream:
                        _verify(stream.read(record["bytes"] + 1), record)

    def read(self, lo, hi):
        self._check()
        lo, hi = _triple(lo), _triple(hi)
        if any(a >= b or b > n for a, b, n in zip(lo, hi, self.shape)):
            raise ValueError("field read outside grid")
        shape = tuple(b - a for a, b in zip(lo, hi))
        chunk = self._arrays["phi"]["chunks"]
        keys = list(itertools.product(*(range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, chunk))))
        # Include crop/support/finite scratch and simultaneous encoded/decode copies.
        working = max(
            (
                2 * math.prod(a["chunks"]) * a["dtype"].itemsize
                + 2
                * max(
                    self._records[a["path"] + "/" + a["meta"].get("dimension_separator", ".").join(map(str, k))][
                        "bytes"
                    ]
                    for k in keys
                )
                for a in self._arrays.values()
            ),
            default=0,
        )
        receipt_bytes = max(self._records["receipts/" + "/".join(map(str, k)) + ".json"]["bytes"] for k in keys)
        if math.prod(shape) * 10 + max(working, receipt_bytes * 4) > self._memory_budget:
            raise ValueError("crop and decode working memory exceed memory budget")
        values = np.empty(shape, np.float64)
        valid = np.ones(shape, bool)
        for key in keys:
            self._receipt(key)
            origin = tuple(k * c for k, c in zip(key, chunk))
            first = tuple(max(a, o) for a, o in zip(lo, origin))
            last = tuple(min(b, o + c) for b, o, c in zip(hi, origin, chunk))
            target = tuple(slice(a - low, b - low) for a, b, low in zip(first, last, lo))
            source = tuple(slice(a - o, b - o) for a, b, o in zip(first, last, origin))
            for name, array in self._arrays.items():
                block = self._decode(array, key)
                if name == "phi":
                    values[target] = block[source]
                else:
                    valid[target] = block[source] != 0
                del block
        valid &= np.isfinite(values)
        self._check()
        return values, valid

    def close(self):
        if not self._closed and self._owned:
            self._client.close()
        self._receipts.clear()
        self._closed = True

    def __enter__(self):
        self.validate()
        return self

    def __exit__(self, *exc):
        self.close()
