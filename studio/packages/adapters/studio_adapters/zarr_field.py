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
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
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
DEFAULT_PREFETCH_WORKERS = 8
DEFAULT_DNS_TTL_SECONDS = 60.0
_MAX_HOST_LOCKS = 256
_CACHE_NAME_RE = re.compile(r"[0-9a-f]{64}-[0-9a-f]{64}")


class _PrefetchCancelled(Exception):
    """Internal signal to stop in-flight prefetch workers after an error."""


class _DNSCache:
    """Thread-safe short-TTL cache of verified public hostnames."""

    def __init__(self, ttl: float = DEFAULT_DNS_TTL_SECONDS):
        self._ttl = ttl
        self._lock = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}
        self._verified: dict[str, float] = {}
        self._generation = 0

    def _prune_locked(self, now: float) -> None:
        expired = [h for h, exp in self._verified.items() if now >= exp]
        for h in expired:
            self._verified.pop(h, None)
        if len(self._host_locks) >= _MAX_HOST_LOCKS:
            for h in list(self._host_locks):
                if h not in self._verified and not self._host_locks[h].locked():
                    self._host_locks.pop(h, None)

    def _lock_for(self, host: str, now: float) -> threading.Lock:
        with self._lock:
            lock = self._host_locks.get(host)
            if lock is None:
                self._prune_locked(now)
                lock = threading.Lock()
                if len(self._host_locks) < _MAX_HOST_LOCKS:
                    self._host_locks[host] = lock
            return lock

    def verify(self, host: str, check) -> None:
        now = time.monotonic()
        with self._lock:
            expires_at = self._verified.get(host)
            if expires_at is not None and now < expires_at:
                return
            gen = self._generation
        host_lock = self._lock_for(host, now)
        with host_lock:
            now = time.monotonic()
            with self._lock:
                expires_at = self._verified.get(host)
                if expires_at is not None and now < expires_at:
                    return
            try:
                check(host)
            except BaseException:
                with self._lock:
                    if host not in self._verified and self._host_locks.get(host) is host_lock:
                        self._host_locks.pop(host, None)
                raise
            with self._lock:
                if self._generation == gen:
                    self._verified[host] = time.monotonic() + self._ttl

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._verified.clear()
            self._host_locks.clear()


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


def _check_public_dns(host):
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise ValueError("stream host is unavailable") from None
    if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
        raise ValueError("private stream network destination")


def _safe_url(url, *, redirect=False, dns=False, dns_cache=None):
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
        if dns_cache is not None:
            dns_cache.verify(host, _check_public_dns)
        else:
            _check_public_dns(host)
    return url


def _fetch(client, url, limit, *, optional=False, dns_cache=None, cancel=None):
    # Redirect locations and signed queries are never persisted or included in errors.
    try:
        for _ in range(6):
            if cancel is not None and cancel.is_set():
                raise _PrefetchCancelled()
            _safe_url(url, redirect=True, dns=True, dns_cache=dns_cache)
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
                    if cancel is not None and cancel.is_set():
                        raise _PrefetchCancelled()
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
        if client is None:
            pool_size = max(DEFAULT_PREFETCH_WORKERS, 16)
            self._client = httpx.Client(
                trust_env=False,
                limits=httpx.Limits(max_connections=pool_size, max_keepalive_connections=pool_size),
            )
        else:
            self._client = client
        self._dns_cache = _DNSCache()
        self._root = Path(cache_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        if any(p.is_symlink() for p in (self._root, *self._root.parents)):
            if self._owned:
                self._client.close()
            raise ValueError("cache path must not contain symlinks")
        # No lock files or sidecars: cache contents are only atomic verified objects.
        self._prefix = hashlib.sha256(json.dumps(self._descriptor, sort_keys=True).encode()).hexdigest()
        self._cache_lock = threading.Lock()
        self._cache_index: OrderedDict[str, int] = OrderedDict()
        self._cache_bytes_used = 0
        try:
            with self._cache_lock:
                self._scan_cache_locked()
                self._evict_locked(0)
        except BaseException:
            if self._owned:
                self._client.close()
            raise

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

    def _scan_cache_locked(self):
        entries = []
        with os.scandir(self._root) as it:
            for entry in it:
                if _CACHE_NAME_RE.fullmatch(entry.name):
                    if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                        raise ValueError("unsafe stream cache object")
                    st = entry.stat(follow_symlinks=False)
                    entries.append((st.st_mtime_ns, entry.name, st.st_size))
        entries.sort(key=lambda item: (item[0], item[1]))
        self._cache_index = OrderedDict((name, size) for _, name, size in entries)
        self._cache_bytes_used = sum(self._cache_index.values())

    def _evict_locked(self, extra):
        if self._cache_bytes_used + extra <= self._disk_budget:
            return
        resynced = False
        while self._cache_bytes_used + extra > self._disk_budget and self._cache_index:
            name, size = self._cache_index.popitem(last=False)
            path = self._root / name
            try:
                path.unlink()
                self._cache_bytes_used = max(0, self._cache_bytes_used - size)
            except FileNotFoundError:
                if not resynced:
                    resynced = True
                    self._scan_cache_locked()
                else:
                    self._cache_bytes_used = max(0, self._cache_bytes_used - size)

    def _evict(self, extra):
        with self._cache_lock:
            self._evict_locked(extra)

    def _object(self, path, *, cancel=None):
        self._check()
        if cancel is not None and cancel.is_set():
            raise _PrefetchCancelled()
        record = self._records[path]
        target = self._cache_path(path)
        if target.is_symlink():
            raise ValueError("unsafe stream cache symlink")
        if target.exists():
            with target.open("rb") as stream:
                raw = stream.read(record["bytes"] + 1)
            _verify(raw, record)
            os.utime(target, None)
            with self._cache_lock:
                name = target.name
                if name in self._cache_index:
                    self._cache_index.move_to_end(name)
                else:
                    self._cache_index[name] = len(raw)
                    self._cache_bytes_used += len(raw)
            return raw
        raw = _verify(
            _fetch(
                self._client,
                self._descriptor["source"]["base_url"] + path,
                record["bytes"],
                dns_cache=self._dns_cache,
                cancel=cancel,
            ),
            record,
        )
        if cancel is not None and cancel.is_set():
            raise _PrefetchCancelled()
        if len(raw) <= self._disk_budget:
            pending = target.with_name(target.name + "." + uuid.uuid4().hex + ".pending")
            try:
                with pending.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                with self._cache_lock:
                    if cancel is not None and cancel.is_set():
                        raise _PrefetchCancelled()
                    if target.is_symlink():
                        raise ValueError("unsafe stream cache symlink")
                    existing = self._cache_index.pop(target.name, None)
                    if existing is not None:
                        self._cache_bytes_used = max(0, self._cache_bytes_used - existing)
                    try:
                        self._evict_locked(len(raw))
                        pending.replace(target)
                    except BaseException:
                        if (
                            existing is not None
                            and target.name not in self._cache_index
                            and target.exists()
                            and not target.is_symlink()
                        ):
                            self._cache_index[target.name] = existing
                            self._cache_bytes_used += existing
                        raise
                    rescan_existing = self._cache_index.pop(target.name, None)
                    if rescan_existing is not None:
                        self._cache_bytes_used = max(0, self._cache_bytes_used - rescan_existing)
                    self._cache_index[target.name] = len(raw)
                    self._cache_bytes_used += len(raw)
            finally:
                pending.unlink(missing_ok=True)
        return raw

    def _prefetch_one(self, path, cancel):
        try:
            self._object(path, cancel=cancel)
        except _PrefetchCancelled:
            return

    def _prefetch(self, paths, workers):
        cancel = threading.Event()
        first_error = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._prefetch_one, path, cancel): path for path in paths}
            try:
                for future in as_completed(futures):
                    try:
                        future.result()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                            cancel.set()
                            for pending_future in futures:
                                pending_future.cancel()
                        break
            finally:
                cancel.set()
                for pending_future in futures:
                    pending_future.cancel()
        if first_error is not None:
            raise first_error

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
        crop_bytes = math.prod(shape) * 10
        if crop_bytes + max(working, receipt_bytes * 4) > self._memory_budget:
            raise ValueError("crop and decode working memory exceed memory budget")
        missing = []
        seen = set()
        for key in keys:
            if key not in self._receipts:
                receipt_path = "receipts/" + "/".join(map(str, key)) + ".json"
                target = self._cache_path(receipt_path)
                if target.name not in seen:
                    seen.add(target.name)
                    if target.is_symlink():
                        raise ValueError("unsafe stream cache symlink")
                    if not target.exists():
                        missing.append(receipt_path)
            for array in self._arrays.values():
                suffix = array["meta"].get("dimension_separator", ".").join(map(str, key))
                obj_path = array["path"] + "/" + suffix
                target = self._cache_path(obj_path)
                if target.name not in seen:
                    seen.add(target.name)
                    if target.is_symlink():
                        raise ValueError("unsafe stream cache symlink")
                    if not target.exists():
                        missing.append(obj_path)
        if len(missing) > 1 and self._disk_budget > 0:
            batch = []
            batch_bytes = 0
            for path in missing:
                size = self._records[path]["bytes"]
                if batch_bytes + size <= self._disk_budget:
                    batch.append(path)
                    batch_bytes += size
            if len(batch) > 1:
                max_obj_bytes = max(self._records[path]["bytes"] for path in batch)
                mem_workers = max(1, (self._memory_budget - crop_bytes) // max(1, 2 * max_obj_bytes))
                workers = min(DEFAULT_PREFETCH_WORKERS, len(batch), mem_workers)
                if workers > 1:
                    self._prefetch(batch, workers)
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
        self._dns_cache.clear()
        self._receipts.clear()
        self._closed = True

    def __enter__(self):
        self.validate()
        return self

    def __exit__(self, *exc):
        self.close()
