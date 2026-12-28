"""Read the pinned PHerc1447 field and level-zero CT without resampling."""

# Shared Linux POSIX cache for the native runner. A SHA-bound envelope is
# published only after decoding and shape validation. Flocks are per stripe.
import atexit
import fcntl
import hashlib
import json
import os
import random
import ssl
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from itertools import product
from pathlib import Path
from urllib.parse import urlsplit

import google_crc32c
import httpx
import numpy as np
from numcodecs import blosc, get_codec

_clients = {}
_clients_lock = threading.Lock()
_limit = int(os.getenv("SPZ_HTTP_JOBS", "16"))
if not 1 <= _limit <= 128:
    raise ValueError("SPZ_HTTP_JOBS must be between 1 and 128")
_slots = threading.BoundedSemaphore(_limit)


def _reset_worker():
    global _clients, _clients_lock, _slots
    _clients = {}
    _clients_lock = threading.Lock()
    _slots = threading.BoundedSemaphore(_limit)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_worker)


@atexit.register
def close_http():
    with _clients_lock:
        for c in _clients.values():
            c.close()
        _clients.clear()


def _https_only(request):
    if request.url.scheme != "https":
        raise ValueError("HTTPS redirect required")


def _client(url):
    proxies = urllib.request.getproxies()
    host = urlsplit(url).hostname
    proxy = (
        None
        if urllib.request.proxy_bypass(host)
        else proxies.get("https", proxies.get("all"))
    )
    with _clients_lock:
        if proxy not in _clients:
            _clients[proxy] = httpx.Client(
                verify=ssl.create_default_context(),
                trust_env=False,
                proxy=proxy,
                follow_redirects=True,
                max_redirects=8,
                event_hooks={"request": [_https_only]},
                limits=httpx.Limits(
                    max_connections=_limit,
                    max_keepalive_connections=_limit,
                    keepalive_expiry=75.0,
                ),
                timeout=httpx.Timeout(90.0, connect=20.0, pool=90.0),
            )
        return _clients[proxy]


@contextmanager
def cache_lock(path):
    # Never delete a lock file while another process may hold it.
    path = Path(path)
    # A field load can fetch an index while holding the data lock. Keep
    # the namespaces independent even when lock stripes collide.
    parent = path.parent / ".locks" / (path.suffix[1:] or "budget")
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / sha(path.name.encode())[:3]).open("ab") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def _load_checked(path, fetch, decode, limit):
    def validate(data):
        if len(data) > limit:
            raise ValueError("chunk too large")
        return decode(data)

    if path is None:
        data = fetch()
        if data is None:
            return None, None
        return validate(data), sha(data)
    path = Path(path)
    with cache_lock(path):
        try:
            with path.open("rb") as f:
                header = f.read(32)
                data = f.read(limit + 1)
            if len(data) <= limit and hashlib.sha256(data).digest() == header:
                try:
                    restored = validate(data)
                except (ValueError, RuntimeError):
                    pass
                else:
                    os.utime(path, None)
                    return restored, header.hex()
            path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        data = fetch()
        if data is None:
            return None, None
        restored = validate(data)
        digest = hashlib.sha256(data).digest()
        atomic(path, data, header=digest)
        return restored, digest.hex()


FIELD = (
    "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/"
    "resolve/c58fda022e2522da49bc8affa3eebdbbef437ad5/wsm_fibres/field_wsm_fibres.zarr"
)
CT = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/"
    "20250521151220-8.640um-1.2m-116keV-masked.zarr/0"
)
blosc.set_nthreads(1)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic(path, data, *, header=b""):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    try:
        with temp.open("xb") as fd:
            fd.write(header)
            fd.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fail_unless(ok, message):
    if not ok:
        raise ValueError(message)


def read_blob(url, byte=None, sparse=False, limit=64 << 20):
    """Byte spans are inclusive. A negative start denotes the shard footer."""
    if not url.startswith("https://"):
        try:
            with Path(url).open("rb") as f:
                if byte is None:
                    n = os.fstat(f.fileno()).st_size
                else:
                    start, end = byte
                    f.seek(start, 2 if start < 0 else 0)
                    n = -start if start < 0 else end - start + 1
                fail_unless(n <= limit, "blob exceeds size bound")
                data = f.read(n)
                fail_unless(len(data) == n, "short file")
                return data
        except FileNotFoundError:
            if sparse:
                return None
            raise
    if byte is None and url in (CT + "/.zarray", FIELD + "/zarr.json"):
        limit = min(limit, 4 << 20)
    headers = {"Accept-Encoding": "identity"}
    if byte:
        a, b = byte
        n = -a if a < 0 else b - a + 1
        fail_unless(0 < n <= limit, "invalid request span")
        headers["Range"] = f"bytes={a}" if a < 0 else f"bytes={a}-{b}"
    for retry in range(6):
        delay = 0
        try:
            with _slots, _client(url).stream("GET", url, headers=headers) as response:
                status = response.status_code
                if status == 404 and sparse:
                    return None
                if status in (408, 429, 500, 502, 503, 504):
                    after = response.headers.get("retry-after", "")
                    delay = min(60, int(after)) if after.isdigit() else 0
                    raise OSError(f"retryable status {status}")
                if status != (206 if byte else 200):
                    raise RuntimeError(f"unexpected HTTPS status {status}")
                if byte:
                    span, total = response.headers.get("Content-Range", "").split("/")
                    total = int(total)
                    low, high = (total + a, total - 1) if a < 0 else (a, b)
                    fail_unless(
                        0 <= low <= high < total and span == f"bytes {low}-{high}",
                        "unexpected response range",
                    )
                declared = response.headers.get("content-length")
                if declared is not None:
                    size = int(declared)
                    fail_unless(
                        0 <= size <= limit and (not byte or size == n),
                        "invalid byte count",
                    )
                data = bytearray()
                for block in response.iter_raw(chunk_size=131072):
                    if len(data) + len(block) > limit:
                        raise ValueError("byte budget exceeded")
                    data.extend(block)
                if (byte and len(data) != n) or (
                    declared is not None and len(data) != size
                ):
                    raise OSError("short HTTPS body")
                if url.startswith(CT + "/") and not byte:
                    tag = response.headers.get("etag", "").strip('"')
                    single_md5 = len(tag) == 32 and all(
                        c in "0123456789abcdefABCDEF" for c in tag
                    )
                    if (
                        single_md5
                        and hashlib.md5(data, usedforsecurity=False).hexdigest()
                        != tag.lower()
                    ):
                        raise OSError("CT ETag mismatch")
                return bytes(data)
        except (httpx.TransportError, OSError):
            if retry == 5:
                raise RuntimeError(
                    "HTTPS data transfer failed after 6 attempts"
                ) from None
        time.sleep(max(delay, min(20, 2**retry) + random.random() * 0.25))


class Store:
    def __init__(self, url, meta, cache, jobs):
        self.remote = url.startswith("https://")
        if self.remote:
            fail_unless(
                "?" not in url and "@" not in url, "use a credential-free HTTPS root"
            )
        self.url = url.rstrip("/") if self.remote else str(Path(url).resolve())
        raw = read_blob(self.url + "/" + meta, limit=4 << 20)
        self.metadata_sha = sha(raw)
        if self.url == CT:
            fail_unless(
                self.metadata_sha
                == "55afda2ebb68ddb376a33f87d8d624683162e9cef3bc7d36fc5fb92eb1b9fb60",
                "unexpected PHerc1447 CT metadata",
            )
        if self.url == FIELD:
            fail_unless(
                self.metadata_sha
                == "8c1e4f658fda730ce9715c374d6d6bd3544ff2ea782d3a1afac62749895061eb",
                "unexpected PHerc1447 field metadata",
            )
        self.meta = json.loads(raw)
        self.shape = np.array(self.meta["shape"], dtype="i8")
        self.cache = None
        if cache and self.remote:
            self.cache = Path(cache) / sha((self.url + self.metadata_sha).encode())[:32]
        fail_unless(1 <= jobs <= 32, "invalid worker count")
        self.jobs = jobs
        self.sparse = False
        self.proofs = {}

    def load(self, coord):
        coord = np.asarray(coord, dtype="i8")
        key = "_".join(map(str, coord))
        target = self.cache / (key + ".bin") if self.cache else None
        n = int(np.prod(self.chunk)) * self.dtype.itemsize

        def restore(data):
            raw = self.decode(data)
            fail_unless(len(raw) == n, "wrong chunk size")
            return np.frombuffer(raw, self.dtype).reshape(tuple(self.chunk))

        array, proof = _load_checked(
            target, lambda: self.request(coord), restore, max(1 << 20, n + (1 << 20))
        )
        if array is None:
            fail_unless(self.sparse, "missing chunk")
            self.proofs[key] = "sparse-fill"
            return np.zeros(tuple(self.chunk), dtype=self.dtype)
        self.proofs[key] = proof
        return array

    def read(self, low, high):
        low, high = np.asarray(low, int), np.asarray(high, int)
        fail_unless(
            np.all((0 <= low) & (low < high) & (high <= self.shape)),
            "crop outside volume",
        )
        volume = np.empty(tuple(high - low), self.dtype)
        coords = product(
            *(
                range(a, b + 1)
                for a, b in zip(low // self.chunk, (high - 1) // self.chunk)
            )
        )

        def copy(coord):
            base = self.chunk * coord
            lo, hi = np.maximum(low, base), np.minimum(high, base + self.chunk)
            target = tuple(map(slice, lo - low, hi - low))
            origin = tuple(map(slice, lo - base, hi - base))
            volume[target] = self.load(coord)[origin]

        dispatch = threading.Lock()

        def worker():
            while True:
                with dispatch:
                    coord = next(coords, None)
                if coord is None:
                    return
                copy(coord)

        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            futures = [pool.submit(worker) for _ in range(self.jobs)]
            for future in futures:
                future.result()
        return volume


class Field(Store):
    def __init__(self, url, cache=None, jobs=4):
        super().__init__(url, "zarr.json", cache, jobs)
        c = self.meta
        codec = c["codecs"][0]
        idx = codec["configuration"]
        fail_unless(
            c["zarr_format"] == 3
            and c["data_type"] == "float32"
            and codec["name"] == "sharding_indexed"
            and len(c["codecs"]) == 1
            and idx["index_location"] == "end"
            and [v["name"] for v in idx["index_codecs"]] == ["bytes", "crc32c"]
            and [v["name"] for v in idx["codecs"]] == ["bytes", "blosc"]
            and all(
                q[0]["configuration"]["endian"] == "little"
                for q in (idx["codecs"], idx["index_codecs"])
            )
            and c["chunk_key_encoding"]["name"] == "default"
            and c["chunk_key_encoding"]["configuration"]["separator"] == "/",
            "expected little-endian, sharded Blosc field with CRC32C footer",
        )
        self.dtype = np.dtype("<f4")
        self.chunk = np.asarray(idx["chunk_shape"], int)
        self.shard = np.asarray(c["chunk_grid"]["configuration"]["chunk_shape"], int)
        self.per = self.shard // self.chunk
        fail_unless(np.all(self.chunk * self.per == self.shard), "nonintegral sharding")
        self.footer = int(16 * np.prod(self.per) + 4)
        self.dims = (self.shape + self.chunk - 1) // self.chunk
        attributes = c["attributes"]
        self.origin = np.asarray(attributes["origin_xyz_um"], "f8")
        self.spacing = np.asarray(attributes["spacing_xyz_um"], "f8")
        fail_unless(
            attributes["axis_order"] == "zyx"
            and attributes["units"] == "turns"
            and np.allclose(self.spacing, 17.28),
            "unexpected coordinate frame",
        )

        self.index = lru_cache(maxsize=1024)(self._read_index)

    def _read_index(self, name):
        def decode(data):
            fail_unless(
                len(data) == self.footer
                and google_crc32c.value(data[:-4])
                == int.from_bytes(data[-4:], "little"),
                "bad shard CRC32C",
            )
            return np.frombuffer(data[:-4], "<u8").reshape(*self.per, 2)

        def fetch():
            parent = os.environ.get("SPZ_FIELD_FOOTERS")
            if parent and self.url == FIELD:
                p = Path(parent) / name.split("/c/")[-1].replace("/", "_")
                if p.is_file():
                    data = p.read_bytes()
                    decode(data)
                    return data
            return read_blob(name, (-self.footer, None), limit=self.footer)

        target = (
            self.cache / ("index-" + sha(name.encode())[:24] + ".footer")
            if self.cache
            else None
        )
        return _load_checked(target, fetch, decode, self.footer)[0]

    def request(self, coord):
        name = self.url + "/c/" + "/".join(map(str, coord // self.per))
        start, length = map(int, self.index(name)[tuple(coord % self.per)])
        fail_unless(
            0 < length <= int(np.prod(self.chunk)) * 4 + (1 << 20),
            "missing or invalid field chunk",
        )
        return read_blob(name, (start, start + length - 1), limit=length)

    @staticmethod
    def decode(data):
        return blosc.decompress(data)


class CTStore(Store):
    def __init__(self, url, cache=None, jobs=4, sparse=False):
        super().__init__(url, ".zarray", cache, jobs)
        c = self.meta
        self.dtype = np.dtype(c["dtype"])
        self.chunk = np.asarray(c["chunks"], int)
        self.sep = c.get("dimension_separator", ".")
        fail_unless(
            c["zarr_format"] == 2
            and self.dtype == np.dtype("uint8")
            and c["order"] == "C"
            and not c.get("filters")
            and c["fill_value"] == 0
            and self.sep in ("/", "."),
            "expected zero-filled CT Zarr v2 uint8",
        )
        self.compressor = c.get("compressor")
        if self.compressor:
            fail_unless(
                self.compressor["id"] in ("blosc", "zstd", "gzip", "zlib", "lz4"),
                "unsupported CT codec",
            )
        self.sparse = sparse

    def request(self, coord):
        return read_blob(
            self.url + "/" + self.sep.join(map(str, coord)),
            sparse=self.sparse,
            limit=int(np.prod(self.chunk)) + (1 << 20),
        )

    def decode(self, data):
        return (
            bytes(get_codec(self.compressor).decode(data)) if self.compressor else data
        )
