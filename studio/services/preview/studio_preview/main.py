"""Science service: bounded Zarr tiles and every Studio scientific function.

It runs inside the preview image and is deliberately separate from the API: a
slow or malformed CT region can only exhaust this service, and the API host
never decodes scientific data or runs the CLI runtime.  Every request is bounded by managed-root
containment, a pixel budget, a chunk budget, a response cache and a small
concurrency limit.
"""

from __future__ import annotations

import hmac
import logging
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from studio_contracts import zarr2
from studio_science import REGISTRY, ScienceError, resolve

from studio_preview.settings import managed_roots, preview_settings

log = logging.getLogger("studio.preview")

MAX_PIXELS = 1 << 20
MAX_CHUNKS = 4096
CACHE_ENTRIES = 64
CACHE_BYTES = 256 << 20
CONCURRENCY = 2
SCIENCE_CONCURRENCY = 2
SCIENCE_WAIT_SECONDS = 60


class TileRequest(BaseModel):
    path: str
    level: str = Field(default="0", max_length=32)
    plane: str = Field(default="xy", pattern="^(xy|xz|yz)$")
    index: int = Field(ge=0)
    window: list[int] = Field(min_length=4, max_length=4)
    vmin: float | None = None
    vmax: float | None = None


class _Cache:
    def __init__(self) -> None:
        self._items: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            self._items.move_to_end(key)
            return item[0]

    def put(self, key: str, payload: bytes, mime: str = "image/png") -> None:
        with self._lock:
            if key in self._items:
                self._bytes -= len(self._items[key][0])
                del self._items[key]
            self._items[key] = (payload, mime)
            self._bytes += len(payload)
            while len(self._items) > CACHE_ENTRIES or self._bytes > CACHE_BYTES:
                _, (old, _mime) = self._items.popitem(last=False)
                self._bytes -= len(old)


CACHE = _Cache()
SEMAPHORE = threading.BoundedSemaphore(CONCURRENCY)
SCIENCE = threading.BoundedSemaphore(SCIENCE_CONCURRENCY)


class ScienceCall(BaseModel):
    args: dict = Field(default_factory=dict)


def _inside(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except (OSError, ValueError):
        return False
    return any(resolved == root.resolve() or resolved.is_relative_to(root.resolve()) for root in managed_roots())


_SCIENCE_PATH_KEYS = {"path", "root", "run"}
_SCIENCE_PATH_SUFFIXES = ("_path", "_dir", "_root")
_REMOTE_SOURCE_PREFIXES = ("https://", "http://", "s3://")


def _path_allowed(value: object) -> bool:
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    return _inside(Path(value))


def _validate_science_args(name: str, args: dict) -> JSONResponse | None:
    if args.get("lasagna_python") is not None:
        return _failure(403, "api", "SERVER_OWNED_PATH", "lasagna_python override is not allowed")
    for key, value in args.items():
        if value is None:
            continue
        if key in _SCIENCE_PATH_KEYS or key.endswith(_SCIENCE_PATH_SUFFIXES):
            if not _path_allowed(value):
                return _failure(403, "api", "PATH_OUTSIDE_ROOTS", f"science argument {key!r} is outside managed roots")
        elif key == "paths" and isinstance(value, dict):
            for entry_key, entry_val in value.items():
                if not _path_allowed(entry_val):
                    return _failure(
                        403,
                        "api",
                        "PATH_OUTSIDE_ROOTS",
                        f"science path {entry_key!r} is outside managed roots",
                    )
        elif key == "source" and isinstance(value, str) and not value.startswith(_REMOTE_SOURCE_PREFIXES):
            if not _path_allowed(value):
                return _failure(403, "api", "PATH_OUTSIDE_ROOTS", "science source path is outside managed roots")
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="Winding Field Preview", version="1.0.0", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "studio-preview"}


@app.post("/tile")
def tile(payload: TileRequest, x_preview_token: Annotated[str | None, Header()] = None) -> Response:
    config = preview_settings()
    if not hmac.compare_digest(x_preview_token or "", config.preview_token):
        return JSONResponse(status_code=401, content={"detail": "invalid preview token"})
    path = Path(payload.path)
    if not path.is_dir() or not _inside(path):
        return JSONResponse(status_code=403, content={"detail": "tile source is outside managed roots"})
    if not payload.level or Path(payload.level).name != payload.level or payload.level == "..":
        return JSONResponse(status_code=422, content={"detail": "invalid array level"})
    if not SEMAPHORE.acquire(blocking=False):
        return JSONResponse(status_code=429, content={"detail": "preview pool is busy"}, headers={"Retry-After": "1"})
    try:
        meta = zarr2.read_meta(path / payload.level)
        if len(meta.shape) != 3:
            return JSONResponse(status_code=422, content={"detail": "tiles require a 3D ZYX array"})
        start, stop, index_axis = zarr2.plane_region(meta.shape, payload.plane, payload.index, tuple(payload.window))
        rows, cols = [stop[axis] - start[axis] for axis in range(3) if axis != index_axis]
        if rows * cols > MAX_PIXELS:
            return JSONResponse(status_code=413, content={"detail": "tile exceeds the pixel budget"})
        chunks = 1
        for axis, (lo, hi) in enumerate(zip(start, stop)):
            chunks *= int(np.ceil((hi - lo) / meta.chunks[axis])) + 1
            if chunks > MAX_CHUNKS:
                return JSONResponse(status_code=413, content={"detail": "tile exceeds the chunk budget"})
        version = zarr2.region_version(path / payload.level, meta, start, stop)
        key = repr((payload.model_dump_json(), meta, version))
        cached = CACHE.get(key)
        if cached is not None:
            return Response(content=cached, media_type="image/png", headers={"X-Cache": "HIT"})
        values, present = zarr2.read_region(path, start, stop, level=payload.level)
        plane_values = np.squeeze(values, axis=index_axis)
        plane_present = np.squeeze(present, axis=index_axis)
        image, _stats = zarr2.plane_to_png(plane_values, plane_present, vmin=payload.vmin, vmax=payload.vmax)
        CACHE.put(key, image)
        return Response(
            content=image,
            media_type="image/png",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "private, max-age=30",
                "X-Cache": "MISS",
            },
        )
    except zarr2.ZarrError as error:
        return JSONResponse(status_code=422, content={"detail": str(error)})
    except ValueError as error:
        return JSONResponse(status_code=422, content={"detail": str(error)})
    finally:
        SEMAPHORE.release()


def _failure(status: int, kind: str, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"kind": kind, "code": code, "message": message[:2000]})


@app.post("/science/{name}")
def science(name: str, payload: ScienceCall, x_preview_token: Annotated[str | None, Header()] = None) -> Response:
    """Run one allowlisted scientific function; the caller is the token-authenticated API."""
    if not hmac.compare_digest(x_preview_token or "", preview_settings().preview_token):
        return JSONResponse(status_code=401, content={"detail": "invalid preview token"})
    if name not in REGISTRY:
        return JSONResponse(status_code=404, content={"detail": "unknown science function"})
    function, binary = resolve(name)
    if not SCIENCE.acquire(timeout=SCIENCE_WAIT_SECONDS):
        return JSONResponse(
            status_code=429, content={"detail": "science service is busy"}, headers={"Retry-After": "1"}
        )
    try:
        if denied := _validate_science_args(name, payload.args):
            return denied
        result = function(**payload.args)
    except ScienceError as error:
        return _failure(error.status, "api", error.code, error.message)
    except ValueError as error:
        return _failure(422, "value", "SCIENCE_VALUE", str(error))
    except TypeError as error:
        return _failure(422, "type", "SCIENCE_INPUT", str(error))
    except KeyError as error:
        return _failure(422, "key", "SCIENCE_INPUT", str(error))
    except Exception as error:  # OSError, sqlite3, httpx, zip, image decoding...
        log.warning("science function %s failed", name, exc_info=True)
        return _failure(422, "other", "SCIENCE_INPUT", f"{type(error).__name__}: {error}")
    finally:
        SCIENCE.release()
    if binary:
        raw, media = result
        return Response(content=raw, media_type=media, headers={"X-Content-Type-Options": "nosniff"})
    return JSONResponse(content={"result": result})


def run() -> None:
    import uvicorn

    config = preview_settings()
    uvicorn.run(
        "studio_preview.main:app", host=config.preview_host, port=config.preview_port, log_level=config.log_level
    )
