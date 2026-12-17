"""Stage immutable OME-Zarr v2 objects for the C++ array reader."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import re
import tempfile
from itertools import product
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from . import workflow


def _hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _shape(values):
    if len(values) != 3 or any(
        type(n) is not int or not 0 < n <= 2**31 - 1 for n in values
    ):
        raise ValueError("Expected three positive ZYX dimensions")
    return tuple(values)


class Volume:
    """One private read session. Chunk names derive solely from numeric indices."""

    def __init__(self, source, level, cache, offline):
        import numpy as np

        url = urlsplit(source)
        self.remote = bool(url.scheme)
        self.offline = offline
        self.source = (
            source.rstrip("/")
            if self.remote
            else str(Path(source).resolve(strict=True))
        )
        if url.scheme == "s3":
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]+", url.netloc):
                raise ValueError("Invalid public bucket")
            self.source = f"https://{url.netloc}.s3.amazonaws.com{url.path}".rstrip("/")
        if self.remote:
            self.root = (
                Path(cache) / "zarr" / hashlib.sha256(self.source.encode()).hexdigest()
            )
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            self.root = Path(self.source)
        self.pins = {}
        self.metadata = {}
        attrs = self._metadata(".zattrs")
        scales = attrs.get("multiscales", [])
        if (
            len(scales) != 1
            or type(level) is not int
            or level < 0
            or level >= len(scales[0]["datasets"])
        ):
            raise ValueError("Expected one OME image and a valid level")
        scale = scales[0]
        if [(a["name"], a["unit"]) for a in scale["axes"]] != [
            (axis, "micrometer") for axis in "zyx"
        ]:
            raise ValueError("Expected OME ZYX micrometer axes")
        dataset = scale["datasets"][level]
        self.name = dataset["path"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", self.name):
            raise ValueError("Invalid OME level path")
        transforms = dataset["coordinateTransformations"]
        if scale.get("coordinateTransformations") or [
            t["type"] for t in transforms
        ] not in (["scale"], ["scale", "translation"]):
            raise ValueError("Unsupported OME coordinate transformation")
        self.spacing_xyz = transforms[0]["scale"][::-1]
        self.origin_xyz = (
            transforms[1]["translation"][::-1]
            if len(transforms) > 1
            else [0.0, 0.0, 0.0]
        )
        if len(self.spacing_xyz) != 3 or len(self.origin_xyz) != 3:
            raise ValueError("Expected three OME axes")
        header = self._metadata(self.name + "/.zarray")
        self.shape = _shape(header["shape"])
        self.chunks = _shape(header["chunks"])
        self.dtype = np.dtype(header["dtype"])
        self.separator = header.get("dimension_separator", ".")
        if header["zarr_format"] != 2 or self.separator not in ("/", "."):
            raise ValueError("Expected a Zarr v2 array")
        self.identity = {
            "source": self.source,
            "level": level,
            "metadata_sha256": self.metadata,
            "decoder_sha256": workflow.identity(),
        }
        self._decode = workflow._library().sz_read_crop_f64_v1
        self._decode.argtypes = [
            ct.c_char_p,
            ct.POINTER(ct.c_size_t),
            ct.POINTER(ct.c_size_t),
            ct.POINTER(ct.c_double),
            ct.c_size_t,
        ]
        self._decode.restype = ct.c_int

    def _get(self, name, *, refresh=False):
        path = self.root / name
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Zarr path escapes its source")
        pin = self.root / (".pin-" + hashlib.sha256(name.encode()).hexdigest())
        if (
            self.remote
            and path.is_file()
            and (not pin.is_file() or _hash(path) != pin.read_text())
        ):
            raise ValueError("cached CT object changed")
        if self.remote and not self.offline and (refresh or not path.exists()):
            path.parent.mkdir(parents=True, exist_ok=True)
            limit = (1 << 20) if name.endswith((".zattrs", ".zarray")) else (1 << 30)
            with (
                urlopen(self.source + "/" + name, timeout=30) as response,
                tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as dst,
            ):
                tmp = Path(dst.name)
                try:
                    while block := response.read(1 << 20):
                        limit -= len(block)
                        if limit < 0:
                            raise ValueError("Zarr object too large")
                        dst.write(block)
                    dst.close()
                    if refresh and path.is_file() and _hash(path) != _hash(tmp):
                        raise ValueError("Remote CT metadata changed")
                    digest = _hash(tmp)
                    # A private immutable cache fails closed after interrupted writes.
                    if pin.exists():
                        if pin.read_text() != digest:
                            raise ValueError("remote CT object changed")
                    else:
                        with pin.open("x") as file:
                            file.write(digest)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        if not path.is_file():
            raise FileNotFoundError(
                "missing cached CT chunk" if self.remote else "missing local CT chunk"
            )
        return path

    def _metadata(self, name):
        path = self._get(name, refresh=True)
        if path.stat().st_size > 1 << 20:
            raise ValueError("Zarr metadata too large")
        data = path.read_bytes()
        self.metadata[name] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    def read(self, lo, hi):
        import numpy as np

        shape = tuple(int(b) - int(a) for a, b in zip(lo, hi, strict=True))
        if len(shape) != 3 or any(
            not 0 <= a < b <= n for a, b, n in zip(lo, hi, self.shape, strict=True)
        ):
            raise ValueError("Invalid crop")
        for index in product(
            *(
                range(a // c, (b - 1) // c + 1)
                for a, b, c in zip(lo, hi, self.chunks, strict=True)
            )
        ):
            key = self.name + "/" + self.separator.join(map(str, index))
            if key not in self.pins:
                self.pins[key] = _hash(self._get(key))
        bounds = ct.c_size_t * 3
        data = np.empty(shape, dtype=np.float64)
        rc = self._decode(
            os.fsencode(self.root / self.name),
            bounds(*lo),
            bounds(*hi),
            data.ctypes.data_as(ct.POINTER(ct.c_double)),
            math.prod(shape),
        )
        if rc == -3:
            raise MemoryError("Native crop allocation failed")
        if rc:
            raise ValueError("Cannot decode native CT crop")
        return data.astype(self.dtype.newbyteorder("="), copy=False)

    def confirm(self):
        for name, digest in self.metadata.items():
            if _hash(self._get(name, refresh=True)) != digest:
                raise ValueError("source metadata changed")
        for name, digest in self.pins.items():
            if _hash(self.root / name) != digest:
                raise ValueError("source chunk changed")
        if workflow.identity() != self.identity["decoder_sha256"]:
            raise ValueError("native reader changed")
