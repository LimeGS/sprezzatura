"""Pin and stage field reads for the C++ slab extractor."""

from __future__ import annotations

import fcntl
import hashlib
import itertools
import json
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from studio_contracts.digests import canonical_json, file_sha256


def binary():
    name = os.environ.get("STUDIO_MESH_ENGINE")
    if name is None and os.environ.get("STUDIO_TEST_ENGINE"):
        name = str(Path(os.environ["STUDIO_TEST_ENGINE"]).with_name("sprezzatura-mesh"))
    path = Path(name or "/usr/local/bin/sprezzatura-mesh")
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError("Expect an absolute path to the installed C++ mesh extractor")
    return path


def load_surface_config(path):
    raw = path.read_bytes()
    config = json.loads(raw)
    if config.get("schema") != "winding-surfaces-v1":
        raise ValueError("Invalid surface schema")
    execution = config.setdefault("execution", {})
    for key, default in (("tile", 64), ("level_batch", 1), ("cache_bytes", 64 << 20), ("reserve_bytes", 0)):
        n = execution.setdefault(key, default)
        if type(n) is not int or n < 0 or (key in ("tile", "level_batch") and not 1 <= n <= 65536):
            raise ValueError("Invalid mesh budget")
    levels = config["levels"]
    if (
        not isinstance(levels, list)
        or not 1 <= len(levels) <= 4096
        or any(type(n) not in (int, float) or not math.isfinite(n) for n in levels)
    ):
        raise ValueError("Invalid levels")
    geo = config["geometry"]
    if any(len(geo[key]) != 3 for key in ("origin_xyz", "spacing_xyz", "shape_zyx")) or any(
        type(n) is not int or n < 2 for n in geo["shape_zyx"]
    ):
        raise ValueError("Invalid mesh geometry")
    config["config_sha256"] = hashlib.sha256(raw).hexdigest()
    return config


class FieldSource:
    def __init__(self, field, geometry, *, cache_bytes):
        self.field = field
        self.identity = {"field": field, "geometry": geometry}
        self.shape = tuple(geometry["shape_zyx"])
        self.path = Path(field["path"])
        self.validate()
        if field["kind"] == "npy":
            self.phi = np.load(self.path, mmap_mode="r", allow_pickle=False)
            self.mask = np.load(field["mask"]["path"], mmap_mode="r", allow_pickle=False) if field.get("mask") else None
            if (
                self.phi.dtype.kind != "f"
                or self.phi.shape != self.shape
                or (self.mask is not None and (self.mask.shape != self.shape or self.mask.dtype.kind not in "bu"))
            ):
                raise ValueError("Unexpected array shape or dtype")
        elif field["kind"] == "chunks":
            if self.path.stat().st_size > 32 << 20:
                raise ValueError("Oversized checkpoint")
            self.checkpoint = json.loads(self.path.read_bytes())
            if (
                tuple(self.checkpoint["shape"]) != self.shape
                or self.checkpoint["identity"]["source_identity"]["geometry"] != geometry
            ):
                raise ValueError("Invalid checkpoint geometry")
        else:
            raise ValueError("Unsupported field source")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.phi = self.mask = None

    def validate(self, *, hashes=False):
        for entry in (self.field, self.field.get("mask")):
            if entry:
                path = Path(entry["path"])
                if path.is_symlink() or not path.is_file() or file_sha256(path) != entry["sha256"]:
                    raise ValueError("Field source changed")

    def read(self, lo, hi):
        shape = tuple(b - a for a, b in zip(lo, hi))
        if self.field["kind"] == "npy":
            box = tuple(slice(a, b) for a, b in zip(lo, hi))
            values = self.phi[box]
            valid = np.isfinite(values)
            if self.mask is not None:
                valid &= self.mask[box] != 0
            return values, valid

        # Decode the existing Core checkpoint container without acquiring a writer lease.
        from field_store import _decode

        chunk = self.checkpoint["chunk"]
        if type(chunk) is not int or not 0 < chunk <= 1024:
            raise ValueError("Bad checkpoint extent")
        phi = np.zeros(shape)
        valid = np.zeros(shape, dtype=bool)
        for key in itertools.product(*(range(a // chunk, (b - 1) // chunk + 1) for a, b in zip(lo, hi))):
            record = self.checkpoint["chunks"].get("-".join(map(str, key)))
            if record is None:
                continue
            path = self.path.parent / record["path"]
            base = tuple(k * chunk for k in key)
            size = tuple(min(chunk, n - k) for n, k in zip(self.shape, base))
            count = math.prod(size)
            if (
                path.parent != self.path.parent
                or path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != record["bytes"]
                or record["bytes"] > 9 * count + 65536
            ):
                raise ValueError("Invalid checkpoint payload")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError("Checkpoint hash mismatch")
            delta, offset, observed = _decode(raw, size)
            src = tuple(slice(max(0, a - k), min(n, b - k)) for a, b, k, n in zip(lo, hi, base, size))
            dst = tuple(slice(max(0, k - a), min(b - a, k + n - a)) for a, b, k, n in zip(lo, hi, base, size))
            phi[dst] = delta[src].astype(float) + offset
            if observed.size:
                valid[dst] = np.unpackbits(observed, count=count).reshape(size)[src]
        return phi, valid


def publish(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(record))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def extract_mesh(source, output, levels, *, tile, level_batch, resume, stop, reserve_bytes):
    exe = binary()
    geometry = source.identity["geometry"]
    shape = tuple(geometry["shape_zyx"])
    total_tiles = math.prod((n + tile - 1) // tile for n in shape)
    identity = dict(source=source.identity, levels=levels, tile=tile, engine_sha256=file_sha256(exe))
    binding = dict(schema="winding-mesh-db-v1", metadata=geometry, identity=identity)
    if output.is_symlink() or output.resolve() != output:
        raise ValueError("Unsafe output")
    if not resume:
        output.mkdir(mode=0o700)
    with (output / ".mesh.lock").open("rb" if resume else "xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if json.loads((output / "RUN.json").read_bytes()) != binding:
                raise ValueError("Changed mesh identity")
        else:
            publish(output / "RUN.json", binding)
            with closing(sqlite3.connect(output / "mesh.sqlite")) as db:
                db.execute("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT)")
                db.execute("INSERT INTO meta VALUES('binding',?)", (json.dumps(binding),))
                db.commit()
        if shutil.disk_usage(output).free < 9 * math.prod(shape) + reserve_bytes + 8192:
            raise ValueError("Insufficient staging space")
        with tempfile.TemporaryDirectory(dir=output) as td:
            staged = Path(td)
            field = staged / "field.npy"
            mask = staged / "mask.npy"
            phi = np.lib.format.open_memmap(field, "w+", dtype="<f8", shape=shape)
            valid = np.lib.format.open_memmap(mask, "w+", dtype="u1", shape=shape)

            def paused(index):
                status = dict(status="CHECKPOINTED_STOP", next_tile=index, total_tiles=total_tiles, identity=identity)
                publish(output / "STATUS.json", status)
                return status

            for index, lo in enumerate(itertools.product(*(range(0, n, tile) for n in shape))):
                hi = tuple(min(n, a + tile) for a, n in zip(lo, shape))
                box = tuple(slice(a, b) for a, b in zip(lo, hi))
                phi[box], valid[box] = source.read(lo, hi)
                if stop():
                    return paused(index + 1)
            del phi, valid
            source.validate(hashes=True)
            results = []
            for index, level in enumerate(levels):
                obj = staged / f"level-{index:04d}.obj"
                args = [
                    exe,
                    field,
                    mask,
                    obj,
                    *map(str, [level, tile, *geometry["origin_xyz"], *geometry["spacing_xyz"]]),
                ]
                result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, env={"LC_ALL": "C"})
                if result.returncode:
                    raise ValueError(result.stderr.decode(errors="replace")[:512])
                if stop():
                    return paused(0)
                results.append(
                    dict(id=index, level=level, path=obj.name, sha256=file_sha256(obj), **json.loads(result.stdout))
                )
            source.validate(hashes=True)
            if file_sha256(exe) != identity["engine_sha256"]:
                raise ValueError("Changed mesh executable")
            for entry in results:
                os.replace(staged / entry["path"], output / entry["path"])
            record = dict(
                schema="winding-mesh-v1",
                status="MESH_READY",
                next_tile=total_tiles,
                total_tiles=total_tiles,
                physical_acceptance=False,
                identity=identity,
                metadata=geometry,
                levels=results,
            )
            publish(output / "MESH.json", record)
            publish(output / "STATUS.json", record)
            return record
