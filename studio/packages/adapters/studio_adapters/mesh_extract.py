"""Trusted mesh-only launcher; scientific source packages are never patched."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import stat
import sys
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from pathlib import Path
from zipfile import BadZipFile


def _read_bound(path, expected=None, *, limit=1 << 20):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("configuration/stream descriptor must be a bounded regular file")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())

        def signature(s):
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

        if (
            len(raw) > limit
            or signature(before) != signature(after)
            or signature(after) != signature(Path(path).lstat())
        ):
            raise ValueError("configuration/stream descriptor changed")
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("configuration/stream descriptor hash differs")
    return raw, digest


@contextmanager
def _checkpoint_lease(path):
    lock = Path(path).parent / ".writer.lock"
    fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("checkpoint writer lease must be a regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("checkpoint has an active writer") from None

        def check():
            current = lock.lstat()
            if not stat.S_ISREG(current.st_mode) or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
                raise ValueError("checkpoint writer lease changed")

        check()
        yield check
    finally:
        os.close(fd)


class _BoundSource:
    """Bind the complete frozen request and adapter code to core resume identity."""

    def __init__(self, source, binding, guard):
        self._source, self._guard = source, guard
        self._identity = dict(source.identity, extraction=binding)

    @property
    def identity(self):
        return deepcopy(self._identity)

    def __getattr__(self, name):
        return getattr(self._source, name)

    def validate(self, *, hashes=False):
        self._guard()
        self._source.validate(hashes=hashes)
        self._guard()

    def read(self, lo, hi):
        self._guard()
        result = self._source.read(lo, hi)
        self._guard()
        return result


def _resume_stop(output, source, config):
    """Clear only an owned regular STOP after checking the prior mesh binding."""
    directory = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    lease = None
    try:
        try:
            marker = os.stat("STOP", dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISREG(marker.st_mode) or marker.st_nlink != 1:
            raise ValueError("mesh STOP must be an owned regular file")
        lease = os.open(".mesh.lock", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        if not stat.S_ISREG(os.fstat(lease).st_mode):
            raise ValueError("mesh writer lease must be a regular file")
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw, _ = _read_bound(output / "RUN.json", limit=32 << 20)
        binding = json.loads(raw)
        identity = binding["identity"]
        if (
            binding.get("schema") != "winding-mesh-db-v1"
            or binding.get("metadata") != config["geometry"]
            or identity.get("source") != source.identity
            or identity.get("levels") != config["levels"]
            or identity.get("tile") != config["execution"]["tile"]
        ):
            raise ValueError("mesh source/config identity differs; preserve STOP")
        dbpath = output / "mesh.sqlite"
        if not stat.S_ISREG(dbpath.lstat().st_mode):
            raise ValueError("mesh database must be a regular file")
        with closing(sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT substr(value,1,33554433) FROM meta WHERE key='binding'").fetchone()
            if row is None or len(row[0]) > 32 << 20 or json.loads(row[0]) != binding:
                raise ValueError("mesh database binding differs; preserve STOP")
        source.validate()
        current = os.stat("STOP", dir_fd=directory, follow_symlinks=False)
        if current != marker:
            raise ValueError("mesh STOP changed during resume validation")
        os.unlink("STOP", dir_fd=directory)
    finally:
        if lease is not None:
            os.close(lease)
        os.close(directory)


def run_mesh(config_path, output, *, resume=False, client=None):
    """Use the installed config validator, source readers and real tiled extractor."""
    from winding_field.surface_mesh import extract_mesh
    from winding_field.surface_sources import FieldSource
    from winding_field.surface_workflow import load_surface_config

    from studio_adapters import zarr_field

    config_path, output = Path(config_path).absolute(), Path(output).absolute()
    _, config_sha = _read_bound(config_path)
    config = load_surface_config(config_path)
    _read_bound(config_path, config_sha)
    if config["config_sha256"] != config_sha or "field" not in config:
        raise ValueError("mesh launcher requires one frozen field configuration")
    field, execution = config["field"], config["execution"]
    binding = dict(config_sha256=config_sha, launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with ExitStack() as stack:
        lease_check = None
        stream_sha = None
        if field["kind"] == "chunks":
            if output.resolve().is_relative_to(Path(field["path"]).parent.resolve()):
                raise ValueError("mesh output must not modify source checkpoint directory")
            lease_check = stack.enter_context(_checkpoint_lease(field["path"]))
        if field["kind"] == "zarr":
            if field.keys() - {"kind", "path", "sha256"}:
                raise ValueError("Zarr field requires only local stream descriptor path and sha256")
            raw, stream_sha = _read_bound(field["path"], field["sha256"], limit=32 << 20)
            descriptor = zarr_field._json(raw)
            if descriptor["geometry"] != config["geometry"]:
                raise ValueError("surface geometry differs from pinned stream geometry")
            budgets = descriptor.get("cache", {})
            if not isinstance(budgets, dict) or budgets.keys() - {"disk_bytes", "memory_bytes"}:
                raise ValueError("invalid stream cache budgets")
            source = stack.enter_context(
                zarr_field.ZarrFieldSource(
                    descriptor,
                    cache_dir=output.parent / ("." + output.name + ".zarr-cache"),
                    cache_bytes=budgets.get("disk_bytes", 512 << 20),
                    memory_bytes=budgets.get("memory_bytes", 64 << 20),
                    client=client,
                )
            )
            binding["zarr_adapter_sha256"] = hashlib.sha256(Path(zarr_field.__file__).read_bytes()).hexdigest()
        else:
            source = stack.enter_context(FieldSource(field, config["geometry"], cache_bytes=execution["cache_bytes"]))

        def guard():
            _read_bound(config_path, config_sha)
            if stream_sha is not None:
                _read_bound(field["path"], stream_sha, limit=32 << 20)
            if lease_check is not None:
                lease_check()

        bound = _BoundSource(source, binding, guard)
        bound.validate()
        if resume:
            _resume_stop(output, bound, config)
        return extract_mesh(
            bound,
            output,
            config["levels"],
            tile=execution["tile"],
            level_batch=execution["level_batch"],
            resume=resume,
            stop=lambda: guard() or (output / "STOP").exists(),
            reserve_bytes=execution["reserve_bytes"],
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        from field_runtime import ResourceUnavailable
    except ImportError as error:
        print("mesh runtime dependency/import error: " + str(error), file=sys.stderr)
        return 2
    try:
        result = run_mesh(args.config, args.output, resume=args.resume)
    except ImportError as error:
        print("mesh runtime dependency/import error: " + str(error), file=sys.stderr)
        return 2
    except ResourceUnavailable as error:
        print("resources unavailable: " + str(error), file=sys.stderr)
        return 75
    except (ValueError, OSError, sqlite3.Error, EOFError, BadZipFile, KeyError, TypeError) as error:
        print("mesh input/integrity error: " + str(error), file=sys.stderr)
        return 2
    except RuntimeError as error:
        print("mesh processing failed: " + str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
