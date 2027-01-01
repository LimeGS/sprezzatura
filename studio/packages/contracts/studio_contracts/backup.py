"""Read Studio backup/1 archives without trusting tar paths or metadata."""

import gzip
import hashlib
import json
import shutil
import tarfile
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import BinaryIO


class _BackupMember(tarfile.TarInfo):
    @classmethod
    def frombuf(cls, buf, encoding, errors):
        # Check extension headers before tarfile allocates their declared size.
        member = super().frombuf(buf, encoding, errors)
        if member.type == tarfile.XHDTYPE and 0 <= member.size <= 16384:
            return member
        if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
            raise ValueError("unsupported or oversized tar header")
        return member


def verify_backup(
    stream: BinaryIO,
    target: Path | None = None,
    *,
    max_bytes: int | None = None,
    progress: Callable[[int], None] | None = None,
) -> tuple[dict, int]:
    """Check the entire inventory; callers own the fresh, disposable target."""
    actual = {}
    total = 0
    manifest = None
    if target is not None:
        free = shutil.disk_usage(target).free
        max_bytes = free if max_bytes is None else min(free, max_bytes)
    with (
        gzip.GzipFile(fileobj=stream, mode="rb") as decoded,
        tarfile.open(fileobj=decoded, mode="r:", tarinfo=_BackupMember) as archive,
    ):
        for index, member in enumerate(archive, 1):
            name = member.name
            if index > 200_000 or member.size < 0:
                raise ValueError("invalid archive size or member count")
            total += member.size
            if max_bytes is not None and total > max_bytes:
                raise ValueError("archive exceeds available storage or import budget")
            if (
                not member.isfile()
                or member.issparse()
                or name in actual
                or any(part in ("", ".", "..") for part in name.split("/"))
            ):
                raise ValueError("invalid or duplicate archive member")
            if name == "manifest.json" and member.size > 64 << 20:
                raise ValueError("backup manifest exceeds 64 MiB")
            if target is not None:
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
            sha = hashlib.sha256()
            with archive.extractfile(member) as src, path.open("xb") if target else nullcontext() as dst:
                if name == "manifest.json":
                    raw = src.read()
                    manifest = json.loads(raw)
                    if dst:
                        dst.write(raw)
                    actual[name] = None
                else:
                    while block := src.read(1 << 20):
                        sha.update(block)
                        if dst:
                            dst.write(block)
                    actual[name] = (member.size, sha.hexdigest())
            if progress:
                progress(index)
        # Read through the gzip trailer so truncated archives fail verification.
        padding = decoded.read(10241)
        if len(padding) > 10240 or padding.strip(b"\0"):
            raise ValueError("unexpected data after backup")
    if not isinstance(manifest, dict) or manifest.get("format") != "winding-field-studio-backup/1":
        raise ValueError("missing or invalid backup manifest")
    actual.pop("manifest.json")
    db = manifest["database"]
    if db["kind"] not in ("sqlite", "postgresql") or "/" in db["file"] or not isinstance(manifest["files"], list):
        raise ValueError("invalid database or file inventory")

    def check(name: str, entry: dict) -> None:
        if type(entry["bytes"]) is not int or actual.pop(name, None) != (entry["bytes"], entry["sha256"]):
            raise ValueError("missing, duplicate or corrupted backup file")

    check("database/" + db["file"], db)
    for entry in manifest["files"]:
        check("payload/" + entry["path"], entry)
    if actual:
        raise ValueError("unexpected files in backup")
    return manifest, total
