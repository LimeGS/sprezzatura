"""Keep product protection in the CLI and delegate checkpoint publication to the core."""

import os
from pathlib import Path
import stat
import time

from field_store import BlockStore, checkpoint_snapshot, effective_budget as effective_budget


_PRODUCTS = ("MESHES.json", "meshes", "flat", "original", "surfaces", "tifxyz")


def ensure_reopenable(run):
    """Refuse derived output before reopening a workflow stage or archiving its receipt."""
    for name in _PRODUCTS:
        try:
            (Path(run) / name).lstat()
        except FileNotFoundError:
            continue
        raise ValueError("cannot extend a published field with derived products")


def extend(root, target, initial, *, reserve_bytes, max_bytes=None, reopen=False):
    """Caller holds the run lock and has validated the problem with solve_blocks."""
    if type(target) is not int or target < 1:
        raise ValueError("positive field sweep target required")
    root = Path(root)
    saved = checkpoint_snapshot(root).manifest
    store_type = BlockStore
    if saved["identity"].get("kernel") == "native":
        from field_store import NativeBlockStore

        store_type = NativeBlockStore
    with store_type(
        root,
        saved["shape"],
        saved["chunk"],
        saved["identity"],
        resume=True,
        reserve_bytes=reserve_bytes,
        max_bytes=max_bytes,
    ) as store:
        if store.manifest != saved:
            raise ValueError("checkpoint changed during sweep extension")
        run = root.parent
        receipt = run / "FIELD.json"
        current = saved["identity"]["sweeps"]
        if not reopen or target <= current or not receipt.exists():
            return store.extend_budget(
                target, initial, protected_paths=(run / name for name in ("FIELD.json", *_PRODUCTS))
            )
        ensure_reopenable(run)
        if not stat.S_ISREG(receipt.lstat().st_mode):
            raise ValueError("ordinary field receipt must be a regular file")
        archive = run / f"FIELD.sweeps-{current}.json"
        if archive.exists() or archive.is_symlink():
            archive = run / f"FIELD.sweeps-{current}.{time.time_ns()}.json"
        # Flush the archival rename before advancing the durable cursor. A crash
        # then leaves an exhausted field ready to resume, never a stale FIELD.json.
        directory = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            receipt.replace(archive)
            try:
                os.fsync(directory)
                return store.extend_budget(
                    target, initial, protected_paths=(run / name for name in _PRODUCTS)
                )
            except BaseException:
                if checkpoint_snapshot(root).manifest == saved:
                    archive.replace(receipt)
                    os.fsync(directory)
                raise
        finally:
            os.close(directory)
