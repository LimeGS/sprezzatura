"""Evict shared PHerc1447 Zarr entries at block boundaries on Linux."""

import os
from pathlib import Path

from native_sources import cache_lock


class CacheBudget:
    def __init__(self, stores, gib):
        self.stores = stores
        self.dirs = sorted({Path(s.cache) for s in stores if s.cache})
        self.limit = int(gib * 1024**3)

    def trim(self):
        if not self.limit or not self.dirs:
            return
        # The same root owns both namespaces. Never use the inner shard locks
        # for this mutex. Readers never acquire the budget mutex.
        with cache_lock(self.dirs[0].parent / ".budget"):
            for store in self.stores:
                if store.cache:
                    for key in store.proofs:
                        try:
                            os.utime(Path(store.cache) / (key + ".bin"), None)
                        except FileNotFoundError:
                            pass
            entries = []
            total = 0
            for directory in self.dirs:
                for p in directory.glob("*.bin"):
                    try:
                        st = p.stat()
                    except FileNotFoundError:
                        continue
                    entries.append((st.st_mtime_ns, st.st_ino, st.st_size, p))
                    total += st.st_size
            if total <= self.limit:
                return
            for stamp, inode, size, p in sorted(entries):
                if total <= int(self.limit * 0.94):
                    break
                with cache_lock(p):
                    try:
                        st = p.stat()
                    except FileNotFoundError:
                        continue
                    if (st.st_mtime_ns, st.st_ino, st.st_size) != (stamp, inode, size):
                        continue
                    p.unlink()
                    total -= size
