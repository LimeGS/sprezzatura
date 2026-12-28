"""Exercise two stores, touches, zero budget and rescan without a network."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from budget import CacheBudget

with TemporaryDirectory() as tmp:
    stores = []
    for i in range(2):
        cache = Path(tmp) / str(i)
        cache.mkdir()
        stores.append(SimpleNamespace(cache=cache, proofs={}))
        (cache / "0_0_0.bin").write_bytes(bytes(1024))
        os.utime(cache / "0_0_0.bin", (100 + i, 100 + i))
        (cache / "work.part").write_bytes(bytes(512))
    a, b = stores
    a.proofs["0_0_0"] = "digest"
    CacheBudget(stores, 0).trim()
    assert (b.cache / "0_0_0.bin").exists()
    budget = CacheBudget(stores, 1600 / 1024**3)
    budget.trim()
    assert (a.cache / "0_0_0.bin").exists()
    assert not (b.cache / "0_0_0.bin").exists()
    assert (b.cache / "work.part").exists()
    a.proofs.clear()
    (b.cache / "0_1_0.bin").write_bytes(bytes(1050))
    b.proofs["0_1_0"] = "digest"
    budget.trim()
    assert not (a.cache / "0_0_0.bin").exists()
    assert (b.cache / "0_1_0.bin").exists()
    CacheBudget([SimpleNamespace(cache=None, proofs={})], 1).trim()
print("Cache eviction, reuse, uncached local data and no-eviction mode passed")
