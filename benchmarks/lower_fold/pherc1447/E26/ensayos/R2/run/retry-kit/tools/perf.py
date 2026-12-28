import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from native_sources import CT, FIELD, CTStore, Field


def run():
    receipt = []
    t = monotonic()
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(Field, FIELD, "cache", 2)
        b = pool.submit(CTStore, CT, "cache", 7)
        field, ct = a.result(), b.result()
    print("metadata", monotonic() - t, field.metadata_sha, ct.metadata_sha, flush=True)
    for label, store, coords in [
        ("CT", ct, [(z, y, 23) for z in [168, 169] for y in range(35, 42)]),
        ("field", field, [(z, 9, x) for z in [168, 169] for x in [5, 6]]),
    ]:

        def read(c, store=store, label=label):
            t = monotonic()
            a = store.load(c)
            ckey = "_".join(map(str, c))
            if label == "field":
                assert np.isfinite(a).all() and a.shape == (64, 256, 256)
            else:
                assert a.shape == (128, 128, 128)
            size = (store.cache / (ckey + ".bin")).stat().st_size - 32
            return size, round(monotonic() - t, 3), store.proofs[ckey]

        for cache in (False, True):
            t = monotonic()
            with ThreadPoolExecutor(store.jobs) as pool:
                stats = list(pool.map(read, coords))
            secs = monotonic() - t
            n = sum(s[0] for s in stats)
            print(
                label,
                cache,
                n,
                round(secs, 3),
                round(n / secs / 1e6, 3),
                [s[1] for s in stats],
                flush=True,
            )
            receipt.append(
                {
                    "label": label,
                    "cache": cache,
                    "seconds": secs,
                    "bytes": n,
                    "stats": stats,
                }
            )
            Path("bench.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run()
