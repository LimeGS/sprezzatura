import json
import os
from pathlib import Path

import numpy as np
from check_roi import mesh
from distance import closest

from experiment24 import roi

src = Path(os.environ.get("ANCHORS", "earlier/datos"))
un = np.load(src / "unresolved.npz")
before = []
for n in [90, 91]:
    z = np.load(src / f"E23{n}.npz")
    before.append(z["p"][roi(z["p"]) & (z["ct"] >= 80)])
old = np.vstack(before)
_, idx = np.unique(np.floor(old).astype(int), axis=0, return_index=True)
old = old[idx]
assert len(old) == 20612
print(old.shape, un["xyz"].shape)
report = {}
for name in ["Dbase", "D"]:
    ds = []
    by = []
    for n in [90, 91]:
        p, t, g = mesh(name, n)
        ds.append(closest(p, t, old)[0])
        by.append(closest(p, t, un["xyz"])[0])
    d = np.stack(ds, axis=1)
    b = np.stack(by, axis=1)
    m = d.min(1) <= 2
    j = b.argmin(1)
    m2 = b.min(1) <= 2
    same = un["old_turn"] == -90 - j
    r = {
        "anchors": len(m),
        "close": int(m.sum()),
        "recovered": int(m2.sum()),
        "same": int((m2 & same).sum()),
        "other": int((m2 & ~same).sum()),
        "both": int((b.max(1) <= 2).sum()),
        "still_out": int((~m2).sum()),
    }
    print(name, r)
    report[name] = r
    np.savez_compressed(
        "export/" + name + "-anchors.npz",
        xyz=old,
        distance_90_91=d,
        unresolved_xyz=un["xyz"],
        source=un["old_turn"],
        unresolved_distance_90_91=b,
    )
Path("export/anchor-report.json").write_text(json.dumps(report, indent=2))
