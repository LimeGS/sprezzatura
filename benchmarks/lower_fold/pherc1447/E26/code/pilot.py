import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from e24_apply import paired
from fullrun import compute

base = Path.cwd()


def run(name, lo, hi, pl, ph, region):
    p = base / name
    tmp = p / "inputs"
    tmp.mkdir(parents=True, exist_ok=True)
    inp = Path(os.environ["I"])
    desc = json.loads((inp / "frame.json").read_text())
    turn = json.loads(Path(os.environ["NATIVE_SETTINGS"]).read_text())["turn"]
    start = np.array(lo) // 2 - [0, 240, 0]
    stop = np.array(hi) // 2 - [0, 240, 0]
    corelo = np.array(pl) // 2 - [0, 240, 0]
    corehi = np.array(ph) // 2 - [0, 240, 0]
    orig = np.array(desc["field_source_start_zyx"])
    a = start - orig
    b = stop - orig
    w = np.load(inp / "field.npy", "r")[tuple(map(slice, a, b))].copy()
    assert tuple(stop - start) == w.shape
    c0 = np.array(lo) - 16
    a = c0 - desc["ct_origin_xyz"][::-1]
    b = np.array(hi) + 16 - desc["ct_origin_xyz"][::-1]
    vol = np.load(inp / "ct.npy", "r")[tuple(map(slice, a, b))].copy()
    assert tuple(b - a) == vol.shape
    np.save(tmp / "ct.npy", vol)
    field = SimpleNamespace(
        origin=np.array([0.0, 4147.2, 0.0]),
        spacing=np.full(3, 17.28),
        shape=np.array([12148, 3931, 4171]),
    )
    origin = c0[::-1] * 8.64
    opts = SimpleNamespace(
        sheet_step=1.016,
        cli=os.environ.get("SPZ_CLI", str(base / "fresh_cli")),
        sigma=1,
        min_faces=24,
        max_sites=3000000,
        retain_cli=True,
    )
    print(w.shape, vol.shape, flush=True)
    t = time.monotonic()
    if region in ("joint", "smooth"):
        w, r = paired(
            w, start, vol, origin, turn, 1.016, smooth_only=region == "smooth"
        )
        (p / "paired.json").write_text(json.dumps(r))
        print("Paired", r, time.monotonic() - t, flush=True)
    np.save(tmp / "W.npy", w)
    for n in (90, 91):
        out = p / f"turn_-0{n}"
        out.mkdir()
        rec = compute(
            out,
            opts.cli,
            turn,
            -n,
            field,
            start,
            corelo,
            corehi,
            vol,
            origin,
            opts,
            tmp,
        )
        rec["elapsed_s"] = time.monotonic() - t
        (out / "audit.json").write_text(json.dumps(rec, indent=2))
        print(n, rec, time.monotonic() - t, flush=True)


if __name__ == "__main__":
    run(
        sys.argv[1],
        [21534, 5020, 2848],
        [21746, 5272, 3064],
        [21570, 5056, 2884],
        [21710, 5236, 3028],
        sys.argv[2],
    )
