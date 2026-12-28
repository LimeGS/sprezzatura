"""Run the pinned E26 native CLI plus E21 on a fresh per-level workspace."""

import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from local27 import (
    BASE,
    TOOLS,
    R,
    digest,
    inputs,
    parent,
    read,
    require,
    save,
    tag,
    tasks,
)

sys.path.insert(0, str(TOOLS))
import fullrun as f


def repeat(c, g, n):
    started = time.monotonic()
    src = parent(c, g)
    name = f"turn_-0{n}"
    d = read(src / "done.json")
    cfg = read(src / name / "config.json")
    pin = read(R / "run/pilot/b_0169_0009_0005/AB/settings.json")
    cli = Path(os.environ.get("SPZ_CLI", BASE.parent / "E26/bin/sprezzatura"))
    require(digest(cli) == pin["cli"], "CLI")
    for tool, sha in pin["code"].items():
        require(digest(TOOLS / tool) == sha, tool)
    out = BASE / "replay" / tag(c, g, n)
    out.mkdir(exist_ok=False, parents=True)
    opts = SimpleNamespace(
        sheet_step=1.016, sigma=1, min_faces=24, max_sites=3000000, retain_cli=True
    )
    start, stop, lo, co = [
        np.array(d[k])
        for k in ("core_start_zyx", "core_stop_zyx", "input_lo_zyx", "ct_lo_zyx")
    ]
    field = SimpleNamespace(
        origin=np.array([0, 4147.2, 0]),
        spacing=np.full(3, 17.28),
        shape=np.array([12148, 3931, 4171]),
    )
    with tempfile.TemporaryDirectory(dir=out) as td:
        tmp = Path(td)
        vol = inputs(d)
        arr = inputs(d, False)
        origin = co[::-1] * 8.64
        if g == "CD":
            arr, _ = f.paired(
                arr, lo, vol, origin, cfg["turn"], 1.016, smooth_only=False
            )
        np.save(tmp / "W.npy", arr)
        np.save(tmp / "ct.npy", vol)
        require(
            digest(tmp / "ct.npy") == d["ct_sha256"]
            and digest(tmp / "W.npy") == d["field_sha256"],
            "source",
        )
        del arr
        status = f.compute(
            out,
            str(cli),
            cfg["turn"],
            -n,
            field,
            lo,
            start,
            stop,
            vol,
            origin,
            opts,
            tmp,
        )
    new = read(out / "config.json")
    require(
        all(new[k] == cfg[k] for k in cfg if k not in ("field", "ct"))
        and set(new) == set(cfg),
        "configuration",
    )
    old = d["levels"][str(-n)]
    require(
        status["status"] == old["status"]
        and (status.get("converged") or status["status"] == "empty_surface"),
        "state",
    )
    hashes = {}
    if status["status"] != "empty_surface":
        for item in [
            "sheet/mesh.obj",
            "sheet/xyz.npy",
            "sheet/normals.npy",
            "sheet/mask.npy",
            "owned.npy",
            "ct0.npy",
            "atlas.npz",
        ]:
            if item == "atlas.npz" and status["status"] == "halo_only":
                require(
                    status["audit"]["triangles"] == 0
                    and not (out / item).exists()
                    and name + "/" + item not in d["output_sha256"],
                    "unexpected halo atlas",
                )
                continue
            hashes[item] = digest(out / item)
            require(hashes[item] == d["output_sha256"][name + "/" + item], item)
    rec = {
        "key": out.name,
        "sha256": hashes,
        "src": digest(src / "done.json"),
        "cli": pin["cli"],
        "result": status,
        "matched": True,
        "field": d["field_sha256"],
        "ct": d["ct_sha256"],
        "wall_s": time.monotonic() - started,
        "child_rss": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "worker_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    save(out / "check.json", rec)
    print(out.name, status["status"], round(rec["wall_s"], 2), flush=True)


def weight(task):
    c, g, n = task
    p = parent(c, g) / f"turn_-0{n}" / "sheet/SHEET-EXTRACT.json"
    if not p.is_file():
        return 0
    r = read(p)
    return r["faces"] * (r["fibre_align"]["iterations"] + 90)


def handle(c, g, n):
    from checkpoint import atomic_task, code, signature

    out = BASE / "replay" / tag(c, g, n)
    ref = parent(c, g)
    settings = R / "run/pilot/b_0169_0009_0005/AB/settings.json"
    cli = Path(os.environ.get("SPZ_CLI", BASE.parent / "E26/bin/sprezzatura"))
    recipe = signature(
        [
            *code("repeat27.py"),
            ref / "done.json",
            ref / f"turn_-0{n}/config.json",
            cli,
            settings,
            *[TOOLS / k for k in sorted(read(settings)["code"])],
        ]
    )
    atomic_task(out, recipe, lambda: repeat(c, g, n))


def batch():
    from concurrent.futures import ThreadPoolExecutor

    def worker(task):
        c, g, n = task
        k = tag(c, g, n)
        print("start", k, flush=True)
        rc = subprocess.run(
            [sys.executable, __file__, *map(str, c), g, str(n)], check=False
        ).returncode
        print("exit", k, rc, flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=int(os.getenv("JOBS", "4"))) as pool:
        failures = list(pool.map(worker, sorted(tasks(), key=weight, reverse=True)))
        require(not any(failures), failures)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        handle(tuple(map(int, sys.argv[1:4])), sys.argv[4], int(sys.argv[5]))
    else:
        batch()
