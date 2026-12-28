"""PHerc1447 E26. Run from the private bundle. No provisioning or SSH side effects."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "kit-nativo"
INDEX = "57c4f0789dea216cb708ca1f9b44916cf0c7207c14afa7b7c4636b518e677313"
AXIS = "463c0e8a9a26104185f3869ac429dbd1b6221df3aef28782cae69eef610d6576"
PILOT = {(100, 5, 4)} | {(z, y, x) for z in (168, 169) for y in (8, 9) for x in (5, 6)}
LEVELS = [-90, -91]


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def offline(tools):
    index = tools / "field_wsm_fibres.zarr.chunk_minmax_v1.bin"
    require(
        digest(index) == INDEX
        and digest(tools / "pherc1447_umbilicus_smooth.json") == AXIS,
        "pins",
    )
    data = np.fromfile(index, dtype="f4,f4,u4,u4", offset=144).reshape(190, 16, 17)
    require(np.all(data["f2"] == 1), "index flags")
    # Halo 12 touches one neighbouring chunk in every direction, including the short last chunks.
    from scipy.ndimage import maximum_filter, minimum_filter

    lo = minimum_filter(data["f0"], 3).astype(float)
    hi = maximum_filter(data["f1"], 3).astype(float)
    masks = [(lo <= (k + 2) * 1.016) & (hi >= (k - 2) * 1.016) for k in LEVELS]
    plan = [
        (coord, [k for k, m in zip(LEVELS, masks) if m[coord]])
        for coord in np.ndindex(lo.shape)
    ]
    require(
        [int(m.sum()) for m in masks] == [8494, 8320]
        and np.logical_or(*masks).sum() == 8494,
        "plan",
    )
    return plan


def block(c):
    return "b_" + "_".join(f"{v:04d}" for v in c)


def verify(path, coord, levels, signature):
    d = read(path / "done.json")
    require(
        d["signature"] == signature
        and d["coord"] == list(coord)
        and set(d["levels"]) == set(map(str, levels)),
        path,
    )
    files = {
        str(f.relative_to(path)): digest(f)
        for f in path.rglob("*")
        if f.is_file() and f != path / "done.json"
    }
    require(files == d["output_sha256"] and d["field_sources"], path)
    for k, r in d["levels"].items():
        require(
            r["status"] in ("atlas", "halo_only", "empty_surface", "outside_range"), k
        )
        if r["status"] in ("atlas", "halo_only"):
            prefix = f"turn_{int(k):04d}/"
            require(
                all(
                    prefix + f in files
                    for f in ("owned.npy", "sheet/xyz.npy", "sheet/mask.npy", "ct0.npy")
                ),
                path,
            )
            require(
                r["converged"]
                and r["ct_check"]["max_abs_err_0_255"] <= 0.001
                and d["ct_sources"]
                and d["ct_sha256"],
                path,
            )
            require(r["ct_check"]["checked"] > 0, path)
            if os.getenv("SPZ_ENGINE") == "cudss" and list(coord) == [100, 5, 4]:
                rec = read(path / prefix / "sheet/SHEET-EXTRACT.json")
                require(
                    rec["fibre_align"]["stop_reason"].startswith("gpu_"), "GPU fallback"
                )
            if r["status"] == "atlas":
                require(
                    prefix + "atlas.npz" in files
                    and r["audit"]["triangles"] > 0
                    and r["audit"]["after"]["passed"],
                    path,
                )
    return d


def execute(out, group, subset, workers, plan):
    out.mkdir(parents=True, exist_ok=True)
    log = out / "jobs.log"
    opts = [
        "--cache",
        str(args.out / "cache"),
        "--cache-gib",
        "48",
        "--jobs",
        "4",
        "--sigma",
        "1",
        "--min-faces",
        "24",
    ]
    if group == "AB":
        opts.append("--control")
    if subset:
        opts += ["--only", *map(str, subset), "--retain-cli"]

    def run(action, *extra):
        cmd = [
            "sh",
            str(KIT / "tools/run.sh"),
            action,
            os.environ["SPZ_CLI"],
            str(out),
            *opts,
            *extra,
        ]
        start = time.monotonic()
        with log.open("ab") as f:
            subprocess.run(
                cmd,
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )

        with (out / "timing.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "action": action,
                        "args": extra,
                        "wall_s": time.monotonic() - start,
                    }
                )
                + "\n"
            )

    run("plan")
    expected = [[list(c), k] for c, k in plan if not subset or c == subset]
    require(
        [json.loads(x) for x in (out / "plan.jsonl").read_text().splitlines()]
        == expected,
        "plan mismatch",
    )
    settings = read(out / "settings.json")
    require(
        settings["axis_sha"] == AXIS
        and settings["index"] == INDEX
        and settings["paired_E24"] == (group == "CD")
        and settings["levels"] == LEVELS
        and settings["halo"] == 12
        and settings["sheet_step"] == 1.016,
        "settings",
    )
    sig = digest(out / "settings.json")
    tasks = {block(c): (c, k) for c, k in expected if k}

    def audit(final):
        present = {p.name for p in out.glob("b_*") if p.is_dir()}
        require(present <= tasks.keys() and (not final or present == tasks.keys()), out)
        rows = []
        for name in sorted(present):
            path = out / name
            stamp = out / (name + ".sha256.json")
            receipt = digest(path / "done.json")
            if stamp.exists():
                require(read(stamp) == receipt, path)
            d = verify(path, *tasks[name], sig)
            if name == block((100, 5, 4)):
                require(
                    all(v["status"] == "atlas" for v in d["levels"].values()),
                    "missing control",
                )
                if group == "CD":
                    require(d["e24"]["adjusted"] > 0, "missing update")
            if not stamp.exists():
                save(stamp, receipt)
            rows.append(
                {
                    k: d[k]
                    for k in ("coord", "levels", "range", "field_sources", "ct_sources")
                }
                | {"ct_sha256": d.get("ct_sha256")}
            )
        return rows

    audit(False)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(
            pool.map(
                lambda i: run("run", "--workers", str(workers), "--rank", str(i)),
                range(workers),
            )
        )
    run("summarize")
    s = read(out / "summary.json")
    require(not s["unprocessed"] and not s["unconverged"], out)
    return audit(True)


def pair(coord):
    base = (
        args.out / ("pilot" if coord else "full") / (block(coord) if coord else "all")
    )
    start = time.monotonic()
    both = [
        execute(base / g, g, coord, 1 if coord else args.workers, plan)
        for g in ("AB", "CD")
    ]
    for a, b in zip(*both, strict=True):
        require(
            all(
                a[k] == b[k]
                for k in ("coord", "field_sources", "ct_sources", "ct_sha256", "range")
            ),
            base,
        )
    save(
        base / "paired.json",
        {
            "blocks": len(both[0]),
            "last_invocation_s": time.monotonic() - start,
            "continuous_turn": False,
            "approved": False,
        },
    )


def evidence(root):
    files = [
        root / f
        for f in ("edges.json", "metrics.json", "references.json", "pooled.json")
    ]
    require(set(read(files[1])) == {block(c) for c in PILOT}, "geometry scope")
    require(len(read(files[2])) == 16, "old references")
    edges = read(files[0])
    require(
        set(edges) == {f"{block(c)}/{n}" for c in PILOT for n in LEVELS}, "edge scope"
    )
    require(
        all(
            any(
                k.endswith("/" + str(n)) and v.get("valid", 0) > 0
                for k, v in edges.items()
            )
            for n in LEVELS
        ),
        "no edge data",
    )
    for c in sorted(PILOT):
        name = block(c)
        base = root / "pilot" / name
        require(read(base / "geometry.json") == read(files[1])[name], "metric mismatch")
        for group in ("AB", "CD"):
            out = base / group
            path = out / name
            settings = read(out / "settings.json")
            require(
                settings["cli"] == digest(Path(os.environ["SPZ_CLI"]))
                and settings["paired_E24"] == (group == "CD")
                and settings["only"] == list(c),
                "pilot settings",
            )
            require(
                all(
                    digest(KIT / "tools" / k) == v for k, v in settings["code"].items()
                ),
                "runner changed",
            )
            require(
                settings["libraries"]
                == {
                    k: digest(Path(os.environ[k]))
                    for k in ("WF_SLIM_LIBRARY", "WF_SURFACE_CUDA_LIBRARY")
                    if os.getenv(k)
                },
                "GPU libraries",
            )
            verify(path, c, LEVELS, digest(out / "settings.json"))
            require(
                read(out / (name + ".sha256.json")) == digest(path / "done.json"),
                "receipt",
            )
            files.extend([path / "done.json", out / "settings.json"])
    return hashlib.sha256("".join(map(digest, files)).encode()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan", "pilot", "full"])
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "campaign.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = offline(KIT / "tools")
    save(args.out / "candidates.json", [(c, k) for c, k in plan if k])
    print(
        "candidate levels",
        sum(len(k) for c, k in plan),
        "pilot",
        [(c, k) for c, k in plan if c in PILOT],
        flush=True,
    )
    if args.mode == "pilot":
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            scheduled = {pool.submit(pair, c): c for c in sorted(PILOT)}
            errors = []
            for job in concurrent.futures.as_completed(scheduled):
                if job.exception() is not None:
                    errors.append((scheduled[job], str(job.exception())))
                    print("Pilot failed", errors[-1], flush=True)
            if errors:
                save(args.out / "issues.json", errors)
                raise SystemExit("Review failed blocks before continuing")
    elif args.mode == "full":
        require(
            os.getenv("E26_FULL") == "approved",
            "full campaign requires separate approval",
        )
        require(
            os.getenv("E26_REVIEWED_SHA256") == evidence(args.out),
            "review the verified pilot first",
        )
        pair(None)
