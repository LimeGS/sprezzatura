"""Optional, offline-capable PHerc1447 replay. The C++ benchmark has no Python dependency."""

import hashlib
import json
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from itertools import product
from pathlib import Path

import numpy as np
from numcodecs import blosc
from scipy.ndimage import gaussian_filter, map_coordinates

BASE = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/c58fda022e2522da49bc8affa3eebdbbef437ad5"
CT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0"
CROPS = json.loads(Path(__file__).with_name("crops.json").read_text())


def fetch(path, url, digest, span=None):
    if path.exists():
        b = path.read_bytes()
    else:
        if "--fetch" not in sys.argv:
            raise FileNotFoundError(path)
        cmd = [
            "curl",
            "--proto",
            "=https",
            "--max-time",
            "180",
            "--retry",
            "2",
            "--max-filesize",
            "16777216",
            "-fsSL",
        ]
        if span:
            cmd += ["-r", f"{span[0]}-{span[1]}"]
        b = subprocess.check_output(cmd + [url])
    if hashlib.sha256(b).hexdigest() != digest:
        raise ValueError("digest mismatch for " + str(path))
    if not path.exists():
        with path.open("xb") as f:
            f.write(b)
    return b


def lines(raw):
    i = 0
    while i < len(raw):
        f, n = struct.unpack_from("<BI", raw, i)
        if f > 1 or not 2 <= n <= 1000000:
            raise ValueError("invalid SPZFIBR1 range")
        yield f, np.frombuffer(raw, "<f4", 3 * n, i + 5).reshape(-1, 3)
        i += 5 + 12 * n


def prepare(id_):
    k = str(id_)
    row = CROPS[k]
    x, y, z = row["xyz_chunk"]
    xyz = np.array([x, y, z]) * 128
    start = id_ * 1000000
    raw = fetch(
        cache / ("r" + str(start)),
        BASE + "/fibres/fibres.bin",
        row["fibre_sha256"],
        [start, start + row["fibre_bytes"] - 1],
    )
    c = fetch(cache / (k + ".ct"), f"{CT}/{z}/{y}/{x}", row["ct_sha256"])
    o = (xyz + 64 - [0, 480, 0]) // [512, 512, 128] * [512, 512, 128] + [0, 480, 0]
    shard = f"{z // 2}/{(128 * y + 64 - 480) // 4096}/{x // 32}"
    b = fetch(
        cache / (k + ".blosc"),
        BASE + "/wsm_only/field_wsm_only.zarr/c/" + shard,
        row["field_sha256"],
        row["field_range"],
    )
    w = np.frombuffer(blosc.decompress(b), "<f4").reshape(64, 256, 256)
    ct = np.frombuffer(c, "u1").reshape(128, 128, 128)
    points = np.mgrid[24:105:6, 24:105:6, 24:105:6].reshape(3, -1).T.astype(float)
    coords = ((points + xyz - o) / 2).T[::-1]
    inside = np.all((coords >= 3) & (coords < np.array(w.shape)[:, None] - 3), axis=0)
    points = points[inside]
    g = np.stack(
        [
            map_coordinates(a, coords[:, inside], order=1)
            for a in np.gradient(gaussian_filter(w, 1.25))[::-1]
        ],
        axis=1,
    )
    valid = (np.linalg.norm(g, axis=1) > 0.03) & (np.linalg.norm(g, axis=1) < 0.6)
    g = g[valid]
    points = points[valid]
    g /= np.linalg.norm(g, axis=1)[:, None]
    root = outdir / k
    root.mkdir()
    np.save(root / "ct.npy", ct)
    np.save(root / "rays.npy", np.c_[points, g])
    with (root / "fibres.bin").open("wb") as out:
        out.write(b"SPZFIBR1")
        for fam, p in lines(raw[row["start"] : row["stop"]]):
            q = (p - xyz).astype("<f4")
            if ((q >= -6) & (q < 134)).all(1).any():
                out.write(struct.pack("<BI", fam, len(q)))
                out.write(q.tobytes())


pilot = [2100, 3300, 4000, 4750, 5100, 6000, 6900, 8050, 8700, 9200]
hold = [900, 2600, 3650, 4400, 5550, 6500, 7600, 9600]


def run(job):
    k, mode, floor = job
    out = subprocess.check_output(
        [sys.argv[1], str(outdir / str(k)), str(floor), mode], text=True
    )
    (outdir / str(k) / f"{floor}-{mode}.csv").write_text(out)
    return job, np.loadtxt(StringIO(out), delimiter=",", skiprows=1, ndmin=2)


def check(a, b, swap, reverse):
    b = b.copy()
    if reverse:
        b[:, 1] *= -1
    if swap != reverse:
        b[:, 2] *= -1
    key = lambda x: x[np.lexsort((x[:, 2], x[:, 1], x[:, 0]))]
    a, b = key(a), key(b)
    if a.shape != b.shape or not np.allclose(a, b, atol=0.001, rtol=1e-5):
        raise ValueError("control mismatch")


def score(a):
    gaps = {}
    for i, d, f, *_ in a:
        if f == 0:
            gaps.setdefault(i, []).append(d)
    b = []
    for i, d, f, tr, m, dr, n in a:
        if f:
            b.append(
                [f, tr, min([abs(x - d) for x in gaps.get(i, [])] + [100]), n, m, dr]
            )
    return np.array(b).reshape(-1, 6)


def rates(b):
    vals = []
    for f in (1, -1):
        x = b[b[:, 0] == f]
        vals.extend(
            [
                len(x),
                int((x[:, 3] >= 2).sum()),
                int((x[:, 2] <= 2).sum()),
                int((x[:, 3] == 0).sum()),
            ]
        )
    return vals


def summarize(d, ids, floor, name):
    samples = []
    for k in ids:
        a = d[k, "normal", floor]
        if floor == 80:
            for j, m in enumerate(["swap", "reverse", "both"], 1):
                check(a, d[k, m, 80], bool(j & 1), bool(j & 2))
        b = score(a)
        samples.append(b)
        if floor == 80:
            print(k, len(a) - len(b), *rates(b))
    a = np.vstack(samples)
    for label, b in [("E2", a), ("E3", a[a[:, 1] == 1])]:
        print(name, floor, label, *rates(b))
        diff = []
        for sample in samples:
            if label == "E3":
                sample = sample[sample[:, 1] == 1]
            u, h, _, _, v, r, _, _ = rates(sample)
            if u and v:
                diff.append(h / u - r / v)
        if diff:
            vals = np.array(list(product([-1, 1], repeat=len(diff)))) @ np.asarray(diff)
            print(
                "positive",
                sum(d > 0 for d in diff),
                "of",
                len(diff),
                "mean diff",
                round(np.mean(diff), 5),
                "two-sided sign flip",
                np.mean(abs(vals) >= abs(sum(diff)) - 1e-12),
            )


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] != "--fetch"):
        raise SystemExit("usage: replay.py BINARY CACHE NEW_OUTPUT [--fetch]")
    cache = Path(sys.argv[2])
    outdir = Path(sys.argv[3])
    cache.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(prepare, pilot + hold))
    jobs = list(product(pilot + hold, ["normal"], [70, 80, 90])) + list(
        product(pilot + hold, ["reverse", "swap", "both"], [80])
    )
    with ThreadPoolExecutor(5) as pool:
        d = dict(pool.map(run, jobs))
    print(
        "crop E0 VH_total VH_dark VH_near_E0 VH_no_dark HV_total HV_dark HV_near_E0 HV_no_dark"
    )
    for level in [80, 70, 90]:
        summarize(d, pilot, level, "pilot")
        summarize(d, hold, level, "hold")
