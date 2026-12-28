"""Reassemble pinned inputs offline. Lift each trace interval through its unique OBJ face."""

import hashlib
import itertools
import json
import os
import struct
from pathlib import Path

import numpy as np
from numcodecs import blosc

DIR = Path(__file__).resolve().parent


def check(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, d: dict) -> None:
    path.write_text(json.dumps(d, indent=2, allow_nan=False, sort_keys=True) + "\n")


def restore(
    cache: Path,
    done: dict,
    name: Path,
    kind: str,
    dims: tuple[int, int, int],
    dtype: str,
) -> None:
    bounds = "input" if kind == "field" else "ct"
    lo, hi = [np.array(done[bounds + "_" + k + "_zyx"]) for k in ("lo", "hi")]
    vol = np.empty(tuple(hi - lo), dtype=dtype)
    for key, h in done[kind + "_sources"].items():
        raw = (cache / (key + ".bin")).read_bytes()
        check(raw[:32].hex() == h == hashlib.sha256(raw[32:]).hexdigest(), key)
        data = blosc.decompress(raw[32:]) if kind == "field" else raw[32:]
        tile = np.frombuffer(data, dtype=dtype).reshape(dims)
        start = np.array(list(map(int, key.split("_")))) * dims
        a = np.maximum(lo, start)
        b = np.minimum(hi, start + dims)
        vol[tuple(map(slice, a - lo, b - lo))] = tile[
            tuple(map(slice, a - start, b - start))
        ]
    np.save(name, vol)
    check(sha(name) == done[kind + "_sha256"], kind + " reassembly failed")


def mesh(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lines = p.read_bytes().splitlines()

    def arr(prefix: bytes, n: int) -> np.ndarray:
        return np.fromstring(
            b" ".join(x[len(prefix) :] for x in lines if x.startswith(prefix)), sep=" "
        ).reshape(-1, n)

    xyz, uv = arr(b"v ", 3), arr(b"vt ", 2)
    idx = (
        np.fromstring(
            b" ".join(x[2:] for x in lines if x.startswith(b"f ")).replace(b"/", b" "),
            sep=" ",
            dtype="i4",
        ).reshape(-1, 3, 3)
        - 1
    )
    check(np.all(idx == idx[:, :, :1]), "face index layout")
    check(
        len(xyz) == len(uv) and idx.min() >= 0 and idx.max() < len(xyz), "index range"
    )
    return xyz, uv, idx[:, :, 0].copy()


def lift(
    xy: np.ndarray, xyz: np.ndarray, uv: np.ndarray, t: np.ndarray
) -> dict[str, np.ndarray]:
    # Intersect each segment with every candidate triangle in UV by clipping
    # the [0,1] interval where all three affine barycentric coordinates are >=0.
    corners = uv[t]
    mn, mx = corners.min(1), corners.max(1)
    bary = []
    faces = []
    segments = []
    cuts = []
    for i, (q, z) in enumerate(itertools.pairwise(xy)):
        cand = np.flatnonzero(
            ((mn <= np.maximum(q, z)) & (mx >= np.minimum(q, z))).all(1)
        )
        check(len(cand) > 0, "empty candidate set")
        x = corners[cand]
        m = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1)
        w = np.linalg.solve(
            m, (np.stack([q, z]) - x[:, :1]).transpose(0, 2, 1)
        ).transpose(0, 2, 1)
        w = np.concatenate([1 - w.sum(2, keepdims=True), w], axis=2)
        a = w[:, 0]
        d = w[:, 1] - a
        with np.errstate(divide="ignore", invalid="ignore"):
            left = np.maximum(0, np.max(np.where(d > 0, -a / d, -np.inf), 1))
            right = np.minimum(1, np.min(np.where(d < 0, -a / d, np.inf), 1))
        hits = np.flatnonzero((left + 1e-12 < right) & ~((d == 0) & (a < 0)).any(1))
        hits = hits[np.argsort(left[hits])]
        check(
            len(hits) > 0
            and np.max(np.abs(np.r_[left[hits], 1] - np.r_[0, right[hits]])) < 1e-9,
            "non-unique or missing preimage",
        )
        u = np.column_stack((left[hits], right[hits]))
        cuts.extend(u)
        faces.extend(cand[hits])
        bary.extend(a[hits, None, :] + u[:, :, None] * d[hits, None, :])
        segments.extend([i] * len(hits))
    face = np.array(faces)
    triangles = t[face]
    adjacent = (triangles[1:, :, None] == triangles[:-1, None, :]).sum((1, 2))
    check(np.all(adjacent >= 2), "non-adjacent triangles")
    bary = np.array(bary)
    check(
        bary.min() > -1e-9 and np.allclose(bary.sum(2), 1, rtol=0, atol=1e-10),
        "weights",
    )
    v3 = bary @ xyz[triangles]
    check(np.max(np.abs(v3[1:, 0] - v3[:-1, 1])) < 1e-6, "3D jump")
    return {
        "face": face,
        "bary": bary,
        "segment": np.array(segments),
        "cuts": np.array(cuts),
        "pieces": v3,
    }


def setup(root: Path, cli: Path) -> None:
    check(
        not any(
            (DIR / k).exists()
            for k in (
                "input.json",
                "fit.spz",
                "trace.npz",
                "inputs",
                "plain",
                "zero",
                "low",
            )
        ),
        "fresh output required",
    )
    joint = root / "jointAB/b_0168_0008_0005/turn_-091"
    done = read(joint.parent / "done.json")
    settings = read(root / "run/pilot/b_0169_0009_0005/AB/settings.json")
    check(sha(cli) == settings["cli"], "binary")
    for k in ("sheet/mesh.obj", "config.json", "sheet/SHEET-EXTRACT.json", "ct0.npy"):
        check(sha(joint / k) == done["output_sha256"]["turn_-091/" + k], k)
    fib = root / "fibres"
    crop = read(fib / "AB91/crop.json")
    trace = fib / "seam-91--2/eight/fibers.json"
    detection = read(trace)
    check(detection["n_fibers"] == 1 and detection["settings"]["views"] == 8, "trace")
    check(
        crop["ct_sha256"] == sha(joint / "ct0.npy")
        and crop["input_sha256"] == sha(fib / "AB91/input.npz"),
        "crop",
    )
    points = np.array(detection["fibers"][0]["spans"][0]["points"])[:, :2]
    check(len(points) == 17, "points")
    xy = points + np.array(crop["offset_yx"])[::-1]
    xyz, uv, t = mesh(joint / "sheet/mesh.obj")
    pieces = lift(xy, xyz, (uv - uv.min(0)) / 8.64, t)
    np.savez(DIR / "trace.npz", **pieces, xy=xy)
    fitted = pieces["pieces"][pieces["segment"] < 10]
    withheld = pieces["pieces"][pieces["segment"] >= 11]
    curve = np.vstack([fitted[:, 0], fitted[-1, 1]])
    seg = np.diff(curve, axis=0)
    tilt = np.rad2deg(
        np.arcsin((np.abs(seg[:, 2])).sum() / np.linalg.norm(seg, axis=1).sum())
    )
    check(tilt < 45, "H assumption unsupported")
    cfg = read(joint / "config.json")
    rel = (curve - np.array(cfg["ct_grid"]["origin_xyz"])) / 8.64
    check(
        rel[:, 0].min() + done["ct_lo_zyx"][2]
        < 3072
        < rel[:, 0].max() + done["ct_lo_zyx"][2],
        "plane",
    )
    sample = DIR / "fit.spz"
    sample.write_bytes(
        struct.pack("<8sBI", b"SPZFIBR1", 1, len(curve)) + rel.astype("<f4").tobytes()
    )
    inputs = DIR / "inputs"
    inputs.mkdir()
    restore(
        root / "run/cache/698c5b1a32434e07d31ded3a70ec3e6a",
        done,
        inputs / "ct.npy",
        "ct",
        (128, 128, 128),
        "u1",
    )
    restore(
        root / "run/cache/b1e7fbf4d4e4e0392d2d2ff9fe5eea2a",
        done,
        inputs / "W.npy",
        "field",
        (64, 256, 256),
        "<f4",
    )
    cfg.update(field=str(inputs / "W.npy"), ct=str(inputs / "ct.npy"))
    plain = DIR / "plain"
    plain.mkdir()
    write(plain / "config.json", cfg)
    cfg.update(fibres=str(sample), fibre_family="H")
    for key, weight in [("zero", 0.0), ("low", 0.025)]:
        branch = DIR / key
        branch.mkdir()
        cfg["fibre_align"]["align_weight"] = weight
        write(branch / "config.json", cfg)
    write(
        DIR / "input.json",
        {
            "cli": sha(cli),
            "ct": sha(inputs / "ct.npy"),
            "field": sha(inputs / "W.npy"),
            "mesh": sha(joint / "sheet/mesh.obj"),
            "detection": sha(trace),
            "trajectory": sha(sample),
            "origin_config": sha(joint / "config.json"),
            "crop": crop,
            "detector": detection["settings"],
            "fitted_points": len(curve),
            "fitted_pieces": len(fitted),
            "held_pieces": len(withheld),
            "total_pieces": len(pieces["face"]),
            "length_fit_vox": float(np.linalg.norm(seg, axis=1).sum() / 8.64),
            "length_held_vox": float(
                np.linalg.norm(withheld[:, 1] - withheld[:, 0], axis=1).sum() / 8.64
            ),
            "inclination_deg": float(tilt),
        },
    )


if __name__ == "__main__":
    setup(Path(os.environ["R"]), Path(os.environ["SPZ_CLI"]))
