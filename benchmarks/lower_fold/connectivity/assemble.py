"""Bind the E23 sparse geometry to the E22 CT and verify paired UV triangles."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from extra.extent import keys


def key(row, col):
    return (row.astype("i8") << 32) | col


def apply_to_original(ref, delta):
    old = key(ref["row"], ref["col"])
    new = key(delta["row"], delta["col"])
    if len(np.unique(new)) != len(new):
        raise ValueError("Overlapping patches")
    i = np.isin(old, new)
    if i.any():
        idx = np.searchsorted(new, old[i])
        if not np.array_equal(delta["old_xyz"][idx], ref["new_xyz"][i]):
            raise ValueError("E22 chain does not match")
        for name in ["old_xyz", "before"]:
            delta[name][idx] = ref[name][i]
    result = {k: np.concatenate([ref[k][~i], delta[k]]) for k in delta}
    idx = key(result["row"], result["col"]).argsort()
    return {k: v[idx] for k, v in result.items()}


def triangles(mask, changed):
    cells = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    touched = changed[:-1, :-1] | changed[:-1, 1:] | changed[1:, :-1] | changed[1:, 1:]
    y, x = np.nonzero(touched & cells)
    a = y * mask.shape[1] + x
    b = a + mask.shape[1]
    f = np.concatenate(
        [np.stack([a, a + 1, b], axis=1), np.stack([b + 1, b, a + 1], axis=1)]
    )
    return f[changed.ravel()[f].any(1)]


def svd_metric(x, uv, faces):
    p = x.reshape(-1, 3)[faces].astype(float)
    q = uv.reshape(-1, 2)[faces].astype(float)
    e = p[:, 1:] - p[:, :1]
    edge = q[:, 1:] - q[:, :1]
    u = np.linalg.norm(e[:, 0], axis=1)
    v = np.sum(e[:, 0] * e[:, 1], axis=1) / u
    w = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1) / u
    if not (np.isfinite(w).all() and (w > 0).all()):
        raise ValueError("Degenerate triangle")
    m = edge[:, 0] / u[:, None]
    z = (edge[:, 1] - m * v[:, None]) / w[:, None]
    J = np.stack([m, z], axis=2)
    if (np.linalg.det(J) <= 0).any():
        raise ValueError("Flipped UV")
    return abs(np.linalg.svd(J, compute_uv=False) - 1).max(1) * 100


def stage(work, replay, base, volumes, extra):
    dest = work / "delivery"
    dest.mkdir(exist_ok=True)
    stats = {}
    aggregate = [[], []]
    for n in (90, 91):
        original = np.load(replay / "out" / f"accepted{n}.npz")
        arrays = []
        uvgrid = np.load(replay / "out" / f"native{n}.npy", "r")
        points = np.load(base / f"all{n}" / "pts.npy", "r")
        mask = np.load(base / f"all{n}" / "mask.npy", "r")
        gray = np.load(base / f"all{n}" / "gray.npy", "r")
        for scope, vol in [("core", volumes), ("outer", extra)]:
            p = dict(np.load(work / scope / f"accepted{n}.npz"))
            if not len(p["row"]):
                continue
            co = np.array(json.loads((vol / "frame.json").read_text())["ct_origin_xyz"])
            a = np.load(vol / "ct.npy", "r")
            for k, h in [("before", "old_xyz"), ("after", "new_xyz")]:
                q = p[h] - co
                p[k] = map_coordinates(
                    a, q[:, ::-1].T, order=1, output="f4", cval=np.nan
                )
                if not np.isfinite(p[k]).all():
                    raise ValueError("Invalid CT coverage")
            arrays.append(p)
            for name, chosen in (
                [("contact", p["col"] < 3000), ("pair", p["col"] >= 3000)]
                if scope == "core"
                else [("edge", p["row"] > 0)]
            ):
                if not chosen.any():
                    continue
                part = {k: v[chosen] for k, v in p.items()}
                r, c = part["row"], part["col"]
                y0, x0 = int(r.min() - 10), int(c.min() - 10)
                rs, cs = slice(y0, int(r.max() + 11)), slice(x0, int(c.max() + 11))
                y, x = r - y0, c - x0
                src = points[:, rs, cs].transpose(1, 2, 0).copy()
                valid = mask[rs, cs].copy().astype(bool)
                old = (
                    (original["row"] >= y0)
                    & (original["row"] < rs.stop)
                    & (original["col"] >= x0)
                    & (original["col"] < cs.stop)
                )
                yo, xo = original["row"][old] - y0, original["col"][old] - x0
                src[yo, xo] = original["new_xyz"][old]
                if not (
                    np.array_equal(src[y, x], part["old_xyz"]) and valid[y, x].all()
                ):
                    raise ValueError("E22 grid mismatch")
                post = src.copy()
                post[y, x] = part["new_xyz"]
                changed = np.zeros_like(valid)
                changed[y, x] = True
                faces = triangles(valid, changed)
                uv = uvgrid[y0 - 21120 : rs.stop - 21120, cs]
                a0 = svd_metric(src, uv, faces)
                a1 = svd_metric(post, uv, faces)
                for i, j in enumerate([a0, a1]):
                    aggregate[i].append(j)
                before = gray[rs, cs].copy()

                def level(x):
                    return np.rint((x - 20) * (255 / 155)).clip(0, 255).astype("u1")

                before[yo, xo] = level(original["after"][old])
                if abs(before[y, x].astype("i4") - level(part["before"])).max() > 1:
                    raise ValueError("CT level mismatch")
                after = before.copy()
                after[y, x] = level(part["after"])
                np.savez_compressed(
                    dest / f"{name}{n}.npz",
                    origin_rc=[y0, x0],
                    mask=valid,
                    changed=changed,
                    old_xyz=src,
                    new_xyz=post,
                    uv=uv,
                    before=before,
                    after=after,
                )
                b = part["before"] >= 80
                d = part["after"] >= 80
                stats[name + str(n)] = {
                    "n": len(y),
                    "ct80_before": int(b.sum()),
                    "ct80_after": int(d.sum()),
                    "lost": int((b & ~d).sum()),
                    "gained": int((~b & d).sum()),
                    "faces": len(faces),
                    "strain_before": np.percentile(a0, [50, 95, 100]).tolist(),
                    "strain_after": np.percentile(a1, [50, 95, 100]).tolist(),
                    "motion_vox": np.percentile(
                        np.linalg.norm(post[y, x] - src[y, x], axis=1), [50, 95, 100]
                    ).tolist(),
                }
        delta = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
        ix = key(delta["row"], delta["col"]).argsort()
        delta = {k: v[ix] for k, v in delta.items()}
        np.savez(dest / f"delta{n}.npz", **delta)
        np.savez(dest / f"accepted{n}.npz", **apply_to_original(original, delta))
    report = {
        k: sum(entry[k] for entry in stats.values())
        for k in ("n", "ct80_before", "ct80_after", "lost", "gained", "faces")
    }
    report["uv_strain_before_after"] = [
        np.percentile(np.concatenate(g), [50, 95, 100]).tolist() for g in aggregate
    ]
    report["sites"] = stats
    ids = [set(), set()]
    for scope in ("core", "outer"):
        folder = work / "verify" / scope
        clearance = json.loads((folder / "clearance.json").read_text())
        selfcheck = json.loads((folder / "self.json").read_text())
        for n in ("90", "91"):
            if (
                selfcheck[n]["new"]
                or clearance[n]["new_count"]
                or clearance[n]["new_static_count"]
            ):
                raise ValueError("Regression in geometry")
        for i, label in enumerate(("before", "after")):
            ids[i].update(keys(np.load(folder / f"{label}.npz")))
    if ids[1] - ids[0]:
        raise ValueError("New inter-turn crossings")
    report["crossings"] = [len(k) for k in ids]
    report["new_pairs"] = 0
    report["scope"] = (
        "Affected E22 UV triangles, P50 P95 max %, complete four-corner cells, unchanged E22 layout, zero new strict proper crossings."
    )
    (dest / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "replay", "base", "volumes", "extra"):
        cli.add_argument(name, type=Path)
    stage(**vars(cli.parse_args()))
