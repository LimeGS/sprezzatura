"""Run paired local recto experiments on the pinned native patches."""

import argparse
import json
from pathlib import Path

import numpy as np
from local_surface import sample
from recto_layers import (
    UM,
    D,
    eligible,
    features,
    forward_fit,
    gradient_edge,
    reference,
    simulate,
    train,
)
from replay import hold, pilot


def load_patch(k, root, dense):
    folder = root / str(k)
    nodes = np.load(folder / "nodes.npy")
    p, n, locked = np.split(nodes, 3, axis=1)
    if not np.isfinite(nodes).all() or not np.allclose(np.linalg.norm(n, axis=1), 1):
        raise ValueError("invalid geometry")
    valid = np.minimum(p, 127 - p).min(1) >= 15
    grid = p[valid, None] + n[valid, None] * D[None, :, None]
    ct = np.load(dense / str(k) / "ct.npy")
    q = np.load(dense / str(k) / "qual.npy")
    if not np.allclose(locked - p, ((locked - p) * n).sum(1)[:, None] * n, atol=1e-7):
        raise ValueError("native motion is not normal")
    x = sample(ct, grid)
    scores = np.stack([sample(q[..., i], grid) for i in range(2)], -1)
    refs = np.full((len(x), 8), np.nan)
    for j, row in enumerate(x):
        obs = reference(row, scores[j])
        if obs is not None:
            refs[j] = obs
    base = ((locked - p) * n).sum(1)
    return nodes, valid, x, refs, base


def dataset(root, dense, ids):
    xs, ys, offsets = [], [], []
    for k in ids:
        _, valid, x, y, base = load_patch(k, root, dense)
        use = np.isfinite(y[:, 0])
        xs.append(x[use])
        ys.append(y[use])
        offsets.append(base[valid][use])
        print(k, len(x), use.sum(), eligible(y).sum(), flush=True)
    return np.vstack(xs), np.vstack(ys), np.concatenate(offsets)


def learn(root, dense):
    if set(pilot) & set(hold):
        raise ValueError("overlapping crops")
    x, y, b = dataset(root, dense, pilot)
    paired = eligible(y)
    aug = simulate(x[paired], y[paired], np.random.default_rng(1447))
    raw = train(x, y)
    joint = train(np.vstack([x, aug]), np.vstack([y, y[paired]]))
    priors = {
        "offset": float(np.median(y[:, 0] - b)),
        "seed": float(np.median(y[:, 0])),
        "n": len(y),
        "aug": len(aug),
        "ordered": int((y[:, 7] == 1).sum()),
    }
    return raw, joint, priors


def score(errors):
    a = np.abs(errors) * UM
    if not len(a):
        return {}
    return {
        "n": len(a),
        "mae": a.mean(),
        "median": np.median(a),
        "bias": errors.mean() * UM,
        "p95": np.percentile(a, 95),
        "one": int((a <= UM).sum()),
        "half": int((a <= UM / 2).sum()),
    }


def run_patch(k, root, dense, out, raw, joint, priors):
    from recto_geometry import bounds, continuity, guard

    nodes, valid, x, y, base = load_patch(k, root, dense)
    path = root / str(k)
    faces, lines, w, origin = [
        np.load(path / (name + ".npy")) for name in ("faces", "lines", "w", "origin")
    ]
    initial = base[valid]
    test = np.isfinite(y[:, 0])
    paired = eligible(y)
    sim = simulate(x[paired], y[paired], np.random.default_rng(k))
    bridge = simulate(x[paired], y[paired], np.random.default_rng(k), bridge=True)
    synth = (
        np.c_[
            np.full(len(sim), k),
            np.flatnonzero(valid)[paired],
            y[paired, 0],
            raw.predict(features(sim))[:, 0],
            joint.predict(features(sim))[:, 0],
            raw.predict(features(bridge))[:, 0],
            joint.predict(features(bridge))[:, 0],
        ]
        if len(sim)
        else np.empty((0, 7))
    )
    open_only = raw.predict(features(x))
    e6 = joint.predict(features(x))
    smooth, _ = continuity(nodes, valid, faces, e6, lines[:0])
    e7, supported = continuity(nodes, valid, faces, e6, lines)
    e8 = forward_fit(x, e7)
    for a in (e6, e7, e8):
        if not (np.diff(a, axis=1) > 0).all():
            raise ValueError("crossed layers")
    estimates = {
        "seed_offset": np.full(len(x), priors["seed"]),
        "fixed": initial + priors["offset"],
        "E4": gradient_edge(x, initial + priors["offset"]),
        "open_only": open_only[:, 0],
        "E6": e6[:, 0],
        "smooth": smooth[:, 0],
        "E7": e7[:, 0],
        "E8": e8[:, 0],
    }
    level = json.loads((path / "native.json").read_text())["level"]
    lo, hi = bounds(nodes[valid], w, origin, level)
    values = {"native": initial}
    diagnostics = {}
    exports = {}
    for method, target in estimates.items():
        bounded = np.clip(target, lo, hi)
        vertices, factor, bad = guard(nodes, faces, valid, bounded, w, origin, level)
        values[method] = initial + factor * (bounded - initial)
        if method in ("open_only", "E6", "E8"):
            exports[method] = vertices
        diagnostics[method] = {
            "unsafe_faces": bad,
            "clamped": int((target != bounded).sum()),
            "backtracked": int((factor < 1).sum()),
            "reverted": int((factor == 0).sum()),
        }
    layer_geometry = e8 + (values["E8"] - e8[:, 0])[:, None]
    np.savez(
        out / f"{k}.npz",
        vertices=exports["E8"],
        open_only=exports["open_only"],
        E6=exports["E6"],
        depths_e6=e6 + (values["E6"] - e6[:, 0])[:, None],
        faces=faces,
        valid=valid,
        depths=layer_geometry,
        normals=nodes[:, 3:6],
        seed=nodes[:, :3],
        native=nodes[:, 6:],
    )
    table = np.column_stack(
        [
            np.full(len(x), k),
            np.flatnonzero(valid),
            y[:, 0],
            y[:, 4],
            y[:, 7],
            supported,
            *values.values(),
        ]
    )[test]
    diag = {
        "vertices": len(nodes),
        "profiles": len(x),
        "references": len(table),
        "synth": len(sim),
        "trace_supported": int(supported.sum()),
        "geometry": diagnostics,
    }
    print(k, len(table), len(sim), flush=True)
    return table, synth, diag


METHODS = [
    "native",
    "seed_offset",
    "fixed",
    "E4",
    "open_only",
    "E6",
    "smooth",
    "E7",
    "E8",
]


def metrics(table, ref=2):
    return {
        name: score(table[:, 6 + j] - table[:, ref]) for j, name in enumerate(METHODS)
    }


def run(root, dense, out):
    out.mkdir(parents=True)
    raw, joint, priors = learn(root, dense)
    result = {"pilot": priors, "crops": {}}
    real = []
    synth = []
    for k in hold:
        a, b, diag = run_patch(k, root, dense, out, raw, joint, priors)
        real.append(a)
        synth.append(b)
        result["crops"][k] = dict(diag, metrics=metrics(a))
    a, b = np.vstack(real), np.vstack(synth)
    np.savetxt(
        out / "paired.csv",
        a,
        delimiter=",",
        header="crop,vertex,half_height,threshold80,orientation,trace,"
        + ",".join(METHODS),
        comments="",
    )
    np.savetxt(
        out / "synthetic.csv",
        b,
        delimiter=",",
        header="crop,vertex,target,open_only,E6,bridge_open,bridge_E6",
        comments="",
    )
    result["primary"] = metrics(a)
    result["fixed_threshold"] = metrics(a, 3)
    result["ordered"] = metrics(a[a[:, 4] == 1])
    result["reversed"] = metrics(a[a[:, 4] == -1])
    result["trace_supported"] = metrics(a[a[:, 5] == 1])
    result["synthetic"] = {
        name: score(b[:, j] - b[:, 2]) for j, name in enumerate(["open_only", "E6"], 3)
    }
    result["synthetic"]["seed_offset"] = score(priors["seed"] - b[:, 2])
    result["bridged"] = {
        name: score(b[:, j] - b[:, 2]) for j, name in enumerate(["open_only", "E6"], 5)
    }
    (out / "metrics.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(result["primary"], result["synthetic"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dense", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
