"""Certify index-preserving subdivision of a shared source OBJ by all three planes."""

import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from baseline import (
    MID,
    R,
    block,
    compile_kernel,
    digest,
    intersect,
    obj,
    read,
    require,
    save,
    split,
)


def cut(p: np.ndarray, t: np.ndarray, uv: np.ndarray, planes: np.ndarray) -> tuple:
    labels = np.zeros(len(t), dtype="i1")
    parent = np.arange(len(t), dtype="i4")
    results = []
    local = np.concatenate([uv[t], uv[t]], axis=2)
    for axis, plane in enumerate(planes):
        p, t, source, local, side, e, error = split(p, t, local, plane, axis)
        labels = (labels[source] * 2 + side).astype("i1")
        parent = parent[source]
        results.append(
            {
                "plane": int(plane),
                "axis": "XYZ"[axis],
                "max_area_vector_error_vox2": error,
                "edges_before_later_cuts": len(e),
            }
        )
    return p, t, local[:, :, :2], labels, parent, results


def edges(t: np.ndarray, flag: np.ndarray) -> np.ndarray:
    f = t[flag[t].sum(1) == 2]
    a = f.ravel()
    b = f[:, [1, 2, 0]].ravel()
    ok = flag[a] & flag[b]
    return np.column_stack([a[ok], b[ok]])


def check(
    lib, p: np.ndarray, t: np.ndarray, labels: np.ndarray, planes: np.ndarray
) -> list:
    stats = []
    for axis, plane in enumerate(planes):
        right = (labels & (4 >> axis)) != 0
        a, b = t[~right], t[right]
        flag = p[:, axis] == plane
        e, f = edges(a, flag), edges(b, flag)
        require(
            len(e) and Counter(map(tuple, e)) == Counter(map(tuple, f[:, ::-1])),
            "indices",
        )
        require(max(Counter(e.ravel()).values()) <= 2, "branch")
        require((p[a, axis] <= plane).all() and (p[b, axis] >= plane).all(), "side")
        # A proper crossing between opposite half spaces is impossible. Confirm with the same
        # kernel on all faces touching the plane, including new vertices on earlier cuts.
        z, _ = intersect(lib, p, a[flag[a].any(1)], p, b[flag[b].any(1)])
        require(not len(z), "opposite side crossing")
        stats.append(
            {
                "axis": "XYZ"[axis],
                "edges": len(e),
                "unpaired": 0,
                "crossings": len(z),
                "length_um": float(
                    np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1).sum() * 8.64
                ),
            }
        )
    return stats


def one(lib, tag: str):
    base = R / ("joint" + tag[:2]) / block((168, 8, 5))
    path = base / f"turn_-0{tag[2:]}"
    file = path / "sheet/mesh.obj"
    d = read(base / "done.json")
    sha = digest(file)
    require(
        d["levels"]["-" + tag[2:]]["converged"]
        and sha == d["output_sha256"][str(file.relative_to(base))],
        "input",
    )
    p0, t0 = obj(path)
    lines = file.read_text().splitlines()
    require(
        all(
            q.split("/")[0] == q.split("/")[1]
            for row in lines
            if row.startswith("f ")
            for q in row.split()[1:]
        ),
        "OBJ indices",
    )
    uv = np.array([row.split()[1:3] for row in lines if row.startswith("vt ")], float)
    p, t, local, labels, parent, stats = cut(p0, t0, uv, MID)
    require(
        np.array_equal(p[: len(p0)], p0) and len(np.unique(parent)) == len(t0),
        "lineage",
    )
    result = check(lib, p, t, labels, MID)
    area = lambda a: (
        np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2
    )
    a = area(p0[t0])
    b = area(p[t])
    require(
        (b > 0).all()
        and np.allclose(a, np.bincount(parent, weights=b), rtol=1e-7, atol=1e-8),
        "area",
    )
    rec = {
        "sha256": sha,
        "source_triangles": len(t0),
        "triangles": len(t),
        "source_area_vox2": float(a.sum()),
        "area_vox2": float(b.sum()),
        "occupied": np.bincount(labels, minlength=8).tolist(),
        "steps": stats,
        "final": result,
    }
    # Original faces are already archived. Save child triangles and assignments only.
    split_ids = np.flatnonzero((t >= len(p0)).any(1))
    np.savez_compressed(
        f"partition-{tag}.npz",
        vertices_added=p[len(p0) :],
        children=t[split_ids],
        source=parent[split_ids],
        uv_um=local[split_ids],
        side=labels[split_ids],
        unchanged=parent[(t < len(p0)).all(1)],
        unchanged_side=labels[(t < len(p0)).all(1)],
    )
    save(Path(f"partition-{tag}.json"), rec)
    print(tag, rec, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".") as temp:
        lib = compile_kernel(Path(temp))
        for tag in sys.argv[1:]:
            one(lib, tag)
