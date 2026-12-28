"""Geometry-only measurements. Apply to all three arms only after exact equality."""

import contextlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from prepare import DIR, check, mesh, read, sha, write


def shared(root: Path) -> None:
    sys.path.insert(0, str(root / "code"))
    from edge import rays
    from metrics import bending, compile_kernel, intersect

    done = read(root / "jointAB/b_0168_0008_0005/done.json")
    cfg = read(DIR / "plain/config.json")
    xyz, _, t = mesh(DIR / "plain/sheet/mesh.obj")
    for key in ("zero", "low"):
        p, _, f = mesh(DIR / key / "sheet/mesh.obj")
        check(np.array_equal(p, xyz) and np.array_equal(f, t), "geometry differs")
    u = root / "jointAB/b_0168_0008_0005/turn_-090/sheet/mesh.obj"
    check(sha(u) == done["output_sha256"]["turn_-090/sheet/mesh.obj"], "turn -90")
    v, _, s = mesh(u)
    p = xyz / 8.64
    low, high = [
        (np.array(done["core_" + x + "_zyx"]) * 2 + [0, 480, 0])[::-1]
        for x in ("start", "stop")
    ]

    def core(q: np.ndarray) -> np.ndarray:
        return ((q >= low) & (q < high)).all(1)

    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        lib = compile_kernel(Path(tmp))
        ids, pts = intersect(lib, p, t, p, t)
        i, j = ids.T
        valid = (i < j) & ~(t[i, :, None] == t[j, None, :]).any((1, 2))
        _, q = intersect(lib, p, t, v / 8.64, s)
        result = {
            "self_pairs": int(valid.sum()),
            "self_core": int((valid & core(pts)).sum()),
            "cross_turn_pairs": len(q),
            "cross_turn_core": int(core(q).sum()),
            "dihedral_p95_deg": bending(p, t),
        }
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-shared",
                "-fPIC",
                str(root / "code/kit-nativo/tools/recto_rays.cpp"),
                "-o",
                str(Path(tmp) / "rays.so"),
            ],
            check=True,
        )
        fields = [
            np.load(DIR / "inputs" / k, mmap_mode="r") for k in ("W.npy", "ct.npy")
        ]
        origins = [
            np.rint(np.array(cfg[k]["origin_xyz"]) / 8.64) for k in ("grid", "ct_grid")
        ]
        src = (p, t.astype("i8"))
        with contextlib.chdir(tmp):
            result["odd_x_ct_with_halo"] = rays(*fields, *origins, src, src)
    write(DIR / "support.json", result)
    print(result)


if __name__ == "__main__":
    shared(Path(os.environ["R"]))
