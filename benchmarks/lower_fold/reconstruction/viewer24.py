"""Prepare a local CT viewer and vertex-coloured PLYs for both stages."""

import base64
import json
import sys
from pathlib import Path

import numpy as np

from experiment24 import CENTER, HALF, Scan


def encode(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def intersections(q, plane):
    # Half-open rule includes vertices that lie on even lattice planes.
    d = q[:, :, 0] - plane
    i, j = np.nonzero((d < 0) ^ np.roll(d < 0, -1, axis=1))
    k = (j + 1) % 3
    a = q[i, j, 1:]
    b = q[i, k, 1:]
    w = d[i, j] / (d[i, j] - d[i, k])
    lines = (a + (b - a) * w[:, None]).reshape(-1, 2, 2)
    return lines[(lines[:, 0] != lines[:, 1]).any(1)]


def ply(name, z):
    p, t = z["p"], z["t"]
    g = np.clip(np.rint((z["ct"] - 30.0) * 255 / 152), 0, 255).astype("u1")
    if not np.isfinite(z["ct"]).all():
        raise ValueError("Missing vertex CT")
    header = f"""ply
format binary_little_endian 1.0
comment PHerc1447 global xyz in native CT voxels, 8.64 um per voxel
element vertex {len(p)}
property double x
property double y
property double z
property uchar red
property uchar green
property uchar blue
element face {len(t)}
property list uchar int vertex_indices
end_header
"""
    v = np.empty(len(p), dtype=[("p", "<f8", (3,)), ("color", "u1", (3,))])
    v["p"] = p
    v["color"] = g[:, None]
    f = np.empty(len(t), dtype=[("size", "u1"), ("t", "<i4", (3,))])
    f["size"] = 3
    f["t"] = t
    with name.open("wb") as dst:
        dst.write(header.encode())
        v.tofile(dst)
        f.tofile(dst)


def export(scan, root):
    xmin = int(CENTER[0] - HALF[0])
    xmax = int(CENTER[0] + HALF[0])
    _, y, z = CENTER - scan.co
    pts = np.load(root / "unresolved.npz")["xyz"]
    xs = np.rint(pts[:, 0]).astype(int)
    rows = []
    for x in range(xmin, xmax + 1):
        im = scan.ct[z - 41 : z + 42, y - 41 : y + 42, x - scan.co[0]]
        if im.dtype != np.uint8 or im.shape != (83, 83):
            raise ValueError("Unexpected scan")
        row = [encode(im), encode((pts[xs == x, 1:] - CENTER[1:]).astype("<f4"))]
        rows.append(row)
    for prefix, tag in [("E23", "E23"), ("joint", "E24")]:
        for n in (90, 91):
            with np.load(root / f"{prefix}{n}.npz") as data:
                ply(root / f"{tag}-{n}.ply", data)
                q = data["p"][data["t"]]
            lo = q[:, :, 0].min(1)
            hi = q[:, :, 0].max(1)
            for x, row in enumerate(rows, xmin):
                lines = intersections(q[(lo < x) & (hi >= x)], x) - CENTER[1:]
                row.append(encode(lines.astype("<f4")))
    template = Path(__file__).with_name("viewer.html").read_text()
    (root / "PHerc1447-E24.html").write_text(
        template.replace("/*DATA*/null", json.dumps(rows, separators=(",", ":")))
    )


if __name__ == "__main__":
    export(Scan(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[3]))
