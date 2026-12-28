"""Sample native CT on both sides of the actual seam. Quantify local geometric drift."""

import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np

from baseline import R, read, require, save, tiles
from fusion import inside
from validate import replay, summary


def intensity(query, receipts):
    # Each raw 128³ native CT chunk has its SHA-256 envelope from R2.
    q = query.reshape(-1, 3)[:, ::-1]
    base = np.floor(q).astype(int)
    w = q - base
    corners = np.array(list(itertools.product((0, 1), repeat=3)))
    index = base[:, None] + corners
    weights = np.prod(np.where(corners[None], w[:, None], 1 - w[:, None]), axis=2)
    coord, ids = np.unique(index.reshape(-1, 3) // 128, axis=0, return_inverse=True)
    ids = ids.ravel()
    result = np.zeros(len(ids))
    local = index.reshape(-1, 3) % 128
    folder = R / "run/cache/698c5b1a32434e07d31ded3a70ec3e6a"
    digests = {}
    for i, key in enumerate(coord):
        block = "_".join(map(str, key))
        hashes = {d[block] for d in receipts if block in d}
        require(len(hashes) == 1, "CT receipts disagree")
        sha = hashes.pop()
        digests[block] = sha
        if sha == "sparse-fill":
            continue
        raw = (folder / (block + ".bin")).read_bytes()
        require(sha == raw[:32].hex() == hashlib.sha256(raw[32:]).hexdigest(), block)
        vol = np.frombuffer(raw, dtype=np.uint8, offset=32).reshape(128, 128, 128)
        j = ids == i
        result[j] = vol[tuple(local[j].T)]
    return (result.reshape(-1, 8) * weights).sum(1).reshape(query.shape[:-1]), digests


def measure(xyz, uv):
    a = xyz[:, 1] - xyz[:, 0]
    b = xyz[:, 2] - xyz[:, 0]
    n = np.cross(a, b)
    twice = np.linalg.norm(n, axis=1)
    n = n / twice[:, None]
    size = np.linalg.norm(a, axis=1)
    basis = np.zeros((len(a), 2, 2))
    basis[:, 0, 0] = size
    basis[:, 0, 1] = (a * b).sum(1) / size
    basis[:, 1, 1] = twice / size
    jac = (uv[:, 1:] - uv[:, :1]).transpose(0, 2, 1) @ np.linalg.inv(basis)
    errors = np.abs(np.linalg.svd(jac, compute_uv=False) - 1).max(1)
    return n, twice, errors


def audit(tag):
    data = tiles(tag[:2], int(tag[2:]))
    _, z, p0, p, _, _, _ = replay(data, tag)
    e = z["twin_edges"]
    ok = inside(p[e[:, 0]].mean(1))
    e = e[ok]
    tile = z["twin_tiles"][ok]
    face = z["twin_faces"][ok]
    tri = np.empty((len(e), 2, 3), "i4")
    tex = []
    receipts = []
    for i, q in enumerate(data):
        idx = tile == i
        tri[idx] = q.t[face[idx]] + z["starts"][i]
        receipts.append(read(q.path.parent / "done.json")["ct_sources"])
        if not len(q.p):
            continue
        rows = (q.path / "sheet/mesh.obj").read_text().splitlines()
        uv = np.array(
            [row.split()[1:3] for row in rows if row.startswith("vt ")], float
        )
        require(len(uv) == len(q.p), "UV")
        require(
            all(
                a.split("/")[0] == a.split("/")[1]
                for row in rows
                if row.startswith("f ")
                for a in row.split()[1:]
            ),
            "source corners",
        )
        tex.append(uv / 8.64)
    uv = np.vstack(tex)
    tri = tri.reshape(-1, 3)
    unique = np.unique(tri, axis=0, return_index=True)[1]
    report = {"pairs": len(e), "unique_faces": len(unique)}
    for token, points in (("before", p0), ("after", p)):
        n, area, errors = measure(points[tri], uv[tri])
        angle = np.degrees(np.arccos(np.clip((n[::2] * n[1::2]).sum(1), -1, 1)))
        report[token] = {
            "seam_normal_deg": summary(angle),
            "normal_above_90": int((angle > 90).sum()),
            "stretch_rms": float(
                np.sqrt(np.average(errors[unique] ** 2, weights=area[unique]))
            ),
            "unique_face_area_um2": float(area[unique].sum() * 8.64**2 / 2),
        }
    # Compare both endpoints and midpoint, paired in corresponding order.
    index = np.stack((e[:, 0], e[:, 1, ::-1]), axis=1)
    xyz = np.stack([p0[index], p[index]])
    xyz = np.concatenate([xyz, xyz.mean(axis=-2, keepdims=True)], axis=-2)
    raw, sha = intensity(xyz, receipts)
    prior = np.abs(raw[0, :, 0] - raw[0, :, 1])
    post = np.abs(raw[1, :, 0] - raw[1, :, 1])
    require(not post.any(), "CT seam gap")
    report["ct"] = {
        "chunks": len(sha),
        "samples_per_side": prior.size,
        "gap_before": summary(prior.ravel()),
        "gap_after": summary(post.ravel()),
        "same_side_delta": summary(np.abs(raw[1] - raw[0]).ravel()),
    }
    save(Path(f"continuity-{tag}.json"), report)
    save(Path(f"ct-inputs-{tag}.json"), sha)
    np.savez_compressed(
        f"curves-{tag}.npz",
        original=xyz[0, :, :, :2],
        aligned=xyz[1, :, :, :2],
        tile=tile,
        ct_before=raw[0],
        ct_after=raw[1],
    )
    print(tag, report, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        audit(tag)
