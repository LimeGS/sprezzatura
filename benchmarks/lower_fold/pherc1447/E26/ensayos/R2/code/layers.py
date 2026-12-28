"""Source mesh and all native pixel preimages. Never infer connectivity from adjacent pixels."""

import numpy as np
from PIL import Image

from campaign import digest, read, require, save
from edge import CT, CTStore, npy_hash, sample
from overlap import b, mapping, root
from stages import obj


def render(ct, g, n):
    src = root.parent / "merged/pilot" / b / g / b
    d = read(src / "done.json")
    folder = src / f"turn_-0{n}"
    shape = np.load(folder / "sheet/mask.npy").shape
    co = np.array(d["ct_lo_zyx"])
    vol = ct.read(co, d["ct_hi_zyx"])
    require(npy_hash(vol) == d["ct_sha256"], "CT")
    p, t = obj(folder)
    path = folder / "sheet/mesh.obj"
    # Every OBJ corner must use matching XYZ and UV indices.
    with path.open() as lines:
        require(
            all(
                all(c.split("/")[0] == c.split("/")[1] for c in row.split()[1:])
                for row in lines
                if row.startswith("f ")
            ),
            "OBJ indices",
        )
    require(
        digest(path) == d["output_sha256"][f"turn_-0{n}/sheet/mesh.obj"], "OBJ checksum"
    )
    uv = np.array(
        [s.split()[1:3] for s in path.read_text().splitlines() if s.startswith("vt ")],
        float,
    )
    span, px, x, face, first = mapping(folder)
    values = sample(vol, x - co[::-1])
    require(np.isfinite(values).all(), "CT out of bounds")
    # Check independent trilinear samples at 4096 deterministic positions.
    i = np.random.default_rng(1447).choice(len(x), 4096, replace=False)
    v = x[i, ::-1] - co
    base = np.floor(v).astype(int)
    f = v - base
    manual = sum(
        vol[tuple((base + a).T)].astype(float) * np.prod(np.where(a, f, 1 - f), axis=1)
        for a in np.ndindex(2, 2, 2)
    )
    error = float(np.abs(manual - values[i]).max())
    require(error < 1e-6, "sampling")
    counts = np.bincount(px, minlength=span.size)
    order = np.argsort(px, kind="stable")
    offsets = np.r_[0, counts.cumsum()]
    stem = root / f"layers-{g}{n}"
    np.savez_compressed(
        stem.with_suffix(".npz"),
        shape_yx=shape,
        pitch_um=8.64,
        xyz_vox=p,
        uv_um=uv,
        tri=t,
        offsets=offsets,
        source_face=face[order],
        sample_xyz_vox=x[order],
        ct=values[order],
    )
    visible = counts > 0
    preview = np.zeros(span.shape, "u1")
    preview[visible] = np.rint(values[first[visible]]).clip(0, 255)
    Image.fromarray(preview.reshape(shape)).save(stem.with_suffix(".png"))
    later = span > 2
    layer = np.zeros(span.shape, "u1")
    secondary = np.flatnonzero(np.linalg.norm(x - x[first[px]], axis=1) > 2)
    layer[px[secondary]] = np.rint(values[secondary]).clip(0, 255)
    Image.fromarray(
        np.stack([layer, later.astype("u1") * 255], 1).reshape(*shape, 2)
    ).save(str(stem) + "-last.png")
    result = {
        "pitch_um": 8.64,
        "halo": True,
        "faces": len(t),
        "vertices": len(p),
        "hit_faces": len(np.unique(face)),
        "pixels": int(visible.sum()),
        "samples": len(px),
        "max_hits": int(counts.max()),
        "pixels_multivalued_over2": int(later.sum()),
        "ct_max_abs_error": error,
        "source_sha256": digest(path),
        "ct_sha256": d["ct_sha256"],
    }
    save(stem.with_suffix(".json"), result)
    print(g, n, result, flush=True)


if __name__ == "__main__":
    ct = CTStore(CT, root / "run/cache", sparse=True)
    for g in ("CD", "AB"):
        for n in (90, 91):
            render(ct, g, n)
