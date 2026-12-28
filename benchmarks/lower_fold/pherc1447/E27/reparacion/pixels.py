"""Measure native, unrounded CT0 changes on all samples of changed source faces."""

import numpy as np
from campaign import read, require, save
from edge import npy_hash, sample
from local27 import inputs, parent
from render27 import grid
from topology import load_obj

from assembled27 import BASE, S


def summary():
    data = dict(np.load(BASE / "base90.npz"))
    patch = dict(np.load(BASE / "patch90.npz"))
    sensitivity = dict(np.load(BASE / "margin-0.002.npz"))
    orig, tri, uv = data["p"], data["f"], data["uv"]
    stitch = dict(np.load(S / "stitch-AB90.npz"))
    metadata = read(S / "stitch-AB90.json")
    blk = metadata["blocks"].index("b_0169_0009_0005")
    count = stitch["starts"][blk : blk + 2]
    keep = np.flatnonzero(stitch["keep"])
    require(np.array_equal(patch["indices"], sensitivity["indices"]), "same vertices")
    touched = np.flatnonzero(np.isin(tri, patch["indices"]).any(1))
    f = tri[touched]
    require((count[0] <= f).all() and (f < count[1]).all(), "same block")
    selected = keep[touched] - stitch["face_starts"][blk]
    _, source_f, _, tex, _ = load_obj(
        parent((169, 9, 5), "AB") / "turn_-090/sheet/mesh.obj"
    )
    require(
        np.array_equal(source_f[selected] + count[0], f)
        and np.array_equal(tex / 8.64, uv[slice(*count)]),
        "source layout",
    )
    coords, local, weights = grid((tex[f - count[0]] - tex.min(0)) / 8.64)
    meta = read(parent((169, 9, 5), "AB") / "done.json")
    ct = inputs(meta)
    require(npy_hash(ct) == meta["ct_sha256"], "CT")
    origin = np.array(meta["ct_lo_zyx"])[::-1]

    def evaluate(p):
        xyz = (weights[:, :, None] * p[f[local]]).sum(1)
        gray = sample(ct, xyz - origin)
        require(np.isfinite(gray).all(), "valid CT")
        return xyz, gray

    before, gray = evaluate(orig)
    result = {
        "affected_faces": selected.tolist(),
        "affected_samples": len(local),
        "hit_faces": len(np.unique(local)),
        "source_pixels_xy": coords.tolist(),
        "samples_by_source_face": selected[local].tolist(),
        "source_gray": gray.tolist(),
    }
    for label, z in [("primary", patch), ("sensitivity", sensitivity)]:
        moved = orig.copy()
        moved[z["indices"]] = z["xyz_vox"]
        after, candidate = evaluate(moved)
        result[label] = {
            "max_shift_vox": float(
                np.linalg.norm(after - before, axis=1).max(initial=0)
            ),
            "max_gray_delta": float(np.abs(gray - candidate).max(initial=0)),
            "rounded_changes": int((np.rint(gray) != np.rint(candidate)).sum()),
            "gray": candidate.tolist(),
        }
    save(BASE / "pixels.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    summary()
