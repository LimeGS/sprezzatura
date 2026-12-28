"""Prepare local CT patches centered near the shared plane. Mask nonunique projected positions."""

import numpy as np

from campaign import block, digest, require, save
from overlap import mapping, root

for g in ("AB", "CD"):
    for n in (90, 91):
        tag = g + str(n)
        path = root / ("joint" + g) / block((168, 8, 5)) / f"turn_-0{n}"
        out = root / "fibres" / tag
        out.mkdir(exist_ok=True)
        xyz = np.load(path / "sheet/xyz.npy") / 8.64
        mask = np.load(path / "sheet/mask.npy").astype(bool)
        ct = np.load(path / "ct0.npy")
        own = np.load(path / "owned.npy")
        span, px, *_ = mapping(path)
        unique = np.bincount(px, minlength=mask.size).reshape(mask.shape) == 1
        sel = (np.abs(xyz[:-1, :-1, 0] - 3072) < 1) & own
        y, x = np.nonzero(sel)
        require(len(y) > 0, "seam")
        corner = np.maximum(
            0,
            np.minimum(
                np.array(ct.shape) - 512,
                np.rint(np.median([y, x], axis=1)).astype(int) - 256,
            ),
        )
        s = tuple(slice(i, i + 512) for i in corner)
        valid = mask & unique
        cropped = np.where(valid[s], np.rint(ct[s]).clip(0, 255), 0).astype("u1")
        np.savez_compressed(
            out / "input.npz",
            image=cropped,
            xyz_vox=xyz[s],
            mask=valid[s],
            owned=own[s],
        )
        details = {
            "offset_yx": corner.tolist(),
            "shape": list(cropped.shape),
            "nonzero": int((cropped > 0).sum()),
            "ambiguous": int((mask[s] & ~unique[s]).sum()),
            "ct_sha256": digest(path / "ct0.npy"),
            "input_sha256": digest(out / "input.npz"),
        }
        print(tag, details, flush=True)
        save(out / "crop.json", details)
