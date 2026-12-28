"""Finite predeclared depth probe on control A, with fixed released thresholds."""

import numpy as np

from campaign import block, read, require
from edge import CT, CTStore, npy_hash, sample
from overlap import mapping, root


def main():
    ct = CTStore(CT, root / "run/cache", sparse=True)
    for group in ("control", "seam"):
        key = block((100, 5, 4)) if group == "control" else block((168, 8, 5))
        base = (
            root / "run/pilot" / key / "AB" / key
            if group == "control"
            else root / "jointAB" / key
        )
        rec = read(base / "done.json")
        co = np.array(rec["ct_lo_zyx"])
        vol = ct.read(co, rec["ct_hi_zyx"])
        require(npy_hash(vol) == rec["ct_sha256"], "CT hash")
        for n in (90, 91):
            path = base / f"turn_-0{n}"
            if group == "seam":
                crop = root / "fibres" / ("AB" + str(n))
                a, b = read(crop / "crop.json")["offset_yx"]
                region = (slice(a, a + 512), slice(b, b + 512))
                mask = np.load(crop / "input.npz")["mask"]
                own = np.load(crop / "input.npz")["owned"]
            else:
                region = (slice(None), slice(None))
                mask = np.load(path / "sheet/mask.npy").astype(bool)
                px = mapping(path)[1]
                mask &= np.bincount(px, minlength=mask.size).reshape(mask.shape) == 1
                own = np.load(path / "owned.npy")
            xyz = np.load(path / "sheet/xyz.npy")[region] / 8.64
            normal = np.load(path / "sheet/normals.npy")[region]
            for depth in (-4, -2, 0, 2, 4):
                out = root / "fibres" / f"{group}-{n}-{depth:+d}"
                out.mkdir(exist_ok=True)
                pos = xyz + depth * normal
                relative = (
                    ((xyz[mask] * 8.64 - co[::-1] * 8.64) / 8.64 + depth * normal[mask])
                    .astype("f4")
                    .astype("f8")
                )
                raw = sample(vol, relative)
                require(np.isfinite(raw).all(), "out of CT")
                if depth == 0:
                    require(
                        np.max(np.abs(raw - np.load(path / "ct0.npy")[region][mask]))
                        < 0.001,
                        "CT0",
                    )
                image = np.zeros(mask.shape, "u1")
                image[mask] = np.rint(raw).clip(0, 255)
                np.savez_compressed(
                    out / "input.npz", image=image, mask=mask, owned=own, xyz_vox=pos
                )
                print(out.name, flush=True)


if __name__ == "__main__":
    main()
