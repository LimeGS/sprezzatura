"""Continuous triangle-aware seam sampling from a packed atlas and a sparse native CT band."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from reference import bilinear, require, sha

STRIDE = np.array([1, 1 << 16, 1 << 32], dtype="i8")


def keys(xyz):
    require(
        (xyz >= 0).all() and (xyz < 65536).all(),
        "voxel address outside packed key range",
    )
    return xyz.astype("i8") @ STRIDE


def interpolate(xyz, addresses, values):
    """Trilinear interpolation using native XYZ voxels, with no nearest fallback."""
    base = np.floor(xyz).astype("i8")
    d = xyz - base
    k = keys(base)
    out = np.zeros(len(base))
    for i in range(8):
        corner = np.array([i & 1, (i >> 1) & 1, (i >> 2) & 1])
        code = k + (corner @ STRIDE)
        j = np.searchsorted(addresses, code)
        require(
            (j < len(addresses)).all() and np.array_equal(code, addresses[j]),
            "incomplete CT band",
        )
        out += np.where(corner, d, 1.0 - d).prod(1) * values[j]
    return out


def smooth(x):
    return x * x * (3.0 - 2.0 * x)


class SeamSampler:
    """Coordinates use PNG pixel centres and CT voxel units. All IDs are zero-based."""

    def __init__(self, mesh, image, patch):
        self.mesh = mesh
        self.image = image
        self.patch = patch

    @classmethod
    def open(cls, folder, patch):
        folder = Path(folder)
        require(
            sha(Path(patch))
            == json.loads(Path(patch).with_suffix(".json").read_text())["sha256"],
            "sampling patch hash",
        )
        with np.load(patch) as src:
            z = dict(src)
        require(
            sha(folder / "mesh.npz") == str(z["mesh_sha256"])
            and sha(folder / "CT0.png") == str(z["png_sha256"]),
            "atlas hash",
        )
        with np.load(folder / "mesh.npz") as src:
            m = dict(src)
        return cls(m, np.asarray(Image.open(folder / "CT0.png")), z)

    def _sample(self, ids, bary):
        require(
            ids.dtype.kind in "iu"
            and ((ids >= 0) & (ids < len(self.mesh["tri"]))).all(),
            "invalid face",
        )
        require(
            bary.shape == ids.shape + (3,)
            and (bary >= -1e-10).all()
            and (np.abs(bary.sum(-1) - 1.0) <= 1e-10).all(),
            "outside triangle",
        )
        w = np.clip(bary.reshape(-1, 3), 0, 1)
        w = w / w.sum(1)[:, None]
        f = ids.ravel()
        t = self.mesh["tri"][f]
        xyz = np.sum(self.mesh["xyz_vox"][t] * w[:, :, None], axis=1)
        xy = np.sum(self.mesh["uv_px"][f] * w[:, :, None], axis=1)
        gray, alpha = bilinear(self.image, xy)
        mark = self.patch["mark"][t]
        linear = np.sum(w * mark, axis=1)
        factor = smooth(np.clip(linear, 0.0, 1.0))
        factor[mark.all(1)] = 1.0
        active = factor > 0
        fresh = np.zeros(len(f))
        fresh[active] = interpolate(
            xyz[active], self.patch["addresses"], self.patch["intensity"]
        )
        # Premultiplied bilinear contribution, smoothly suppressed toward the CT band.
        mix = (1 - factor) * np.clip((alpha - 1e-6) / (1.0 - 1e-6), 0, 1)
        den = mix + factor
        raw = mix * np.nan_to_num(gray) + factor * fresh
        samples = np.divide(raw, den, out=np.full(len(den), np.nan), where=den > 0)
        fraction = np.divide(factor, den, out=np.full(len(den), np.nan), where=den > 0)
        return {
            "value": samples.reshape(ids.shape),
            "xyz_vox": xyz.reshape(ids.shape + (3,)),
            "uv_px": xy.reshape(ids.shape + (2,)),
            "png_gray": gray.reshape(ids.shape),
            "png_alpha": alpha.reshape(ids.shape),
            "ct_fraction": fraction.reshape(ids.shape),
        }

    def face(self, indices, barycentric):
        """Use exported triangle indices and weights aligned with its original corner order."""
        return self._sample(np.asarray(indices), np.asarray(barycentric, float))

    def uv(self, indices, xy):
        """A UV address requires a face ID, so proximity cannot join unrelated surfaces."""
        ids = np.asarray(indices)
        require(
            ids.dtype.kind in "iu"
            and ((ids >= 0) & (ids < len(self.mesh["tri"]))).all(),
            "invalid face",
        )
        q = np.asarray(xy, float)
        require(q.shape == ids.shape + (2,), "UV dimensions")
        tri = self.mesh["uv_px"][ids]
        xy0 = tri[..., 0, :]
        basis = np.swapaxes(tri[..., 1:, :] - xy0[..., None, :], -1, -2)
        uv = np.linalg.solve(basis, (q - xy0)[..., None])[..., 0]
        w = np.concatenate((1.0 - uv.sum(-1, keepdims=True), uv), axis=-1)
        return self._sample(ids, w)

    def edge(self, pair, side, t, inward=0.0):
        """Parameter t runs along side 0 for both sides. Inward is the opposite corner weight."""
        i, s, u, h = np.broadcast_arrays(
            np.asarray(pair),
            np.asarray(side),
            np.asarray(t, float),
            np.asarray(inward, float),
        )
        pairs = self.patch["face"]
        require(i.dtype.kind in "iu" and ((i >= 0) & (i < len(pairs))).all(), "pair ID")
        require(s.dtype.kind in "iu" and ((s == 0) | (s == 1)).all(), "side")
        require(((u >= 0) & (u <= 1) & (h >= 0) & (h <= 1)).all(), "edge coordinates")
        b = np.stack(((1 - u) * (1 - h), u * (1 - h), h), axis=-1)
        weights = np.empty_like(b)
        np.put_along_axis(weights, self.patch["corners"][i, s], b, axis=-1)
        return self._sample(pairs[i, s], weights)

    def cut(self, kind, pair, side, t, inward=0.0):
        """Use the chart or original OBJ seam table of the extended patch."""
        require(kind in ("chart", "original"), "cut table")
        entries = self.patch[kind + "_halfedge_ids"]
        i, s, u, h = np.broadcast_arrays(
            np.asarray(pair),
            np.asarray(side),
            np.asarray(t, float),
            np.asarray(inward, float),
        )
        require(
            i.dtype.kind in "iu" and ((i >= 0) & (i < len(entries))).all(), "pair ID"
        )
        require(s.dtype.kind in "iu" and ((s == 0) | (s == 1)).all(), "side")
        require(((u >= 0) & (u <= 1) & (h >= 0) & (h <= 1)).all(), "edge coordinates")
        e = entries[i, s]
        b = np.stack(((1 - u) * (1 - h), u * (1 - h), h), axis=-1)
        weights = np.empty_like(b)
        order = (
            (e % 3)[..., None] + np.stack((s, 1 - s, np.full_like(s, 2)), axis=-1)
        ) % 3
        np.put_along_axis(weights, order, b, axis=-1)
        return self._sample(e // 3, weights)
