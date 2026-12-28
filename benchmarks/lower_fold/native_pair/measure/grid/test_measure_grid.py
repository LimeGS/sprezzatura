"""Direct dense checks against independent SVD and exact weighted order."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from measure_grid import evaluate


def direct(xyz, uv, mask):
    y, x = np.where(mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:])
    i = y * mask.shape[1] + x
    j = i + mask.shape[1]
    face = np.r_[np.c_[i, i + 1, j], np.c_[j + 1, j, i + 1]]
    a = xyz.reshape(-1, 3)[face].astype(float)
    b = uv.reshape(-1, 2)[face]
    s = (a[:, 1:] - a[:, :1]).transpose(0, 2, 1)
    t = (b[:, 1:] - b[:, :1]).transpose(0, 2, 1)
    jac = t @ np.linalg.pinv(s)
    area = np.linalg.norm(np.cross(s[:, :, 0], s[:, :, 1]), axis=1) / 2
    err = abs(np.linalg.svd(jac, compute_uv=False) - 1).max(1)
    idx = np.argsort(err)
    cum = np.cumsum(area[idx])
    q = [0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 0.9999]
    quant = err[idx[np.searchsorted(cum, np.array(q) * cum[-1])]]
    return np.unique(face).size, area, err, quant


class GridChecks(unittest.TestCase):
    def test_exact_weighted(self):
        rng = np.random.default_rng(1234)
        y, x = np.indices((30, 43))
        mask = rng.random(y.shape) > 0.14
        xyz = (
            np.stack((x, y, 0 * x), axis=-1) + rng.normal(size=y.shape + (3,)) * 0.18
        ).astype("f4")
        base = np.stack((x, y), axis=-1).astype(float)
        uv = base + rng.normal(size=y.shape + (2,)) * 0.3
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            np.save(root / "mask.npy", mask)
            np.save(root / "uv.npy", uv)
            for current, path in [(base, None), (uv, root / "uv.npy")]:
                np.save(
                    root / "pts.npy",
                    xyz if path else np.ascontiguousarray(xyz.transpose(2, 0, 1)),
                )
                result = evaluate(root, uv_path=path, side=7)
                count, area, error, q = direct(xyz, current, mask)
                self.assertEqual(count, result["face_vertices"])
                self.assertEqual(len(area), result["triangles"])
                self.assertAlmostEqual(sum(area), result["area_voxel2"])
                self.assertAlmostEqual(max(error), result["max_error"])
                self.assertAlmostEqual(
                    np.average(error**2, weights=area) ** 0.5, result["area_rms_error"]
                )
                np.testing.assert_allclose(
                    list(result["weighted_quantiles"].values()), q, rtol=2e-12
                )
                np.testing.assert_allclose(
                    list(result["area_fraction_above"].values()),
                    [
                        area[error > v].sum() / area.sum()
                        for v in (0.01, 0.05, 0.1, 0.2)
                    ],
                )

    def test_equal_quantile_and_patch(self):
        y, x = np.indices((17, 9))
        xyz = np.stack((x, y, 0 * x), axis=-1).astype("f4")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            np.save(root / "pts.npy", xyz)
            np.save(root / "mask.npy", np.ones_like(y, dtype="u1"))
            np.savez(
                root / "patch.npz",
                row=np.array([8]),
                col=np.array([4]),
                new_xyz=np.array([[4, 8, 1]]),
            )
            identity = evaluate(root, side=8)
            self.assertEqual(identity["max_error"], 0.0)
            self.assertEqual(identity["weighted_quantiles"]["p99"], 0.0)
            moved = evaluate(root, patch=root / "patch.npz", side=8)
            self.assertGreater(moved["max_error"], 0.0)
            self.assertEqual(moved["triangles_above"]["1%"], 6)
