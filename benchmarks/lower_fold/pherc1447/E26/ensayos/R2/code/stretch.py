"""Independent forward SVD and area-weighted quantiles on identical owned triangles."""

import numpy as np


def describe(errors, area):
    order = np.argsort(errors)
    total = np.cumsum(area[order])
    q = np.array([0.5, 0.95, 0.99, 1.0])
    by_area = errors[order[np.searchsorted(total, total[-1] * q)]]
    return {
        "quantiles": q.tolist(),
        "face": np.quantile(errors, q).tolist(),
        "area": by_area.tolist(),
        "area_rms": float(np.sqrt(np.average(errors**2, weights=area))),
    }


def distributions(folder, audit):
    from charts import Atlas

    atlas = Atlas(folder / "atlas.npz")
    xyz = np.load(folder / "sheet/xyz.npy", mmap_mode="r").reshape(-1, 3)
    areas = []
    errors = [[], []]
    for i in range(len(atlas.segments)):
        idx, t, uv, _ = atlas.chart(i)
        x = xyz[idx].astype(float)[t]
        src = np.column_stack((idx % atlas.shape[1], idx // atlas.shape[1])) * 8.64
        a = x[:, 1] - x[:, 0]
        b = x[:, 2] - x[:, 0]
        size = np.linalg.norm(a, axis=1)
        twice = np.linalg.norm(np.cross(a, b), axis=1)
        areas.append(twice / 2)
        basis = np.zeros((len(t), 2, 2))
        basis[:, 0, 0] = size
        basis[:, 0, 1] = (a * b).sum(1) / size
        basis[:, 1, 1] = twice / size
        inv = np.linalg.inv(basis)
        for bucket, plane in zip(errors, (src, uv)):
            y = plane[t]
            jac = (y[:, 1:] - y[:, :1]).transpose(0, 2, 1) @ inv
            bucket.append(np.abs(np.linalg.svd(jac, compute_uv=False) - 1).max(1))
    area = np.concatenate(areas)
    if len(area) != audit["triangles"] or not np.isclose(
        area.sum(), audit["area_um2"], rtol=1e-7
    ):
        raise ValueError("atlas area mismatch")
    result = {}
    for stage, bucket in zip(("before", "after"), errors):
        s = describe(np.concatenate(bucket), area)
        if not np.isclose(
            s["area_rms"], audit[stage]["area_rms_error"], atol=1e-8, rtol=1e-6
        ):
            raise ValueError("independent SVD mismatch")
        result[stage] = s
    return result
