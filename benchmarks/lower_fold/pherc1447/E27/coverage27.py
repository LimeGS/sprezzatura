"""Distinguish missing faces from missed pixel centres under reparameterization."""

import numpy as np

from local27 import BASE, digest, read, require, save
from render27 import grid
from topology import collisions


def hits(uv):
    ok = np.zeros(len(uv), dtype=bool)
    for start in range(0, len(uv), 80000):
        idx = grid(uv[start : start + 80000])[1]
        ok[start + idx] = True
    return ok


def run(key):
    src = BASE / "ensemble" / key
    source = digest(src / "mesh.npz")
    require(source == read(src / "report.json")["outputs"]["mesh.npz"], "source")
    z = np.load(src / "mesh.npz")
    baseline = hits(z["uv_px"])
    x = z["xyz_vox"][z["tri"]]
    area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) * (
        0.5 * 8.64**2 / 1e6
    )
    center = x.mean(1)
    core = ((center >= [2560, 4576, 21504]) & (center < [3584, 5600, 21760])).all(1)

    def stats(mask):
        return {
            "count": int(mask.sum()),
            "mm2": float(area[mask].sum()),
            "core_mm2": float(area[mask & core].sum()),
        }

    result = {
        "total": stats(np.ones(len(x), bool)),
        "baseline_missed": stats(~baseline),
    }
    require((~baseline).sum() == read(src / "report.json")["missed"], "baseline count")
    for sub in ("intrinsic", "parches", "parches/weighted"):
        root = BASE / sub / key
        require((root / "metric.npz").is_file(), f"missing {sub}/{key} metric")
        report = read(root / "report.json")
        require(report["source_sha256"] == source, f"{sub}/{key} source mismatch")
        require(
            digest(root / "metric.npz") == report["outputs"]["metric.npz"], "metric"
        )
        plane = np.load(root / "metric.npz")["uv_px"]
        require(plane.shape == (len(x), 3, 2) and len(collisions(plane)) == 0, "plane")
        valid = hits(plane)
        require(
            (~valid).sum() == report.get("missed", report.get("unsampled_faces")),
            "pixels",
        )
        result[sub] = {
            "missed": stats(~valid),
            "lost_last": stats(baseline & ~valid),
            "gained_first": stats(~baseline & valid),
        }
    print(key, result, flush=True)
    return result


if __name__ == "__main__":
    save(BASE / "sampling-area.json", {k: run(k) for k in ("AB90", "AB91")})
