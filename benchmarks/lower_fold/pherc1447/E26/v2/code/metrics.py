"""Paired pilot measurements. Treat seams as diagnostics, never as a join."""

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from atlas_preview import preview
from campaign import KIT, PILOT, ROOT, block, read, require, save
from stretch import distributions

sys.path.insert(0, str(KIT / "tools"))
from audit_crossings import compile_kernel, intersect
from check_roi import mesh
from distance import closest
from experiment24 import roi


def geom(p, t):
    a, b, c = p[t].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    require(np.all(size > 0), "degenerate triangles")
    return (a + b + c) / 3, size * 0.5, normal / size[:, None]


def retention(base, other):
    if base is None:
        return None
    center, area, _ = geom(*base)
    if other is None:
        total = float(area.sum() * 8.64**2)
        return {
            "area_um2": total,
            "lost_um2": total,
            "within_2vox": 0.0,
            "p95_vox": None,
        }
    d, _ = closest(*other, center)
    dv, _ = closest(*other, base[0])
    return {
        "vertices_within_2vox": float((dv <= 2).mean()),
        "area_um2": float(area.sum() * 8.64**2),
        "lost_um2": float(area[d > 2].sum() * 8.64**2),
        "within_2vox": float(area[d <= 2].sum() / area.sum()),
        "p95_vox": float(np.percentile(d, 95)),
    }


def bending(p, t):
    _, _, n = geom(p, t)
    edge = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    order = np.lexsort(edge.T)
    i = np.flatnonzero((edge[order][1:] == edge[order][:-1]).all(1))
    dots = (n[order[i] // 3] * n[order[i + 1] // 3]).sum(1)
    return (
        float(np.percentile(np.degrees(np.arccos(np.clip(dots, -1, 1))), 95))
        if i.size
        else None
    )


def seam(a, b, axis, plane):
    def directed(src, dst):
        q = src[np.abs(src[:, axis] - plane) <= 1.5]
        if not len(q):
            return {"n": 0}
        d = cKDTree(dst).query(q)[0]
        return {
            "n": len(q),
            "over2": int((d > 2).sum()),
            "p95": float(np.percentile(d, 95)),
        }

    return [directed(a, b), directed(b, a)]


def texture(gray, owned):
    # Exploratory orientation in complete 64 px tiles. Exclude unowned regions.
    from scipy.ndimage import gaussian_filter

    gy, gx = np.gradient(gaussian_filter(gray.astype(float), 1.0))
    angles = []
    for y in range(0, owned.shape[0] - 63, 64):
        for x in range(0, owned.shape[1] - 63, 64):
            s = np.s_[y + 4 : y + 60, x + 4 : x + 60]
            if not owned[y : y + 64, x : x + 64].all():
                continue
            v = gx[s] + 1j * gy[s]
            strength = float(np.sum(abs(v) ** 2))
            z = (v**2).sum()
            if strength > 0 and abs(z) / strength >= 0.15:
                angles.append(abs((np.angle(z, deg=True) / 2 + 45) % 90 - 45))
    return {
        "tiles": len(angles),
        "median_deg": float(np.median(angles)) if angles else None,
    }


def measure(root, coords, lib):
    results = {}
    for coord in coords:
        base = root / "pilot" / block(coord)
        require(read(base / "paired.json")["blocks"] == 1, base)
        row = results[block(coord)] = {}
        grids = {}
        for group in ("AB", "CD"):
            folder = base / group / block(coord)
            data = read(folder / "done.json")
            for n in (90, 91):
                item = data["levels"][str(-n)]
                r = row[group + str(n)] = {"status": item["status"]}
                if item["status"] != "atlas":
                    for axis in range(3):
                        neighbor = list(coord)
                        neighbor[axis] += 1
                        if tuple(neighbor) in coords:
                            name = block(neighbor)
                            status = read(
                                root / "pilot" / name / group / name / "done.json"
                            )["levels"][str(-n)]["status"]
                            r[name] = {"missing_current": True, "neighbor": status}
                    continue
                p, t, g = mesh(folder, n)
                t = np.ascontiguousarray(t)
                grids[group, n] = (p, t)
                hits, _ = intersect(lib, p, t, p, t)
                a, b = hits[hits[:, 0] < hits[:, 1]].T
                r.update(
                    self_crossings=int(
                        (~(t[a, :, None] == t[b, None, :]).any((1, 2))).sum()
                    ),
                    p95_dihedral_deg=bending(p, t),
                    ct_check=item["ct_check"],
                    ct80_fraction=float((g >= 80).mean()),
                    normal_disagreements=item["normals_disagree_with_halo"],
                    orphans=item["orphan_vertices_with_halo"],
                    boundary=item["boundary"],
                    charts=item["audit"]["charts"],
                    cuts_um=item["audit"]["cut_length_um"],
                    arms={
                        arm: item["audit"][stage]
                        for arm, stage in zip(group, ("before", "after"))
                    },
                )
                directory = folder / f"turn_{-n:04d}"
                r["stretch"] = distributions(directory, item["audit"])
                r["preview"] = preview(
                    directory / "atlas.npz", base / f"{group[1]}{n}-strips.png"
                )
                gray = np.load(directory / "ct0.npy")
                owned = np.load(directory / "owned.npy").astype(bool)
                r["texture_grid_only"] = texture(gray, owned)
                valid = np.load(directory / "sheet/mask.npy").astype(bool)
                Image.fromarray(
                    np.where(valid, np.rint(gray).clip(0, 255), 0).astype("u1")
                ).save(base / f"{group}{n}.png")
                for axis in range(3):
                    neighbor = list(coord)
                    neighbor[axis] += 1
                    if tuple(neighbor) not in coords:
                        continue
                    name = block(neighbor)
                    path = root / "pilot" / name / group / name
                    levels = read(path / "done.json")["levels"]
                    if levels[str(n - 181)]["status"] == "atlas":
                        q, f = mesh(path, 181 - n)[:2]
                        r[name + "_other_turn"] = len(
                            intersect(lib, p, t, q, np.ascontiguousarray(f))[0]
                        )
                    if levels[str(-n)]["status"] == "atlas":
                        plane = data["core_stop_zyx"][axis] * 2 + [0, 480, 0][axis]
                        q, f = mesh(path, n)[:2]
                        r[name] = {
                            "seam": seam(p, q, 2 - axis, plane),
                            "same_level_crossings": len(
                                intersect(lib, p, t, q, np.ascontiguousarray(f))[0]
                            ),
                        }
                    else:
                        r[name] = {
                            "missing_neighbor": True,
                            "status": levels[str(-n)]["status"],
                        }
            if all((group, n) in grids for n in (90, 91)):
                row[group + "_crossings"] = len(
                    intersect(lib, *grids[group, 90], *grids[group, 91])[0]
                )
        for n in (90, 91):
            if ("AB", n) in grids or ("CD", n) in grids:
                a, b = grids.get(("AB", n)), grids.get(("CD", n))
                row[str(n)] = [retention(a, b), retention(b, a)]
        save(base / "geometry.json", row)
    return results


def references(root):
    results = {}
    pooled = {}
    for n in (90, 91):
        combined = []
        for group in ("AB", "CD"):
            meshes = []
            for coord in sorted(PILOT):
                if coord[0] == 100:
                    continue
                folder = root / "pilot" / block(coord) / group / block(coord)
                if read(folder / "done.json")["levels"][str(-n)]["status"] == "atlas":
                    meshes.append(mesh(folder, n)[:2])
            require(meshes, "missing D surface")
            points = np.vstack([v for v, t in meshes])
            offset = np.cumsum([0] + [len(v) for v, t in meshes])
            tris = np.vstack([t + offset[i] for i, (v, t) in enumerate(meshes)])
            combined.append((points, tris))
            for tag in ("raw", "E23", "smooth", "joint"):
                old = np.load(ROOT / f"refs/{tag}{n}.npz")
                p = old["p"]
                q = p[roi(p) & (old["ct"] >= 80)]
                require(len(q) > 0, tag)
                d, _ = closest(points, tris, q)
                results[f"{group}-{tag}-{n}"] = {
                    "anchors": len(q),
                    "lost": int((d > 2).sum()),
                    "p95_vox": float(np.percentile(d, 95)),
                }
        pooled[str(n)] = [retention(*combined), retention(*reversed(combined))]
    save(root / "pooled.json", pooled)
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        save(
            root / "metrics.json",
            measure(root, sorted(PILOT), compile_kernel(Path(tmp))),
        )
    save(root / "references.json", references(root))
