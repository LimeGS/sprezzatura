"""Read shared field slabs, extract triangles and preserve common border IDs."""

from contextlib import nullcontext
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import time

import numpy as np


from . import geometry_native
from .range_surface import _CorrectedSource
from .spiral_cut import seam_mask
from .surface_mesh import _format_lattice_keys, _prepare_tile, _tile_mesh_packed
from .surface_sources import FieldSource, chunk_cache_floor
from .util import atomic_json, file_sha

from .spiral_cut import centre_xy as _centre

from .spiral_io import _write_deterministic_npz
from .spiral_recipe import VERSION, _canonical


class SpiralSource:
    """Derived source ``s`` on field Z nodes [z0, z1), full XY; see the module docstring."""

    def __init__(self, base, recipe, z0, z1):
        if not 0 <= z0 < z1 <= base.shape[0] or z1 - z0 < 2:
            raise ValueError("invalid spiral slab")
        self.base, self.recipe, self.z0 = base, recipe, z0
        self.shape = (z1 - z0, base.shape[1], base.shape[2])
        self.spacing = base.spacing
        self.origin = base.origin + np.array([0.0, 0.0, z0 * base.spacing[2]])
        self.sheet_step = 1.0
        geometry = dict(base.identity["geometry"])
        geometry.update(
            origin_xyz=[float(v) for v in self.origin],
            shape_zyx=list(self.shape),
            sheet_step=1.0,
        )
        self.identity = dict(base.identity)
        self.identity["geometry"] = geometry
        self.identity["derived"] = dict(
            kind=VERSION,
            z_nodes=[z0, z1],
            recipe_sha256=hashlib.sha256(_canonical(recipe).encode()).hexdigest(),
        )

    def validate(self, hashes=False):
        return self.base.validate(hashes=hashes)

    def validate_region(self, lo, hi):
        return self.base.validate_region(
            [lo[0] + self.z0, lo[1], lo[2]], [hi[0] + self.z0, *hi[1:]]
        )

    def read(self, lo, hi):
        lo2, hi2 = [lo[0] + self.z0, lo[1], lo[2]], [hi[0] + self.z0, hi[1], hi[2]]
        values, valid = self.base.read(lo2, hi2)
        if not valid.any():
            return values, valid
        o, d = self.base.origin, self.base.spacing
        z = o[2] + np.arange(lo2[0], hi2[0])[:, None, None] * d[2]
        y = o[1] + np.arange(lo2[1], hi2[1])[None, :, None] * d[1]
        x = o[0] + np.arange(lo2[2], hi2[2])[None, None, :] * d[0]
        valid &= ~seam_mask(x, y, z, self.recipe["umbilicus"], d)
        if not valid.any():
            return values, valid
        cx, cy = _centre(self.recipe["umbilicus"], z)
        h_val = self.recipe["h"]
        step = self.recipe["sheet_step"]
        with np.errstate(over="ignore", invalid="ignore"):
            s = values / step
            if int(valid.sum()) * 4 < valid.size * 3:
                iz, iy, ix = np.nonzero(valid)
                dy_v = y - cy
                dx_v = x - cx
                th = np.arctan2(dy_v[iz, iy, 0], dx_v[iz, 0, ix])
                np.mod(th, 2 * np.pi, out=th)
                th *= h_val
                th /= 2 * np.pi
                s[iz, iy, ix] -= th
            else:
                th = np.arctan2(y - cy, x - cx)
                np.mod(th, 2 * np.pi, out=th)
                th *= h_val
                th /= 2 * np.pi
                s -= th
        return s, valid


class _CorrectedView(_CorrectedSource):
    """``range_surface._CorrectedSource`` that forwards other attributes (``voxel_um``)."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._source, name)


def _corrected(source, recipe, correction):
    """``source`` reading ``W + sheet_step * c`` when the recipe names a correction.

    The recipe and the object must agree: a recipe with a correction never reads the raw
    field, and a correction never enters a recipe that does not record it.
    """
    expected = recipe.get("correction")
    if expected is None and correction is None:
        return source
    if expected is None or correction is None or correction.sha256 != expected["sha256"]:
        raise ValueError("spiral recipe and field correction disagree")
    return _CorrectedView(source, correction, recipe["sheet_step"])


def _correction_entry(correction):
    """Recipe identity of a correction: its sha256, the formula and the evaluating code."""
    code = getattr(correction, "sha256", None)
    if (
        type(code) is not str
        or len(code) != 64
        or set(code) - set("0123456789abcdef")
        or not callable(getattr(correction, "values", None))
    ):
        raise ValueError("correction requires a sha256 and a values(z, y, x) method")
    here = Path(__file__)
    return dict(
        sha256=code,
        application="s = (W + sheet_step * c(global node index zyx)) / sheet_step "
        "- h * theta / 2pi",
        code={n: file_sha(here.with_name(n)) for n in ("field_correction.py", "range_surface.py")},
    )


def _jobs(recipe, nz):
    k0, k1 = recipe["turns"]
    slab, group = recipe["slab"], recipe["turns_per_job"]
    return [
        (z, min(z + slab + 1, nz), k, min(k + group - 1, k1))
        for z in range(0, nz - 1, slab)
        for k in range(k0, k1 + 1, group)
    ]


def _job_id(job):
    return f"z{job[0]:05d}_k{job[2]:+05d}"


def _rebase_key(key, z0):
    if z0 == 0:
        return key
    kind, rest = key.split(":", 1)
    if kind == "n":
        lz, y, x = rest.split(",")
        return f"n:{int(lz) + z0},{y},{x}"
    if kind == "e":
        axis, coords = rest.split(":", 1)
        lz, y, x = coords.split(",")
        return f"e:{axis}:{int(lz) + z0},{y},{x}"
    if kind == "p":
        lz, y, x = rest.split(",")
        return f"p:{(float.fromhex(lz) + z0).hex()},{y},{x}"
    return key


def _border_vertex_indices(vertices, faces, z_lo_world, z_hi_world, dz):
    """Indices of vertices on open boundary edges or slab Z-planes."""
    n = len(vertices)
    if not n or not len(faces):
        return np.empty(0, np.int32)
    tail = faces.ravel()
    head = np.roll(faces, -1, axis=1).ravel()
    lo, hi = np.minimum(tail, head), np.maximum(tail, head)
    edge_code = lo.astype(np.int64) * np.int64(n) + hi.astype(np.int64)
    order = np.argsort(edge_code)
    sorted_code = edge_code[order]
    same_prev = np.r_[False, sorted_code[1:] == sorted_code[:-1]]
    same_next = np.r_[sorted_code[:-1] == sorted_code[1:], False]
    regular = np.zeros(len(order), bool)
    pairs = np.flatnonzero(~same_prev & same_next)
    if len(pairs):
        two_only = ~same_next[pairs + 1]
        p = pairs[two_only]
        opp = tail[order[p]] != tail[order[p + 1]]
        p = p[opp]
        regular[p] = True
        regular[p + 1] = True
    open_corners = order[~regular]
    is_border = np.zeros(n, bool)
    is_border[tail[open_corners]] = True
    is_border[head[open_corners]] = True
    tol = 1e-7 * max(abs(dz), 1.0)
    is_border |= (np.abs(vertices[:, 2] - z_lo_world) <= tol) | (
        np.abs(vertices[:, 2] - z_hi_world) <= tol
    )
    return np.flatnonzero(is_border).astype(np.int32)


def _border_vertices(vertices, faces, raw_keys, z0, z_lo_world, z_hi_world, dz):
    """Indices and rebased global keys of vertices on open boundary edges or slab Z-planes."""
    idx = _border_vertex_indices(vertices, faces, z_lo_world, z_hi_world, dz)
    if not len(idx):
        return idx, np.empty(0, dtype="U1")
    bkeys = np.array([_rebase_key(raw_keys[int(i)], z0) for i in idx])
    return idx, bkeys


def _extract_slab_direct(source, levels, tile, z0, z_lo_world, z_hi_world, dz):
    """Extract per-level welded 3D meshes and border keys directly in memory without SQLite."""
    source.validate(hashes=False)
    grid = tuple((n - 2) // tile + 1 for n in source.shape)
    acc = [[] for _ in levels]
    shape_arr = np.asarray(source.shape, dtype=np.int64) - 1
    for key in itertools.product(*(range(n) for n in grid)):
        low = np.asarray(key, dtype=np.int64) * tile
        high = np.minimum(low + tile, shape_arr)
        values, valid = source.read(low, high + 1)
        prepared = _prepare_tile(values, valid)
        if prepared[0] is None:
            continue
        minimum, maximum = prepared[1], prepared[2]
        for j, level in enumerate(levels):
            if not (minimum <= level <= maximum):
                continue
            kind, coord, pos, world, faces = _tile_mesh_packed(
                values,
                valid,
                low,
                level,
                source.origin,
                source.spacing,
                prepared=prepared,
            )
            if len(faces):
                acc[j].append((kind, coord, pos, world, faces))
    source.validate()

    for j, level in sorted(enumerate(levels), key=lambda pair: pair[1]):
        chunks = acc[j]
        if not chunks:
            continue
        acc[j] = []
        if len(chunks) == 1:
            kind_all, coord_all, pos_all, world_all, faces_all = chunks[0]
        else:
            kinds, coords, poss, worlds, faces_list = [], [], [], [], []
            offset = 0
            for kd, c, p, w, f in chunks:
                kinds.append(kd)
                coords.append(c)
                poss.append(p)
                worlds.append(w)
                faces_list.append(f + offset)
                offset += len(w)
            kind_all = np.concatenate(kinds)
            coord_all = np.concatenate(coords)
            pos_all = np.concatenate(poss)
            world_all = np.concatenate(worlds)
            faces_all = np.concatenate(faces_list)
        packable = (
            (kind_all < 4) & (coord_all >= 0).all(axis=1) & (coord_all < (1 << 20)).all(axis=1)
        )
        if packable.all():
            packed_keys = (
                (kind_all.astype(np.int64) << 60)
                | (coord_all[:, 0] << 40)
                | (coord_all[:, 1] << 20)
                | coord_all[:, 2]
            )
            _, first_idx, inv = np.unique(packed_keys, return_index=True, return_inverse=True)
            order_verts = np.argsort(first_idx)
            keep_idx = first_idx[order_verts]
            inv_perm = np.empty(len(keep_idx), dtype=np.int32)
            inv_perm[order_verts] = np.arange(len(keep_idx), dtype=np.int32)
            remap = inv_perm[inv]
        elif packable.any():
            p_idx = np.flatnonzero(packable)
            u_idx = np.flatnonzero(~packable)
            p_coord = coord_all[p_idx]
            packed_keys = (
                (kind_all[p_idx].astype(np.int64) << 60)
                | (p_coord[:, 0] << 40)
                | (p_coord[:, 1] << 20)
                | p_coord[:, 2]
            )
            _, p_first, p_inv = np.unique(packed_keys, return_index=True, return_inverse=True)
            p_first_orig = p_idx[p_first]

            u_keys = _format_lattice_keys(kind_all[u_idx], coord_all[u_idx], pos_all[u_idx])
            key_to_uid = {}
            u_first_list = []
            u_inv = np.empty(len(u_idx), dtype=np.int64)
            for loc_i, kstr in enumerate(u_keys):
                uid = key_to_uid.get(kstr)
                if uid is None:
                    uid = len(u_first_list)
                    key_to_uid[kstr] = uid
                    u_first_list.append(int(u_idx[loc_i]))
                u_inv[loc_i] = uid
            u_first_orig = np.asarray(u_first_list, dtype=np.int64)

            all_first = np.concatenate((p_first_orig, u_first_orig))
            order_verts = np.argsort(all_first)
            keep_idx = all_first[order_verts]
            inv_perm = np.empty(len(keep_idx), dtype=np.int32)
            inv_perm[order_verts] = np.arange(len(keep_idx), dtype=np.int32)
            remap = np.empty(len(kind_all), dtype=np.int32)
            remap[p_idx] = inv_perm[p_inv]
            remap[u_idx] = inv_perm[len(p_first_orig) + u_inv]
        else:
            raw_keys = _format_lattice_keys(kind_all, coord_all, pos_all)
            key_to_uid = {}
            keep_idx_list = []
            remap = np.empty(len(raw_keys), dtype=np.int32)
            for i, kstr in enumerate(raw_keys):
                uid = key_to_uid.get(kstr)
                if uid is None:
                    uid = len(keep_idx_list)
                    key_to_uid[kstr] = uid
                    keep_idx_list.append(i)
                remap[i] = uid
            keep_idx = np.asarray(keep_idx_list, dtype=np.int64)
        verts_u = np.ascontiguousarray(world_all[keep_idx], dtype=np.float64)
        if not np.array_equal(world_all, verts_u[remap]):
            raise ValueError("shared lattice vertex coordinates differ")
        kind_u = kind_all[keep_idx]
        coord_u = coord_all[keep_idx]
        pos_u = pos_all[keep_idx]
        triangles = remap[faces_all]
        v0 = verts_u[triangles[:, 0]]
        areas = (
            np.linalg.norm(
                np.cross(verts_u[triangles[:, 1]] - v0, verts_u[triangles[:, 2]] - v0), axis=1
            )
            / 2
        )
        valid_f = (
            (triangles[:, 0] != triangles[:, 1])
            & (triangles[:, 0] != triangles[:, 2])
            & (triangles[:, 1] != triangles[:, 2])
            & (areas > 0)
        )
        triangles = triangles[valid_f]
        areas = areas[valid_f]
        if not np.isfinite(areas).all():
            raise ValueError("mesh area exceeds numerical capacity")
        if not len(triangles):
            continue
        border_idx = _border_vertex_indices(verts_u, triangles, z_lo_world, z_hi_world, dz)
        bkeys_list = _format_lattice_keys(
            kind_u[border_idx], coord_u[border_idx], pos_u[border_idx], z_offset=z0
        )
        border_key = np.array(bkeys_list) if bkeys_list else np.empty(0, dtype="U1")
        yield float(level), verts_u, triangles.astype(np.int32, copy=False), border_idx, border_key


def _read_store(path, z0, z_lo_world, z_hi_world, dz):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        for level, value in db.execute("SELECT id,value FROM levels ORDER BY value").fetchall():
            rows = db.execute(
                "SELECT id,key,x,y,z FROM vertices WHERE level=? ORDER BY id", (level,)
            ).fetchall()
            if not rows:
                continue
            ids = np.array([r[0] for r in rows], np.int64)
            raw_keys = [r[1] for r in rows]
            vertices = np.array([r[2:] for r in rows], np.float64)
            fa = np.array(
                db.execute(
                    "SELECT a,b,c FROM faces WHERE level=? ORDER BY id", (level,)
                ).fetchall(),
                np.int64,
            ).reshape(-1, 3)
            if not len(fa):
                continue
            faces = np.searchsorted(ids, fa).astype(np.int32)
            border_idx, border_key = _border_vertices(
                vertices, faces, raw_keys, z0, z_lo_world, z_hi_world, dz
            )
            yield float(value), vertices, faces, border_idx, border_key
    finally:
        db.close()


def _level(recipe, k):
    side = recipe.get("surface_side", "mid")
    offset = 0.0
    if side == "recto":
        offset = -0.5 * float(recipe["hv_offset_sheets"])
    elif side == "verso":
        offset = 0.5 * float(recipe["hv_offset_sheets"])
    return k + recipe["phase"] + offset


def run_job(field, geometry, recipe, job, output, correction=None, base_source=None):
    """Extract one slab x turn-group 3D mesh job; idempotent through its done marker."""
    geometry_native.for_recipe(recipe)
    output = Path(output)
    done = output / "jobs" / (_job_id(job) + ".json")
    if done.exists():
        previous = json.loads(done.read_text())
        # Pieces are removed after stitching; a job whose pieces are gone runs again.
        if all((output / p).exists() for p in previous["pieces"]):
            return previous
    z0, z1, k0, k1 = job
    started = time.monotonic()
    levels = [_level(recipe, k) for k in range(k0, k1 + 1)]
    turn_of = {lv: k for k, lv in zip(range(k0, k1 + 1), levels)}
    cache = max(256 << 20, chunk_cache_floor(field, geometry))
    ctx_src = (
        nullcontext(base_source)
        if base_source is not None
        else FieldSource(field, geometry, cache_bytes=cache)
    )
    with ctx_src as base:
        source = SpiralSource(_corrected(base, recipe, correction), recipe, z0, z1)
        z_origin, dz = float(base.origin[2]), float(base.spacing[2])
        z_lo_world = z_origin + z0 * dz
        z_hi_world = z_origin + (z1 - 1) * dz
        turns, written = {}, []
        for value, vertices, faces, border_idx, border_key in _extract_slab_direct(
            source, levels, recipe["tile"], z0, z_lo_world, z_hi_world, dz
        ):
            k = turn_of[min(turn_of, key=lambda lv: abs(lv - value))]
            target = output / "pieces" / f"turn_{k}" / f"rows_{z0:05d}-{z1:05d}_{_job_id(job)}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_deterministic_npz(
                target,
                dict(
                    vertices=vertices,
                    faces=faces,
                    border_idx=border_idx,
                    border_key=border_key,
                ),
                compressed=False,
            )
            written.append(str(target.relative_to(output)))
            turns[str(k)] = dict(
                z_nodes=[z0, z1], vertices=int(len(vertices)), faces=int(len(faces))
            )
    result = dict(
        job=list(job), turns=turns, pieces=written, wall_s=round(time.monotonic() - started, 2)
    )
    done.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(done, result)
    return result
