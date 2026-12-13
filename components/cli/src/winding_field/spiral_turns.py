"""Stitch slab boundaries, recover angular cuts and publish individual turns."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np


from . import geometry_native
from .spiral_cut import cut_width, recover_cuts
from .spiral_orientation import (
    METADATA_KEY,
    GridLayout,
)
from .surface_sources import FieldSource, chunk_cache_floor
from .util import atomic_json, file_sha

from .spiral_cut import centre_xy as _centre

from .spiral_io import _write_deterministic_npz, _write_tiled_tiff
from .spiral_quality import turn_qc
from .spiral_raster import _filter_3d_components, rasterise
from .spiral_slabs import _level, _corrected


def _fill_seam_rows(valid, xyz, occupied=None, max_jump=None):
    """Safety net: fill an isolated empty row between two non-empty rows by their 3D average."""
    if occupied is None:
        occupied = valid.any(axis=1)
    engine = geometry_native.configured()
    if engine is not None:
        return engine.seams(valid, xyz, occupied, max_jump)
    rows = (1 + np.flatnonzero(~occupied[1:-1] & occupied[:-2] & occupied[2:])).tolist()
    filled = np.zeros(valid.shape, bool)
    for i in rows:
        both = valid[i - 1] & valid[i + 1]
        if max_jump is not None and both.any():
            both = both.copy()
            jump = np.linalg.norm(xyz[i + 1, both] - xyz[i - 1, both], axis=-1)
            both[np.flatnonzero(both)[jump > max_jump]] = False
        xyz[i, both] = (xyz[i - 1, both] + xyz[i + 1, both]) / 2
        filled[i, both] = True
    return rows, filled


def _pieces(output, k):
    folder = output / "pieces" / f"turn_{k}"
    if not folder.is_dir():
        return
    for path in sorted(folder.glob("rows_*.npz")):
        a, b = map(int, path.name.split("_")[1].split("-"))
        yield path, a, b


def _deduplicate_faces(faces):
    if len(faces) <= 1:
        return faces
    a = faces[:, 0].astype(np.int64)
    b = faces[:, 1].astype(np.int64)
    c = faces[:, 2].astype(np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    a, b = lo, hi
    lo, hi = np.minimum(b, c), np.maximum(b, c)
    b, c = lo, hi
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    a, b = lo, hi
    if int(a.min()) >= 0 and int(c.max()) < (1 << 21):
        packed = (a << 42) | (b << 21) | c
        _, unique_idx = np.unique(packed, return_index=True)
    else:
        _, unique_idx = np.unique(np.stack((a, b, c), axis=1), axis=0, return_index=True)
    return faces[np.sort(unique_idx)]


def _orient_outward(vertices, faces, umbilicus):
    """Canonicalize 3D turn winding so net radial normal points away from the umbilicus."""
    if not len(faces):
        return faces
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normals = np.cross(b - a, c - a)
    mid = (a + b + c) / 3.0
    cx, cy = _centre(umbilicus, mid[:, 2])
    radial = (normals[:, 0] * (mid[:, 0] - cx) + normals[:, 1] * (mid[:, 1] - cy)).sum()
    return faces[:, [0, 2, 1]] if radial < 0 else faces


def _weld_turn_slabs(pieces):
    """Weld per-slab 3D meshes of one turn along shared Z-slab lattice keys."""
    key_to_global = {}
    vert_chunks, face_chunks = [], []
    next_id = 0
    for path, _, _ in pieces:
        with np.load(path) as data:
            verts = data["vertices"]
            faces = data["faces"]
            border_idx = data["border_idx"]
            border_key = data["border_key"]
        n = len(verts)
        if not n or not len(faces):
            continue
        remap = np.full(n, -1, dtype=np.int64)
        new_border_idx = []
        for local_i, k in zip(border_idx.tolist(), border_key.tolist()):
            gid = key_to_global.get(k)
            if gid is None:
                gid = next_id
                key_to_global[k] = gid
                next_id += 1
                new_border_idx.append(local_i)
            remap[local_i] = gid
        if new_border_idx:
            vert_chunks.append(verts[new_border_idx])
        interior = remap < 0
        n_int = int(interior.sum())
        if n_int:
            remap[interior] = np.arange(next_id, next_id + n_int, dtype=np.int64)
            next_id += n_int
            vert_chunks.append(verts[interior])
        mapped_f = remap[faces]
        valid_f = (
            (mapped_f[:, 0] != mapped_f[:, 1])
            & (mapped_f[:, 1] != mapped_f[:, 2])
            & (mapped_f[:, 0] != mapped_f[:, 2])
        )
        if valid_f.any():
            face_chunks.append(mapped_f[valid_f])
    if not face_chunks:
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int32), {}
    vertices = np.concatenate(vert_chunks, axis=0).astype(np.float64, copy=False)
    faces = _deduplicate_faces(np.concatenate(face_chunks, axis=0).astype(np.int32, copy=False))
    return vertices, faces, key_to_global


def _append_bridge_patches(
    vertices, faces, seam_idx, seam_key, bridge_patches, *, return_seam_sides=False
):
    """Weld 3D seam-cut ribbon triangles onto the native full-scroll turn mesh."""
    if not bridge_patches:
        if return_seam_sides:
            return vertices, faces, {}, {}
        return vertices, faces
    key_to_global = {k: int(i) for i, k in zip(seam_idx.tolist(), seam_key.tolist())}
    minus_keys = {}
    plus_keys = {}
    next_id = len(vertices)
    vert_chunks = [vertices]
    face_chunks = [faces]
    for patch in bridge_patches:
        b_verts, b_faces, b_keys = patch[:3]
        side = int(patch[3]) if len(patch) > 3 else 0
        if not len(b_verts) or not len(b_faces):
            continue
        remap = np.empty(len(b_verts), dtype=np.int64)
        new_verts = []
        for local_i, k in enumerate(b_keys):
            gid = key_to_global.get(k)
            if gid is None:
                gid = next_id
                key_to_global[k] = gid
                next_id += 1
                new_verts.append(b_verts[local_i])
            remap[local_i] = gid
            if side < 0:
                minus_keys[k] = gid
            elif side > 0:
                plus_keys[k] = gid
        if new_verts:
            vert_chunks.append(np.asarray(new_verts, dtype=np.float64))
        mapped_f = remap[b_faces]
        valid_f = (
            (mapped_f[:, 0] != mapped_f[:, 1])
            & (mapped_f[:, 1] != mapped_f[:, 2])
            & (mapped_f[:, 0] != mapped_f[:, 2])
        )
        if valid_f.any():
            face_chunks.append(mapped_f[valid_f].astype(np.int32))
    out_v = np.concatenate(vert_chunks, axis=0).astype(np.float64, copy=False)
    out_f = _deduplicate_faces(np.concatenate(face_chunks, axis=0).astype(np.int32, copy=False))
    if return_seam_sides:
        return out_v, out_f, minus_keys, plus_keys
    return out_v, out_f


def _prepare_turn(output, recipe, k, rows_origin):
    """Weld full-scroll 3D turn mesh, filter 3D components, and rasterise once globally."""
    output = Path(output)
    pieces = list(_pieces(output, k))
    if not pieces:
        return dict(
            turn=k,
            empty=True,
            slabs=0,
            stats=dict(kept_area_mm2=0.0, dropped_components=0, dropped_area_mm2=0.0),
        )
    raw_v, raw_f, key_to_raw = _weld_turn_slabs(pieces)
    voxel_um = recipe["geometry"]["voxel_um"]
    kept_v, kept_f, kept_areas, kept_ranks, stats_3d, vmap = _filter_3d_components(
        raw_v, raw_f, recipe["min_area_mm2"], voxel_um, return_vertex_map=True
    )
    if not len(kept_f):
        return dict(turn=k, empty=True, slabs=len(pieces), stats=stats_3d)
    seam_idx_list, seam_key_list = [], []
    for key_str, rid in key_to_raw.items():
        nid = int(vmap[rid])
        if nid >= 0:
            seam_idx_list.append(nid)
            seam_key_list.append(key_str)
    seam_idx = np.asarray(seam_idx_list, dtype=np.int32)
    seam_key = np.asarray(seam_key_list) if seam_key_list else np.empty(0, dtype="U1")
    del raw_v, raw_f, key_to_raw, vmap
    raster = rasterise(
        kept_v,
        kept_f,
        kept_areas,
        dict(recipe, min_area_mm2=0.0),
        rows_origin,
        precomputed_ranks=kept_ranks,
    )
    if raster is None:
        return dict(turn=k, empty=True, slabs=len(pieces), stats=stats_3d)
    stats = dict(raster["stats"], **stats_3d)

    r0, r1 = raster["rows"]
    xyz = raster["xyz"].astype(np.float32)
    w = cut_width(recipe["nth"])
    edges = np.concatenate((xyz[:, :w], xyz[:, -w:]), axis=1)
    occupied = np.isfinite(xyz[..., 0]).any(axis=1)

    native_dir = output / "work" / "native"
    edges_dir = output / "work" / "edges"
    native_dir.mkdir(parents=True, exist_ok=True)
    edges_dir.mkdir(parents=True, exist_ok=True)
    _write_deterministic_npz(
        native_dir / f"turn_{k}.npz",
        dict(
            rows=np.array([r0, r1], dtype=np.int64),
            xyz=xyz,
            vertices_xyz=kept_v,
            faces=kept_f,
            seam_idx=seam_idx,
            seam_key=seam_key,
        ),
        compressed=False,
    )
    _write_deterministic_npz(
        edges_dir / f"turn_{k}.npz",
        dict(
            rows=np.array([r0, r1], dtype=np.int64),
            edges=edges,
            occupied=occupied,
        ),
        compressed=False,
    )
    return dict(turn=k, empty=False, slabs=len(pieces), rows=[r0, r1], stats=stats)


def _read_turn_edges(output, k, lo, hi, width):
    xyz = np.full((hi - lo, 2 * width, 3), np.nan)
    occupied = np.zeros(hi - lo, bool)
    path = Path(output) / "work" / "edges" / f"turn_{k}.npz"
    if not path.is_file():
        return xyz, occupied
    with np.load(path) as data:
        a, b = (int(v) for v in data["rows"])
        first, last = max(lo, a), min(hi, b)
        if first < last:
            src, dst = slice(first - a, last - a), slice(first - lo, last - lo)
            part = data["edges"][src]
            occupied[dst] = data["occupied"][src]
            np.copyto(xyz[dst], part, where=np.isfinite(part[..., :1]))
    return xyz, occupied


def _cut_slab(field, geometry, recipe, output, start, stop, correction=None, base_source=None):
    """Use the full-scroll native flanks to recover 2D cut columns and 3D seam-bridge ribbons."""
    geometry_native.for_recipe(recipe)
    nz = geometry["shape_zyx"][0]
    dz = float(geometry["spacing_xyz"][2])
    # One halo row for inter-row faces, one more for the legacy empty-row interpolation.
    lo, hi = max(0, start - 2), min(nz, stop + 2)
    w, h = cut_width(recipe["nth"]), recipe["h"]
    k0, k1 = recipe["turns"]
    order = range(k0, k1 + 1) if h == 1 else range(k1, k0 - 1, -1)
    pairs, grids, native = [], [], []
    previous = None
    max_jump = 8.0 * dz
    for k in order:
        edges, occupied = _read_turn_edges(output, k, lo, hi, w)
        # Include legacy interpolations in face checks; only occupied native rows can anchor a cut.
        _fill_seam_rows(np.isfinite(edges[..., 0]), edges, occupied, max_jump=max_jump)
        if previous is not None:
            tail, tail_native = previous
            both = tail_native & occupied & np.isfinite(edges[:, :w, 0]).any(axis=1)
            if both.any():
                pairs.append((k - h, k))
                grids.append(np.concatenate((tail, edges[:, :w]), axis=1))
                native.append(both)
        previous = edges[:, w:], occupied & np.isfinite(edges[:, w:, 0]).any(axis=1)
    if not pairs:
        return {}, {}
    cache = max(64 << 20, chunk_cache_floor(field, geometry))
    owned = (start - lo, min(stop, nz - 1) - lo)
    ctx_src = (
        nullcontext(base_source)
        if base_source is not None
        else FieldSource(field, geometry, cache_bytes=cache)
    )
    with ctx_src as raw:
        source = _corrected(raw, recipe, correction)
        z = source.origin[2] + np.arange(lo, hi) * source.spacing[2]
        centres = np.column_stack(_centre(recipe["umbilicus"], z))
        grids = np.stack(grids)
        added, pair_bridges = recover_cuts(
            source,
            recipe,
            lo,
            centres,
            [_level(recipe, k) for _, k in pairs],
            grids,
            np.stack(native),
            return_meshes=True,
            owned_cells=owned,
        )
    core = slice(start - lo, stop - lo)
    updates = {}
    bridges = {}
    for i, (left, right) in enumerate(pairs):
        for k, offset, base_col in ((left, 0, recipe["nth"] - w), (right, w, 0)):
            row, col = np.nonzero(added[i, core, offset : offset + w])
            if len(row):
                updates.setdefault(k, []).append(
                    (start + row, base_col + col, grids[i, start - lo + row, offset + col])
                )
        for left_patch, right_patch in pair_bridges[i]:
            if len(left_patch[1]):
                bridges.setdefault(left, []).append((*left_patch, -1))
            if len(right_patch[1]):
                bridges.setdefault(right, []).append((*right_patch, 1))
    return updates, bridges


def _grid_layout(recipe):
    if recipe.get("grid_layout") == "catalog":
        return GridLayout.from_metadata({METADATA_KEY: recipe["orientation"]})
    return GridLayout.spiral()


def stitch_turn(output, recipe, k, rows_origin, cut_updates=(), bridge_patches=(), slabs=1):
    """Finalize turns/turn_<k>/: true 3D surface.npz + tiled 2D cylindrical tifxyz."""
    geometry_native.for_recipe(recipe)
    output = Path(output)
    native_path = output / "work" / "native" / f"turn_{k}.npz"
    if not native_path.is_file():
        return None
    with np.load(native_path) as data:
        r0, r1 = (int(v) for v in data["rows"])
        xyz = data["xyz"].astype(np.float64)
        vertices_3d = data["vertices_xyz"].astype(np.float64)
        faces_3d = data["faces"].astype(np.int32)
        seam_idx = data["seam_idx"]
        seam_key = data["seam_key"]
    nth = recipe["nth"]
    valid = np.isfinite(xyz[..., 0])
    seam_rows, interpolated = _fill_seam_rows(valid, xyz, max_jump=8.0 * float(rows_origin[1]))
    recovered = np.zeros(valid.shape, bool)
    for rows, cols, points in cut_updates:
        indices = (rows - r0, cols)
        if np.isfinite(xyz[indices]).any():
            raise ValueError("cut repair would replace an existing XYZ")
        xyz[indices] = points
        recovered[indices] = True
    valid = np.isfinite(xyz[..., 0])
    qc = turn_qc(xyz, valid, recipe, rows_origin, recovered=recovered if cut_updates else None)

    minus_keys, plus_keys = {}, {}
    if bridge_patches:
        vertices_3d, faces_3d, minus_keys, plus_keys = _append_bridge_patches(
            vertices_3d,
            faces_3d,
            seam_idx,
            seam_key,
            bridge_patches,
            return_seam_sides=True,
        )
        vertices_3d, faces_3d, _, _, _, vmap = _filter_3d_components(
            vertices_3d,
            faces_3d,
            recipe["min_area_mm2"],
            recipe["geometry"]["voxel_um"],
            return_vertex_map=True,
        )
        minus_keys = {ks: int(vmap[idx]) for ks, idx in minus_keys.items() if vmap[idx] >= 0}
        plus_keys = {ks: int(vmap[idx]) for ks, idx in plus_keys.items() if vmap[idx] >= 0}
    faces_3d = _orient_outward(vertices_3d, faces_3d, recipe["umbilicus"])
    if recipe.get("turns_per_sheet", 1) > 1:
        m_items = sorted(minus_keys.items())
        p_items = sorted(plus_keys.items())
        _write_deterministic_npz(
            output / "work" / "native" / f"seam_{k}.npz",
            dict(
                minus_idx=np.array([v for _, v in m_items], dtype=np.int32),
                minus_key=np.array([ks for ks, _ in m_items]) if m_items else np.empty(0, "U1"),
                plus_idx=np.array([v for _, v in p_items], dtype=np.int32),
                plus_key=np.array([ks for ks, _ in p_items]) if p_items else np.empty(0, "U1"),
            ),
            compressed=False,
        )

    voxel_um = float(recipe["geometry"]["voxel_um"])
    out_um = float(recipe["output_voxel_um"])
    origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)
    scale = voxel_um / out_um
    scaled = (xyz * voxel_um - origin_um) / out_um
    out = np.where(valid[..., None], scaled, -1.0).astype(np.float32)

    orient_meta = dict(recipe["orientation"]) if recipe.get("grid_layout") == "catalog" else None
    layout = _grid_layout(recipe)
    out_grid = layout.apply(out)
    valid_grid = layout.apply(valid)
    recovered_grid = layout.apply(recovered)
    interpolated_grid = layout.apply(interpolated)

    folder = output / "turns" / f"turn_{k}"
    folder.mkdir(parents=True, exist_ok=True)
    _write_deterministic_npz(
        folder / "surface.npz",
        dict(vertices_xyz=vertices_3d, faces=faces_3d),
        compressed=True,
    )
    for i, axis in enumerate("xyz"):
        _write_tiled_tiff(folder / f"{axis}.tif", out_grid[..., i], fill=-1.0)
    _write_tiled_tiff(folder / "mask.tif", np.where(valid_grid, 255, 0).astype(np.uint8), fill=0)
    _write_tiled_tiff(folder / "cut_recovered.tif", recovered_grid.astype(np.uint8), fill=0)
    if interpolated_grid.any():
        _write_tiled_tiff(folder / "interp_mask.tif", interpolated_grid.astype(np.uint8), fill=0)
    if valid_grid.any():
        pts_out = out_grid[valid_grid]
        bbox = [
            [float(v) for v in pts_out.min(0)],
            [float(v) for v in pts_out.max(0)],
        ]
    else:
        bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    row_pitch = rows_origin[1] * scale
    col_pitch = 2 * np.pi * (qc["pre_recovery_radius_um_p50"] or 0) / out_um / nth
    meta = dict(
        format="tifxyz",
        type="seg",
        uuid=f"spiral-turn-{k}",
        shape_yx=[int(out_grid.shape[0]), int(out_grid.shape[1])],
        dtype="float32",
        bbox=bbox,
        scale=[1 / col_pitch if col_pitch > 0 else 1.0, 1 / row_pitch],
        scale_convention="[column,row] grid cells per output voxel; columns at the pre-recovery median radius",
        coordinate_units=f"output voxels of {recipe['output_voxel_um']} um",
        output_origin_xyz_um=[float(v) for v in origin_um],
        invalid_xyz_sentinel=-1.0,
        turn=k,
        level_s=_level(recipe, k),
        h=recipe["h"],
        sheet_step=recipe["sheet_step"],
        grid=dict(
            rows=[r0, r1],
            rows_description="field Z node index (global), Z = origin_z + row * spacing_z",
            columns=nth,
            columns_description="theta about the umbilicus, column c at (c + 0.5) * 2pi / nth, "
            "from +X toward +Y",
        ),
        surface_3d=dict(vertices=int(len(vertices_3d)), faces=int(len(faces_3d))),
        seam_rows_interpolated=[r0 + i for i in seam_rows],
        cut_recovered_nodes=int(recovered.sum()),
        slabs=int(slabs),
        qc=qc,
        physical_acceptance=False,
    )
    if orient_meta is not None:
        meta[METADATA_KEY] = orient_meta
    if recipe.get("surface_side", "mid") != "mid":
        meta["surface_side"] = recipe["surface_side"]
        meta["hv_offset_sheets"] = float(recipe["hv_offset_sheets"])
    atomic_json(folder / "meta.json", meta)
    tracked = (
        "x.tif",
        "y.tif",
        "z.tif",
        "mask.tif",
        "cut_recovered.tif",
        "surface.npz",
        "meta.json",
    )
    return dict(
        turn=k,
        rows=[r0, r1],
        files={n: file_sha(folder / n) for n in tracked},
        qc=qc,
        seam_rows=len(seam_rows),
        cut_recovered_nodes=meta["cut_recovered_nodes"],
    )
