"""Join consecutive turns and validate the resulting cylindrical sheets."""

import json
from pathlib import Path

import numpy as np


from .spiral_orientation import (
    METADATA_KEY,
    GridLayout,
)
from .util import atomic_json, file_sha

from .spiral_io import _write_deterministic_npz, _write_tiled_tiff
from .spiral_quality import turn_qc
from .spiral_slabs import _level
from .spiral_turns import _deduplicate_faces, _orient_outward, _grid_layout


def _weld_sheet_meshes(src_root, seam_dir, turns, umbilicus):
    """Weld per-turn 3D surface.npz meshes across internal theta=0 cut seams."""
    turn_verts = {}
    turn_faces = {}
    turn_minus = {}
    turn_plus = {}
    for t in turns:
        with np.load(src_root / f"turn_{t}" / "surface.npz") as z:
            turn_verts[t] = np.asarray(z["vertices_xyz"], np.float64)
            turn_faces[t] = np.asarray(z["faces"], np.int32)
        seam_path = seam_dir / f"seam_{t}.npz"
        if seam_path.is_file():
            with np.load(seam_path) as sz:
                turn_minus[t] = dict(zip(sz["minus_key"].tolist(), sz["minus_idx"].tolist()))
                turn_plus[t] = dict(zip(sz["plus_key"].tolist(), sz["plus_idx"].tolist()))
        else:
            turn_minus[t] = {}
            turn_plus[t] = {}

    global_v = []
    face_chunks = []
    coord_updates = []
    next_id = 0
    prev_minus = {}
    for j, t in enumerate(turns):
        v_t = turn_verts[t]
        f_t = turn_faces[t]
        remap = np.full(len(v_t), -1, dtype=np.int64)
        if j > 0 and prev_minus:
            for ks, li in turn_plus[t].items():
                gid = prev_minus.get(ks)
                if gid is not None and 0 <= li < len(v_t) and remap[li] < 0:
                    remap[li] = gid
                    coord_updates.append((gid, v_t[li]))
        unmatched = remap < 0
        n_new = int(unmatched.sum())
        if n_new:
            remap[unmatched] = np.arange(next_id, next_id + n_new, dtype=np.int64)
            next_id += n_new
            global_v.append(v_t[unmatched])
        if len(f_t):
            mapped = remap[f_t]
            ok_f = (
                (mapped[:, 0] != mapped[:, 1])
                & (mapped[:, 1] != mapped[:, 2])
                & (mapped[:, 0] != mapped[:, 2])
            )
            if ok_f.any():
                face_chunks.append(mapped[ok_f].astype(np.int32))
        prev_minus = {
            ks: int(remap[li])
            for ks, li in turn_minus[t].items()
            if 0 <= li < len(remap) and remap[li] >= 0
        }
    if not face_chunks or not global_v:
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int32), 0
    verts_out = np.concatenate(global_v, axis=0).astype(np.float64, copy=False)
    for gid, v_plus in coord_updates:
        verts_out[gid] = 0.5 * (verts_out[gid] + v_plus)
    faces_out = _deduplicate_faces(np.concatenate(face_chunks, axis=0).astype(np.int32, copy=False))
    faces_out = _orient_outward(verts_out, faces_out, umbilicus).astype(np.int32, copy=False)
    return verts_out, faces_out, len(coord_updates)


def _write_combined_sheets(
    output, recipe, stitched, rows_origin, *, src_dir="turns", dest_dir="sheets"
):
    """Combine contiguous turns into multi-turn sheets across theta=0 seams."""
    import tifffile

    output = Path(output)
    src_root = output / src_dir
    dest_root = output / dest_dir
    seam_dir = output / "work" / "native"
    is_spliced = src_dir == "turns_spliced"
    h = int(recipe["h"])
    nth = int(recipe["nth"])
    m = int(recipe["turns_per_sheet"])
    layout = _grid_layout(recipe)
    orient_meta = dict(recipe["orientation"]) if recipe.get("grid_layout") == "catalog" else None

    present = sorted(int(s["turn"]) for s in stitched)
    chain = present if h == 1 else list(reversed(present))
    runs = []
    for t in chain:
        if not runs or t - runs[-1][-1] != h:
            runs.append([t])
        else:
            runs[-1].append(t)

    run_list = list(reversed(runs)) if layout.reverse_columns else runs
    chunks = []
    for run_turns in run_list:
        if layout.reverse_columns:
            end = len(run_turns)
            while end > 0:
                start = max(0, end - m)
                chunks.append(run_turns[start:end])
                end = start
        else:
            for start in range(0, len(run_turns), m):
                chunks.append(run_turns[start : start + m])

    voxel_um = float(recipe["geometry"]["voxel_um"])
    out_um = float(recipe["output_voxel_um"])
    origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)
    scale = voxel_um / out_um

    dest_root.mkdir(parents=True, exist_ok=True)
    per_sheet = []
    for idx, chunk in enumerate(chunks):
        metas = {}
        turn_arrays = {}
        for t in chunk:
            t_dir = src_root / f"turn_{t}"
            meta_t = json.loads((t_dir / "meta.json").read_text())
            t_layout = GridLayout.from_metadata(meta_t)
            xyz_t = np.stack(
                [
                    t_layout.apply(tifffile.imread(t_dir / f"{ax}.tif").astype(np.float32))
                    for ax in "xyz"
                ],
                axis=-1,
            )
            mask_path = t_dir / "mask.tif"
            if mask_path.is_file():
                valid_t = t_layout.apply(tifffile.imread(mask_path)) != 0
            else:
                sentinel = float(meta_t.get("invalid_xyz_sentinel", -1.0))
                valid_t = (xyz_t != sentinel).any(-1) & np.isfinite(xyz_t).all(-1)
            rec_path = t_dir / "cut_recovered.tif"
            rec_t = (
                t_layout.apply(tifffile.imread(rec_path)) != 0
                if rec_path.is_file()
                else np.zeros(valid_t.shape, bool)
            )
            interp_path = t_dir / "interp_mask.tif"
            interp_t = (
                t_layout.apply(tifffile.imread(interp_path)) != 0
                if interp_path.is_file()
                else np.zeros(valid_t.shape, bool)
            )
            splice_path = t_dir / "splice_mask.tif"
            splice_t = (
                t_layout.apply(tifffile.imread(splice_path).astype(np.uint8))
                if splice_path.is_file()
                else np.zeros(valid_t.shape, np.uint8)
            )
            metas[t] = meta_t
            turn_arrays[t] = (xyz_t, valid_t, rec_t, interp_t, splice_t)

        r0_all = min(int(metas[t]["grid"]["rows"][0]) for t in chunk)
        r1_all = max(int(metas[t]["grid"]["rows"][1]) for t in chunk)
        nrows = r1_all - r0_all
        ncols = len(chunk) * nth
        combined_out = np.full((nrows, ncols, 3), -1.0, dtype=np.float32)
        combined_valid = np.zeros((nrows, ncols), dtype=bool)
        combined_rec = np.zeros((nrows, ncols), dtype=bool)
        combined_interp = np.zeros((nrows, ncols), dtype=bool)
        combined_splice = np.zeros((nrows, ncols), dtype=np.uint8)
        for j, t in enumerate(chunk):
            r0_t, r1_t = (int(v) for v in metas[t]["grid"]["rows"])
            r_sl = slice(r0_t - r0_all, r1_t - r0_all)
            c_sl = slice(j * nth, (j + 1) * nth)
            xyz_t, valid_t, rec_t, interp_t, splice_t = turn_arrays[t]
            combined_out[r_sl, c_sl] = xyz_t
            combined_valid[r_sl, c_sl] = valid_t
            combined_rec[r_sl, c_sl] = rec_t
            combined_interp[r_sl, c_sl] = interp_t
            combined_splice[r_sl, c_sl] = splice_t

        combined_world = (combined_out.astype(np.float64) * out_um + origin_um) / voxel_um
        combined_world[~combined_valid] = np.nan
        qc = turn_qc(
            combined_world,
            combined_valid,
            recipe,
            rows_origin,
            recovered=combined_rec if (not is_spliced and combined_rec.any()) else None,
        )

        any_spliced = is_spliced and any(
            (metas[t].get("splice") or {}).get("spliced_nodes", 0) > 0 for t in chunk
        )
        if any_spliced:
            from .spiral_sheets import grid_mesh

            verts_out, faces_out, _ = grid_mesh(combined_world)
            faces_out = _orient_outward(verts_out, faces_out, recipe["umbilicus"]).astype(
                np.int32, copy=False
            )
            welded_vertices = 0
        else:
            verts_out, faces_out, welded_vertices = _weld_sheet_meshes(
                src_root, seam_dir, chunk, recipe["umbilicus"]
            )

        ordered_turns = list(reversed(chunk)) if layout.reverse_columns else list(chunk)
        raw_ranges = [[j * nth, (j + 1) * nth] for j in range(len(chunk))]
        col_ranges = layout.column_ranges(raw_ranges, ncols)
        name = f"sheet_{idx:03d}_turns_{ordered_turns[0]}_{ordered_turns[-1]}"
        sheet_dir = dest_root / name
        sheet_dir.mkdir(parents=True, exist_ok=True)
        _write_deterministic_npz(
            sheet_dir / "surface.npz",
            dict(vertices_xyz=verts_out, faces=faces_out),
            compressed=True,
        )

        out_grid = layout.apply(combined_out)
        valid_grid = layout.apply(combined_valid)
        rec_grid = layout.apply(combined_rec)
        interp_grid = layout.apply(combined_interp)
        splice_grid = layout.apply(combined_splice)
        for i, axis in enumerate("xyz"):
            _write_tiled_tiff(sheet_dir / f"{axis}.tif", out_grid[..., i], fill=-1.0)
        _write_tiled_tiff(
            sheet_dir / "mask.tif", np.where(valid_grid, 255, 0).astype(np.uint8), fill=0
        )
        if is_spliced:
            _write_tiled_tiff(sheet_dir / "splice_mask.tif", splice_grid, fill=0)
        else:
            _write_tiled_tiff(sheet_dir / "cut_recovered.tif", rec_grid.astype(np.uint8), fill=0)
        if interp_grid.any():
            _write_tiled_tiff(sheet_dir / "interp_mask.tif", interp_grid.astype(np.uint8), fill=0)

        if valid_grid.any():
            pts_out = out_grid[valid_grid]
            bbox = [[float(v) for v in pts_out.min(0)], [float(v) for v in pts_out.max(0)]]
        else:
            bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        row_pitch = rows_origin[1] * scale
        col_pitch = 2 * np.pi * (qc["pre_recovery_radius_um_p50"] or 0) / out_um / nth
        meta = dict(
            format="tifxyz",
            type="seg",
            uuid=f"spiral-sheet-{idx:03d}" + ("_spliced" if is_spliced else ""),
            shape_yx=[int(out_grid.shape[0]), int(out_grid.shape[1])],
            dtype="float32",
            bbox=bbox,
            scale=[1 / col_pitch if col_pitch > 0 else 1.0, 1 / row_pitch],
            scale_convention="[column,row] grid cells per output voxel; columns at the pre-recovery median radius",
            coordinate_units=f"output voxels of {recipe['output_voxel_um']} um",
            output_origin_xyz_um=[float(v) for v in origin_um],
            invalid_xyz_sentinel=-1.0,
            turn=int(ordered_turns[0]),
            sheet_index=int(idx),
            level_s=float(_level(recipe, ordered_turns[0])),
            h=recipe["h"],
            sheet_step=recipe["sheet_step"],
            turns_per_sheet=int(m),
            component_winding_ids=[int(t) for t in ordered_turns],
            component_levels_s=[float(_level(recipe, t)) for t in ordered_turns],
            turn_column_ranges=col_ranges,
            grid=dict(
                rows=[int(r0_all), int(r1_all)],
                rows_description="field Z node index (global), Z = origin_z + row * spacing_z",
                columns=int(ncols),
                nth=int(nth),
                columns_description="concatenated theta turns across theta = 0 seams",
            ),
            surface_3d=dict(vertices=int(len(verts_out)), faces=int(len(faces_out))),
            welded_seam_vertices=int(welded_vertices),
            qc=qc,
            physical_acceptance=False,
        )
        if orient_meta is not None:
            meta[METADATA_KEY] = orient_meta
        if recipe.get("surface_side", "mid") != "mid":
            meta["surface_side"] = recipe["surface_side"]
            meta["hv_offset_sheets"] = float(recipe["hv_offset_sheets"])
        atomic_json(sheet_dir / "meta.json", meta)
        tracked = ["x.tif", "y.tif", "z.tif", "mask.tif", "surface.npz", "meta.json"]
        tracked.append("splice_mask.tif" if is_spliced else "cut_recovered.tif")
        per_sheet.append(
            dict(
                sheet=int(idx),
                name=name,
                turns=[int(t) for t in ordered_turns],
                turn_column_ranges=col_ranges,
                rows=[int(r0_all), int(r1_all)],
                columns=int(ncols),
                welded_seam_vertices=int(welded_vertices),
                files={fn: file_sha(sheet_dir / fn) for fn in tracked},
                qc=qc,
            )
        )
    return per_sheet
