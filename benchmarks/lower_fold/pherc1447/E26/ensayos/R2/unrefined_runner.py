"""Guarded turn-slim at native pitch. Each 3D block has its own UV system."""

import argparse
import copy
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from budget import CacheBudget
from e24_apply import ct_bounds, paired
from native_e21 import aggregate, process
from native_sources import CT, FIELD, CTStore, Field, atomic, digest, fail_unless, sha
from pack import pack
from sweep import check as check_boundary

PITCH = 8.64
BASE = Path(__file__).resolve().parent


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def axis_for(path, units):
    axis = json.loads(Path(path).read_bytes())
    if isinstance(axis, dict):
        axis = axis.get("turn", axis)
        axis = axis.get("umbilicus", axis.get("points", axis.get("axis", None)))
    if isinstance(axis, list) and axis and isinstance(axis[0], dict):
        axis = [[v[k] for k in "xyz"] for v in axis]
    a = np.asarray(axis, "f8")
    fail_unless(
        a.ndim == 2
        and a.shape[1] == 3
        and len(a) >= 2
        and np.all(np.isfinite(a))
        and np.all(np.diff(a[:, 2]) > 0),
        "axis must be finite XYZ samples, increasing Z",
    )
    return (a * (PITCH if units == "ct" else 1.0)).tolist()


def bounds(field, coord, halo):
    start = np.asarray(coord) * field.chunk
    stop = np.minimum(field.shape - 1, start + field.chunk)
    return (
        start,
        stop,
        np.maximum(start - halo, 0),
        np.minimum(stop + halo + 1, field.shape),
    )


def read_index(file, field, index_meta):
    """Read SPZCMM01 only when the sidecar matches supplied original metadata."""
    raw = Path(file).read_bytes()
    expected = np.r_[field.shape, field.chunk, field.dims]
    # Same transformation as ZarrCache::parse_and_pin_metadata in fetch.cpp.
    local = copy.deepcopy(field.meta)
    inner = local["codecs"][0]["configuration"]
    local["chunk_grid"]["configuration"]["chunk_shape"] = inner["chunk_shape"]
    local["codecs"] = inner["codecs"]
    metadata = sha(
        (
            json.dumps(local, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            + "\n"
        ).encode()
    )
    if index_meta:
        orig = json.loads(Path(index_meta).read_bytes())
        fail_unless(
            orig["shape"] == field.shape.tolist()
            and orig["chunks"] == field.chunk.tolist()
            and np.dtype(orig["dtype"]) == field.dtype,
            "incompatible sidecar source",
        )
        metadata = digest(index_meta)
    fail_unless(
        len(raw) == 144 + 16 * np.prod(field.dims)
        and raw[:8] == b"SPZCMM01"
        and np.array_equal(np.frombuffer(raw, "<u8", 9, 8), expected)
        and raw[80:144] == metadata.encode(),
        "index metadata or dimensions mismatch",
    )
    a = np.frombuffer(
        raw,
        dtype=[("lo", "<f4"), ("hi", "<f4"), ("flags", "<u4"), ("aux", "<u4")],
        offset=144,
    ).reshape(tuple(field.dims))
    fail_unless(
        np.all(a["flags"] == 1)
        and np.all(a["lo"] <= a["hi"])
        and np.isfinite(a["lo"]).all()
        and np.isfinite(a["hi"]).all(),
        "incomplete sidecar",
    )
    return a


def may_cross(lo, hi, level, turn, sheet_step=1.0):
    # For single turns the angle in the extraction code is normalized to [0,1).
    # Retain an additional turn of slack for angular wrapping and roundoff.
    target = level + turn["phase"]
    return lo <= (target + 2) * sheet_step and hi >= (target - 2) * sheet_step


def candidates(field, turn, levels, halo, index, sheet_step=1.0):
    for coord in np.ndindex(tuple(field.dims)):
        start, stop, lo, hi = bounds(field, coord, halo)
        if np.any(stop <= start):
            continue
        if index is None:
            yield coord, levels
        else:
            s = tuple(map(slice, lo // field.chunk, (hi - 1) // field.chunk + 1))
            mn, mx = float(index["lo"][s].min()), float(index["hi"][s].max())
            yield coord, [k for k in levels if may_cross(mn, mx, k, turn, sheet_step)]


def owned_cells(xyz, m, origin, spacing, start, stop, shape):
    # Keep a complete quad if its world-space centroid belongs to the half-open
    # core of this extraction. Include the outermost high boundary only once.
    m = np.asarray(m, bool)
    for d in range(3):
        fail_unless(np.isfinite(xyz[..., d][m]).all(), "nonfinite valid vertex")
    keep = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    for d in range(3):
        a = xyz[..., 2 - d]
        c = (
            0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]) - origin[2 - d]
        ) / spacing[2 - d]
        if start[d] > 0:
            keep &= c >= start[d]
        if stop[d] < shape[d] - 1:
            keep &= c < stop[d]
        fail_unless(np.isfinite(c[keep]).all(), "invalid XYZ in a valid cell")
    return keep


def native_layer(folder, result, mask):
    """Reconstruct exact CT pixels of overlapping CLI tiles and check seams."""
    array = np.zeros(mask.shape, "f4")
    seen = np.zeros(mask.shape, bool)
    tiles = result.get("tiles", [])
    if tiles:
        entries = [
            (
                folder / "tiles" / v["name"] / "tifxyz",
                (slice(*v["row_range"]), slice(*v["col_range"])),
            )
            for v in tiles
        ]
    else:
        entries = [(folder / "tifxyz", np.s_[:, :])]
    for root, s in entries:
        for name, checksum in json.loads((root / "VERIFIED.json").read_bytes())[
            "files"
        ].items():
            fail_unless(digest(root / name) == checksum, "TIFXYZ digest mismatch")
        with Image.open(root / "layers/0000.tif") as im:
            ct = np.array(im)
        with Image.open(root / "layers/0000-mask.tif") as im:
            valid = np.array(im) > 0
        fail_unless(np.array_equal(mask[s], valid), "CT coverage differs from CLI mask")
        both = valid & seen[s]
        fail_unless(
            np.allclose(array[s][both], ct[both], atol=0.001, rtol=0),
            "CT tiles disagree",
        )
        array[s][valid] = ct[valid]
        seen[s] |= valid
    fail_unless(np.array_equal(mask, seen), "missing CT data")
    return array


def audit_ct(xyz, mask, ct, origin, volume, rng):
    """Trilinear checks at float32 CT coordinates as encoded by TIFXYZ."""
    ids = np.flatnonzero(mask)
    ids = rng.choice(ids, min(len(ids), 4096), replace=False)
    pts = (xyz.reshape(-1, 3)[ids, ::-1] - origin[::-1]) / PITCH
    pts = pts.astype("f4").astype("f8")
    i = np.floor(pts).astype("i8")
    fail_unless(
        np.all(i >= 0) and np.all(i + 1 < volume.shape),
        "CT edge lacks interpolation stencil",
    )
    frac = pts - i
    val = np.zeros(len(pts), "f8")
    for delta in np.ndindex(2, 2, 2):
        val += (
            np.where(delta, frac, 1 - frac).prod(axis=1) * volume[tuple((i + delta).T)]
        )
    largest = float(np.abs(val - ct.ravel()[ids]).max(initial=0))
    fail_unless(largest <= 0.001, "CT and surface disagree")
    return {"checked": len(ids), "max_abs_err_0_255": largest}


def compute(out, cli, turn, level, field, lo, start, stop, vol, ct_origin, opts, tmp):
    cfg = {
        "schema": "sprezzatura-sheet-extract-v1",
        "field": str(tmp / "W.npy"),
        "grid": {
            "origin_xyz": (field.origin + lo[::-1] * field.spacing).tolist(),
            "spacing_xyz": field.spacing.tolist(),
        },
        "sheet_step": opts.sheet_step,
        "turn": turn,
        "level": level,
        "pitch_um": PITCH,
        "flattening": "turn-slim",
        "fibre_align": {"iterations": 3600},
        "sheet_lock": {
            "enabled": True,
            "pixel_lock": False,
            "surface_side": "recto",
            "recto_edges": "guarded",
            "recto_threshold": 80,
        },
        "turn_metric": {"coarse_stride": 1, "iterations": 0, "tile_side": 1024},
        "min_component_faces": 0,
        "ct": str(tmp / "ct.npy"),
        "ct_grid": {"origin_xyz": ct_origin.tolist(), "spacing_xyz": [PITCH] * 3},
        "offsets_um": [0],
    }
    if opts.sigma is not None:
        cfg["guide_smooth_sigma"] = opts.sigma
    cfg["min_component_faces"] = opts.min_faces
    atomic(out / "config.json", encode(cfg))
    arg = [
        cli,
        "extract-sheet",
        "--config",
        str(out / "config.json"),
        "--output",
        str(out / "sheet"),
    ]
    with (out / "run.log").open("w") as log:
        p = subprocess.run(arg, stdout=log, stderr=subprocess.STDOUT, check=False)
    if p.returncode:
        message = (out / "run.log").read_text(errors="replace")[-1200:]
        if any(v in message for v in ["empty surface", "zero faces"]):
            return {"status": "empty_surface", "returncode": p.returncode}
        raise RuntimeError(f"CLI error {p.returncode}: {message}")
    sheet = out / "sheet"
    rec = json.loads((sheet / "SHEET-EXTRACT.json").read_bytes())
    fail_unless(
        rec["status"] == "COMPLETE"
        and rec["flattening"] == "turn-slim"
        and rec["turn_metric"]["coarse_stride"] == 1
        and rec["pitch_um"] == PITCH and rec["turn_metric"]["blocks_changed"] == 0
        and rec["sheet_lock"]["recto_edges"]["mode"] == "guarded",
        "unexpected CLI settings",
    )
    xyz = np.load(sheet / "xyz.npy", mmap_mode="r")
    mask = np.load(sheet / "mask.npy").astype(bool)
    ct = native_layer(sheet, rec, mask)
    ck = audit_ct(xyz, mask, ct, ct_origin, vol, np.random.default_rng(1447))
    owned = owned_cells(
        xyz, mask, field.origin, field.spacing, start, stop, field.shape
    )
    np.save(out / "owned.npy", owned)
    np.save(out / "ct0.npy", ct)
    e = process(
        xyz,
        mask,
        pitch_um=PITCH,
        atlas_path=out / "atlas.npz",
        ct=ct,
        max_sites=opts.max_sites,
        owned=owned,
    )
    fail_unless(
        e["triangles"] == 2 * int(owned.sum()), "lost or duplicated grid triangles"
    )
    extra = check_boundary(out / "atlas.npz") if e["triangles"] else {}
    ref = np.zeros_like(mask)
    for j, i in np.ndindex(2, 2):
        ref[j : j + owned.shape[0], i : i + owned.shape[1]] |= owned
    complete = mask[:-1, :-1] & mask[1:, :-1] & mask[1:, 1:] & mask[:-1, 1:]
    allrefs = np.zeros_like(mask)
    for j, i in np.ndindex(2, 2):
        allrefs[j : j + owned.shape[0], i : i + owned.shape[1]] |= complete
    if not opts.retain_cli:
        # Keep full-precision coordinates, masks, CT and receipts. Only omit
        # redundant render formats and transient mesh data of this output.
        for name in ("tiles", "tifxyz"):
            if (sheet / name).is_dir():
                shutil.rmtree(sheet / name)
        for name in ("mesh.obj", "normals.npy"):
            (sheet / name).unlink(missing_ok=True)
    return {
        "status": "atlas" if e["triangles"] else "halo_only",
        "audit": e,
        "converged": rec["fibre_align"]["converged"],
        "ct_check": ck,
        "boundary": extra,
        "referenced_vertices": int(ref.sum()),
        "orphan_vertices_with_halo": int((mask & ~allrefs).sum()),
        "coverage": rec["covered_pixels"],
        "grid_shape": rec["grid_shape"],
        "normals_disagree_with_halo": rec["turn_metric"]["export_xyz"][
            "normal_disagreements"
        ],
    }


def rel_hash_map(root):
    return {
        str(f.relative_to(root)): digest(f)
        for f in sorted(root.rglob("*"))
        if f.is_file() and f != root / "done.json"
    }


def previous(folder, signature):
    if not (folder / "done.json").is_file():
        return None
    data = json.loads((folder / "done.json").read_bytes())
    fail_unless(
        data["signature"] == signature
        and data["output_sha256"] == rel_hash_map(folder),
        f"scope or data changed in {folder}",
    )
    return data


def run_block(folder, key, levels, field, ct, turn, opts, signature):
    start, stop, lo, hi = bounds(field, key, opts.halo)
    field.proofs.clear()
    ct.proofs.clear()
    info = {
        "signature": signature,
        "coord": list(key),
        "core_start_zyx": start.tolist(),
        "core_stop_zyx": stop.tolist(),
        "input_lo_zyx": lo.tolist(),
        "input_hi_zyx": hi.tolist(),
        "levels": {},
    }
    with tempfile.TemporaryDirectory(dir=opts.work) as scratch:
        tmp = Path(scratch)
        arr = field.read(lo, hi)
        mn, mx = float(arr.min()), float(arr.max())
        fail_unless(np.isfinite([mn, mx]).all(), "nonfinite native field")
        info["range"] = [mn, mx]
        eligible = [k for k in levels if may_cross(mn, mx, k, turn, opts.sheet_step)]
        for level in set(levels) - set(eligible):
            info["levels"][str(level)] = {"status": "outside_range"}
        if eligible:
            # Do not modify the pinned input. Use one corrected scalar for both levels.
            c0 = np.array(field.meta["attributes"]["ct_origin_xyz_um"])
            low, high = ct_bounds(lo, hi, field.origin, field.spacing, c0, ct.shape)
            vol = ct.read(low, high)
            np.save(tmp / "ct.npy", vol)
            origin = c0 + low[::-1] * PITCH
            if opts.control:
                corrected, e24 = arr, {"enabled": False}
            else:
                corrected, e24 = paired(
                    arr,
                    lo,
                    vol,
                    origin,
                    turn,
                    opts.sheet_step,
                    smooth_only=opts.smooth_only,
                )
            info["e24"] = e24
            np.save(tmp / "W.npy", corrected)
            del arr, corrected
            info.update(
                ct_lo_zyx=low.tolist(),
                ct_hi_zyx=high.tolist(),
                field_sha256=digest(tmp / "W.npy"),
                ct_sha256=digest(tmp / "ct.npy"),
            )
            for level in eligible:
                output = folder / f"turn_{level:04d}"
                output.mkdir()
                info["levels"][str(level)] = compute(
                    output,
                    opts.cli,
                    turn,
                    level,
                    field,
                    lo,
                    start,
                    stop,
                    vol,
                    origin,
                    opts,
                    tmp,
                )
    if opts.pack:
        for folder_level in folder.glob("turn_*"):
            pack(folder_level)
    info["field_sources"] = dict(field.proofs)
    info["ct_sources"] = dict(ct.proofs)
    info["output_sha256"] = rel_hash_map(folder)
    atomic(folder / "done.json", encode(info))
    return info


def identifier(coord):
    return "b_" + "_".join(f"{int(k):04d}" for k in coord)


def summarize(out, plans, signature, scope, levels):
    per = {str(k): [] for k in levels}
    counts = {str(k): {} for k in levels}
    missing = []
    not_converged = []
    with tempfile.NamedTemporaryFile(mode="w", dir=out, delete=False) as links:
        for key, todo in plans:
            folder = out / identifier(key)
            seen = previous(folder, signature) if todo else {}
            if seen is None:
                missing.append(folder.name)
                continue
            for level in levels:
                row = (
                    seen["levels"][str(level)]
                    if level in todo
                    else {"status": "index_rejected"}
                )
                status = row["status"]
                s = counts[str(level)]
                s[status] = s.get(status, 0) + 1
                if "audit" in row:
                    per[str(level)].append(row["audit"])
                    if not row["converged"]:
                        not_converged.append([folder.name, level])
                    print(
                        json.dumps(
                            {
                                "level": level,
                                "key": key,
                                "path": f"{folder.name}/turn_{level:04d}",
                                "core_start_zyx": seen["core_start_zyx"],
                                "core_stop_zyx": seen["core_stop_zyx"],
                                "audit": row["audit"],
                            }
                        ),
                        file=links,
                    )
    os.replace(links.name, out / "atlas.jsonl")
    status = {
        "scope": scope,
        "signature": signature,
        "scheduled_blocks": len(plans),
        "inspected_all_candidate_blocks": bool(not missing and scope == "all"),
        "unprocessed": missing,
        "unconverged": not_converged,
        "dispositions": counts,
        "chart_topology": "independent 3D cores with local E21 strips",
        "continuous_turn": False,
        "anatomically_verified": False,
        "physical_coverage_verified": False,
        "metric_scope": "all owned quads of the evaluated blocks, within each UV chart",
        "results": {k: aggregate(rows) for k, rows in per.items()},
    }
    atomic(out / "summary.json", encode(status))
    print(
        json.dumps(
            {k: v for k, v in status.items() if k not in ("unprocessed", "unconverged")}
        )
    )
    if missing:
        raise SystemExit(f"Incomplete, {len(missing)} pending blocks")
    return status


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=("plan", "run", "summarize"))
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--cli", required=True, help="Sprezzatura executable")
    a.add_argument("--axis", type=Path, required=True, help="XYZ samples, increasing Z")
    a.add_argument("--axis-units", choices=("ct", "um"), required=True)
    a.add_argument("--h", type=int, choices=(-1, 1), required=True)
    a.add_argument("--phase", type=float, required=True)
    a.add_argument(
        "--sheet-step", type=float, default=1.0, help="Positive winding units per sheet"
    )
    a.add_argument("--levels", type=int, nargs="+", default=[-90, -91])
    a.add_argument("--field", default=FIELD)
    a.add_argument("--ct", default=CT)
    a.add_argument(
        "--sparse-ct",
        action="store_true",
        help="Only for a known zero-filled sparse source",
    )
    a.add_argument("--index", type=Path, help="Optional validated SPZCMM01")
    a.add_argument(
        "--index-meta",
        type=Path,
        help="Original unsharded .zarray of a trusted sidecar",
    )
    a.add_argument(
        "--cache", type=Path, help="Compressed HTTPS blob cache, defaults to OUT/cache"
    )
    a.add_argument("--work", type=Path, help="Scratch for one native crop")
    a.add_argument("--jobs", type=int, default=4, help="Fetch threads per process")
    a.add_argument("--halo", type=int, default=12, help="Field-node halo")
    a.add_argument(
        "--max-sites",
        type=int,
        default=3000000,
        help="Working raster sites per E21 batch",
    )
    a.add_argument(
        "--only",
        nargs=3,
        type=int,
        metavar=("Z", "Y", "X"),
        help="Process a single field chunk",
    )
    a.add_argument("--workers", type=int, default=1)
    mode = a.add_mutually_exclusive_group()
    mode.add_argument(
        "--smooth-only",
        action="store_true",
        help="Apply the paired smoothing pass without the CT update",
    )
    mode.add_argument(
        "--control",
        action="store_true",
        help="Run the same native extraction on the original field without paired E24",
    )
    a.add_argument("--rank", type=int, default=0)
    a.add_argument("--retain-cli", action="store_true")
    a.add_argument(
        "--pack",
        action="store_true",
        help="Losslessly zip arrays within each turn after validation",
    )
    a.add_argument(
        "--cache-gib",
        type=float,
        default=12.0,
        help="Shared GiB target across ranks after each block, zero for no eviction",
    )
    a.add_argument("--sigma", type=float, help="Guide smoothing in native field nodes")
    a.add_argument(
        "--min-faces", type=int, default=0, help="Minimum retained mesh component size"
    )
    opts = a.parse_args()
    fail_unless(
        opts.cache_gib >= 0
        and np.isfinite(opts.cache_gib)
        and opts.min_faces >= 0
        and (opts.sigma is None or 0 <= opts.sigma <= 16),
        "invalid cache or guide options",
    )
    fail_unless(
        0 <= opts.rank < opts.workers
        and 1 <= opts.jobs <= 32
        and opts.halo >= 10
        and np.isfinite(opts.sheet_step)
        and opts.sheet_step > 0
        and 0 <= opts.phase < 1
        and len(set(opts.levels)) == len(opts.levels),
        "check arguments",
    )
    out = opts.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    opts.work = opts.work.resolve() if opts.work else out / "work"
    opts.work.mkdir(exist_ok=True, parents=True)
    cli = shutil.which(opts.cli)
    fail_unless(cli is not None, "CLI not found")
    opts.cli = str(Path(cli).resolve())
    turn = {
        "umbilicus": axis_for(opts.axis, opts.axis_units),
        "h": opts.h,
        "phase": opts.phase,
    }
    cache = opts.cache or out / "cache"
    field = Field(opts.field, cache, opts.jobs)
    ct = CTStore(opts.ct, cache, opts.jobs, opts.sparse_ct)
    budget = CacheBudget([field, ct], opts.cache_gib)
    meta = field.meta["attributes"]
    fail_unless(
        meta["scroll"] == "PHerc1447"
        and meta["scan_id"] == "20250521151220"
        and meta["variant"] == "wsm_fibres_r14_huber"
        and meta["ct_voxel_um"] == PITCH
        and np.array_equal(ct.shape, [24297, 8343, 8343]),
        "incorrect dataset",
    )
    if (
        opts.index
        and opts.index.resolve() == BASE / "field_wsm_fibres.zarr.chunk_minmax_v1.bin"
    ):
        fail_unless(
            digest(opts.index)
            == "57c4f0789dea216cb708ca1f9b44916cf0c7207c14afa7b7c4636b518e677313",
            "backup index checksum mismatch",
        )
    index = read_index(opts.index, field, opts.index_meta) if opts.index else None
    scope = "one" if opts.only else "all"
    settings = {
        "schema": "native-guarded-E24-E21-v2",
        "paired_E24": not opts.control and not opts.smooth_only,
        "common_smoothing": not opts.control,
        "field": field.url,
        "field_meta": field.metadata_sha,
        "ct": ct.url,
        "ct_meta": ct.metadata_sha,
        "turn": turn,
        "axis_sha": digest(opts.axis),
        "guide_sigma": opts.sigma,
        "minimum_faces": opts.min_faces,
        "sheet_step": opts.sheet_step,
        "index": digest(opts.index) if opts.index else None,
        "levels": opts.levels,
        "halo": opts.halo,
        "sparse_ct": opts.sparse_ct,
        "max_sites": opts.max_sites,
        "retain_cli": opts.retain_cli,
        "pack": opts.pack,
        "cli": digest(opts.cli),
        "only": opts.only,
        "libraries": {
            k: digest(os.environ[k])
            for k in ["WF_SURFACE_CUDA_LIBRARY", "WF_SLIM_LIBRARY"]
            if os.environ.get(k)
        },
        "code": {
            k: digest(BASE / k)
            for k in [
                "fullrun.py",
                "e24_apply.py",
                "experiment24.py",
                "solve.py",
                "surface24.py",
                "budget.py",
                "pack.py",
                "native_sources.py",
                "native_e21.py",
                "native.so",
                "patch_strips.cpp",
                "audit.cpp",
                "sweep.py",
                "boundary.so",
                "sweep.cpp",
            ]
        },
    }
    signature = sha(encode(settings))
    path = out / "settings.json"
    if path.exists():
        fail_unless(
            digest(path) == signature,
            "settings changed, choose a fresh output directory",
        )
    else:
        atomic(path, encode(settings))
    plans = [
        (coord, todo)
        for coord, todo in candidates(
            field, turn, opts.levels, opts.halo, index, opts.sheet_step
        )
        if not opts.only or coord == tuple(opts.only)
    ]
    fail_unless(plans, "empty plan")
    print(
        f"scope={scope} blocks={len(plans)} candidates={sum(bool(k) for _, k in plans)}",
        flush=True,
    )
    if opts.action == "plan":
        counts = {}
        for lv in opts.levels:
            rows = [coord for coord, task in plans if lv in task]
            direct = (
                sum(
                    may_cross(
                        float(index[c]["lo"]),
                        float(index[c]["hi"]),
                        lv,
                        turn,
                        opts.sheet_step,
                    )
                    for c, _ in plans
                )
                if index is not None
                else None
            )
            counts[str(lv)] = {
                "direct": direct,
                "with_halo": len(rows),
                "z_layers": len({c[0] for c in rows}),
            }
        plan = {
            "scope": scope,
            "blocks": len(plans),
            "shape_zyx": field.shape.tolist(),
            "chunks_zyx": field.chunk.tolist(),
            "lattice_zyx": field.dims.tolist(),
            "guarded_union": sum(bool(k) for _, k in plans),
            "h": opts.h,
            "phase": opts.phase,
            "sheet_step": opts.sheet_step,
            "halo": opts.halo,
            "counts": counts,
            "axis_points": len(turn["umbilicus"]),
            "metadata_sha256": field.metadata_sha,
            "index_sha256": settings["index"],
            "axis_sha256": settings["axis_sha"],
            "index_local_zarr_sha256": Path(opts.index).read_bytes()[80:144].decode()
            if opts.index
            else None,
            "ct_meta_sha256": ct.metadata_sha,
            "geometry_executed": False,
        }
        print(json.dumps(plan), flush=True)
        atomic(out / "plan_summary.json", encode(plan))
        atomic(
            out / "plan.jsonl",
            b"".join((json.dumps([c, k]) + "\n").encode() for c, k in plans),
        )
        return
    if opts.action == "run":
        for i, (key, todo) in enumerate(plans):
            if not todo or i % opts.workers != opts.rank:
                continue
            folder = out / identifier(key)
            if previous(folder, signature):
                continue
            fail_unless(not folder.exists(), f"incomplete output {folder}")
            stage = Path(
                tempfile.mkdtemp(dir=out, prefix=".partial-" + folder.name + "-")
            )
            try:
                result = run_block(stage, key, todo, field, ct, turn, opts, signature)
                stage.rename(folder)
                budget.trim()
            except BaseException:
                print(f"failed block {key}, see {stage}", flush=True)
                raise
            progress = {k: v["status"] for k, v in result["levels"].items()}
            print(f"{i + 1}/{len(plans)} {folder.name} {progress}", flush=True)
        if opts.workers > 1:
            return
    summarize(out, plans, signature, scope, opts.levels)


if __name__ == "__main__":
    main()
