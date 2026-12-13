"""Bound and split AFV archives in the physical frame of a scroll."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .util import file_sha


AFV_APPLICATION_ID = 1447249475


def _afv_geometry_and_bounds(afv, geometry_path=None):
    import sqlite3

    afv = Path(afv).resolve()
    source_sha = file_sha(afv)
    uri = afv.as_uri() + "?mode=ro&immutable=1"
    src = sqlite3.connect(uri, uri=True)
    try:
        if src.execute("PRAGMA application_id").fetchone() != (AFV_APPLICATION_ID,):
            raise ValueError("not an AFV v1 file")
        header = {k: v for k, v in src.execute("SELECT key,value FROM metadata")}
        frame = json.loads(header.get("frame", "{}"))
        geom = (
            json.loads(Path(geometry_path).expanduser().resolve().read_text())
            if geometry_path is not None
            else None
        )
        origin_raw = (
            frame["origin_xyz_um"]
            if "origin_xyz_um" in frame
            else (geom or {}).get("origin_xyz_um")
        )
        spacing_raw = (
            frame["spacing_xyz_um"]
            if "spacing_xyz_um" in frame
            else (geom or {}).get("spacing_xyz_um")
        )
        if origin_raw is None or spacing_raw is None:
            raise ValueError(
                "splitting needs an AFV with an embedded µm frame or --fibres-geometry"
            )
        origin = np.asarray(origin_raw, float)
        spacing = np.asarray(spacing_raw, float)
        if (
            origin.shape != (3,)
            or spacing.shape != (3,)
            or not (
                np.isfinite(origin).all() and np.isfinite(spacing).all() and (spacing > 0).all()
            )
        ):
            raise ValueError(
                "splitting needs an AFV with an embedded µm frame or --fibres-geometry"
            )
        schema = [
            sql
            for (name, sql) in src.execute(
                "SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid"
            )
            if not name.startswith("block_bounds_")
        ]
        has_bounds = any("block_bounds" in s for s in schema)
        # Bounds come from the block points themselves, not the stored fibre columns.
        extent = {}
        for fid, raw in src.execute("SELECT fiber_id,points FROM blocks"):
            points = np.frombuffer(raw, dtype="<f8").reshape(-1, 3)
            low, high = points.min(0), points.max(0)
            if fid in extent:
                extent[fid] = (np.minimum(extent[fid][0], low), np.maximum(extent[fid][1], high))
            else:
                extent[fid] = (low, high)
        bounds = np.array(
            [
                (fid, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
                for fid, (lo, hi) in sorted(extent.items())
            ],
            dtype=np.float64,
        ).reshape(-1, 7)
        if not np.isfinite(bounds).all():
            raise ValueError("nonfinite AFV block points")
        page_size = src.execute("PRAGMA page_size").fetchone()[0]
    finally:
        src.close()
    return dict(
        afv=afv,
        uri=uri,
        source_sha=source_sha,
        origin=origin,
        spacing=spacing,
        schema=schema,
        has_bounds=has_bounds,
        bounds=bounds,
        page_size=page_size,
    )


def _afv_box_supported(info, lo_um, hi_um, margin_um):
    bounds = info["bounds"]
    if not len(bounds):
        return False
    origin, spacing = info["origin"], info["spacing"]
    lo = (np.asarray(lo_um) - margin_um - origin) / spacing
    hi = (np.asarray(hi_um) + margin_um - origin) / spacing
    pick = (
        (bounds[:, 2] >= lo[0]) & (bounds[:, 1] <= hi[0])
        & (bounds[:, 4] >= lo[1]) & (bounds[:, 3] <= hi[1])
        & (bounds[:, 6] >= lo[2]) & (bounds[:, 5] <= hi[2])
    )  # fmt: skip
    return bool(pick.any())


def split_afv(afv, boxes, out_dir, margin_um, *, geometry_path=None, precomputed=None):
    """Write one AFV per tile with every fibre whose stored bounds touch its µm box.

    ``boxes`` maps tile id to (lo_xyz_um, hi_xyz_um). Fibres are copied whole with their
    blocks, bounds index and original metadata, so ``run`` still clips them exactly to
    its ROI; only the per-tile scan of the full scroll AFV is avoided. Counts in the
    copied header are updated and a ``scroll_split`` provenance key is added.
    """
    import sqlite3

    info = (
        precomputed
        if precomputed is not None
        else _afv_geometry_and_bounds(afv, geometry_path=geometry_path)
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    origin, spacing = info["origin"], info["spacing"]
    bounds = info["bounds"]
    schema = info["schema"]
    has_bounds = info["has_bounds"]
    page_size = info["page_size"]
    source_sha = info["source_sha"]
    uri = info["uri"]
    counts = {}
    for tile_id, (lo_um, hi_um) in boxes.items():
        lo = (np.asarray(lo_um) - margin_um - origin) / spacing
        hi = (np.asarray(hi_um) + margin_um - origin) / spacing
        pick = (
            (bounds[:, 2] >= lo[0]) & (bounds[:, 1] <= hi[0])
            & (bounds[:, 4] >= lo[1]) & (bounds[:, 3] <= hi[1])
            & (bounds[:, 6] >= lo[2]) & (bounds[:, 5] <= hi[2])
        )  # fmt: skip
        ids = bounds[pick, 0].astype(np.int64)
        target = out_dir / f"{tile_id}.afv"
        partial = out_dir / f".{tile_id}.afv.partial"
        partial.unlink(missing_ok=True)
        dst = sqlite3.connect(str(partial), uri=True)
        try:
            dst.execute(f"PRAGMA page_size={int(page_size)}")
            dst.execute("PRAGMA journal_mode=OFF")
            dst.execute("ATTACH DATABASE ? AS src", (uri,))
            for sql in schema:
                dst.execute(sql)
            dst.execute("CREATE TEMP TABLE pick(id INTEGER PRIMARY KEY)")
            dst.executemany("INSERT INTO pick VALUES (?)", ((int(i),) for i in ids))
            dst.execute("INSERT INTO metadata SELECT * FROM src.metadata")
            dst.execute("INSERT INTO fibers SELECT f.* FROM src.fibers f JOIN pick USING(id)")
            dst.execute(
                "INSERT INTO blocks SELECT b.* FROM src.blocks b "
                "JOIN pick p ON p.id=b.fiber_id ORDER BY b.id"
            )
            if has_bounds:
                dst.execute(
                    "INSERT INTO block_bounds SELECT bb.* FROM src.block_bounds bb "
                    "JOIN blocks b ON b.id=bb.id"
                )
            fibres, points = dst.execute(
                "SELECT count(*),coalesce(sum(point_count),0) FROM fibers"
            ).fetchone()
            blocks = dst.execute("SELECT count(*) FROM blocks").fetchone()[0]
            for key, value in (
                ("fiber_count", fibres),
                ("point_count", points),
                ("block_count", blocks),
                (
                    "scroll_split",
                    dict(
                        parent_sha256=source_sha,
                        tile=tile_id,
                        box_xyz_um=[list(map(float, lo_um)), list(map(float, hi_um))],
                        margin_um=margin_um,
                        rule="whole fibres whose stored bounds intersect the box",
                    ),
                ),
            ):
                dst.execute(
                    "INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, json.dumps(value))
                )
            dst.commit()
            dst.execute("DETACH DATABASE src")
            dst.execute(f"PRAGMA application_id={AFV_APPLICATION_ID}")
            dst.execute("PRAGMA user_version=1")
            dst.commit()
        finally:
            dst.close()
        os.replace(partial, target)
        counts[tile_id] = dict(path=str(target), fibres=int(fibres), blocks=int(blocks))
    return counts
