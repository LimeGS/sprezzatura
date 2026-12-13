"""Sample and index bounded fibre pairs in the observation frame."""

import io
import itertools
import json
import sys

import numpy as np


from .field_orientation import map_axes


def spline_samples(points, low, high, step):
    """Clip each supported edge, then sample inside the block, including free nodes."""
    start = points[:-1]
    delta = np.diff(points, axis=0)
    near = np.divide(low - start, delta, out=np.full_like(start, -np.inf), where=delta != 0)
    far = np.divide(high - start, delta, out=np.full_like(start, np.inf), where=delta != 0)
    enter = np.maximum(0, np.minimum(near, far).max(1))
    leave = np.minimum(1, np.maximum(near, far).min(1))
    valid = (leave > enter) & np.all((delta != 0) | ((start >= low) & (start <= high)), axis=1)
    for i in np.flatnonzero(valid):
        a = np.clip(start[i] + enter[i] * delta[i], low, high)
        b = np.clip(start[i] + leave[i] * delta[i], low, high)
        length = np.linalg.norm(b - a)
        if length:
            yield np.linspace(a, b, max(1, int(np.ceil(length / step))) + 1)


def spline_pairs(points, low, high, step, *, max_pairs=None):
    """Batch short edges; preserve scalar norm/linspace for sensitive lengths."""
    start = points[:-1]
    delta = np.diff(points, axis=0)
    near = np.divide(low - start, delta, out=np.full_like(start, -np.inf), where=delta != 0)
    far = np.divide(high - start, delta, out=np.full_like(start, np.inf), where=delta != 0)
    enter = np.maximum(0, np.minimum(near, far).max(1))
    leave = np.minimum(1, np.maximum(near, far).min(1))
    valid = (leave > enter) & np.all((delta != 0) | ((start >= low) & (start <= high)), axis=1)
    indices = np.flatnonzero(valid)
    a = np.clip(start[indices] + enter[indices, None] * delta[indices], low, high)
    b = np.clip(start[indices] + leave[indices, None] * delta[indices], low, high)
    difference = abs(b - a)
    # A generous margin keeps near-step and underflow rounding on the old path.
    short = (difference.sum(1) <= step / 2) & (
        difference.max(1, initial=0) > np.sqrt(np.finfo(difference.dtype).tiny)
    )
    counts = short.astype(np.int64)
    long = {}
    total = int(short.sum())
    if max_pairs is not None and total > max_pairs:
        from field_runtime import ResourceUnavailable

        raise ResourceUnavailable("CPU pair preparation exceeds its slot")
    for i in np.flatnonzero(~short):
        length = np.linalg.norm(b[i] - a[i])
        if length:
            count = max(1, int(np.ceil(length / step)))
            total += count
            if max_pairs is not None and total > max_pairs:
                from field_runtime import ResourceUnavailable

                raise ResourceUnavailable("CPU pair preparation exceeds its slot")
            counts[i] = count
            long[i] = count
    pairs = np.linspace(a[short], b[short], 2, axis=1)
    offsets = np.r_[0, np.cumsum(counts)]
    left = np.empty((offsets[-1], 3), dtype=pairs.dtype)
    right = np.empty_like(left)
    left[offsets[:-1][short]] = pairs[:, 0]
    right[offsets[:-1][short]] = pairs[:, 1]
    for i, count in long.items():
        samples = np.linspace(a[i], b[i], count + 1)
        left[offsets[i] : offsets[i + 1]] = samples[:-1]
        right[offsets[i] : offsets[i + 1]] = samples[1:]
    return left, right


def global_pair_constraints(db, meta, fibres, geometry, maps, shape, weight, cache_bytes=0):
    """One box-independent pair set over the whole grid, for multi-block solves.

    The ordinary provider samples and clips fibre pairs to each block crop, so the
    union of block problems is not the global problem and cut pairs never reach the
    coarse level: a two-level sweep then stalls. These rows are restricted per crop by
    the core, which moves exterior terms into targets and reports them to the coarse
    space. On a single block they equal the ordinary rows.
    """
    from constraint_templates import StencilConstraints

    lo, hi = np.zeros(3, np.int64), np.asarray(shape, np.int64)
    pairs = _pair_points(db, meta, fibres, geometry, maps, lo, hi)
    if pairs is None:
        return None
    return StencilConstraints.pairs(
        *pairs,
        geometry["origin_xyz"],
        geometry["spacing_xyz"],
        tuple(int(n) for n in shape),
        weight=weight,
        cache_bytes=cache_bytes,
        spatial_index_bytes=pair_index_bytes(len(pairs[0])),
    )


def _global_pair_catalog(meta, fibres):
    """Global pairs come from the on-disk catalog where curves are read in id order."""
    return meta["prediction"] == "qual-v2" or bool(fibres.get("spatial_index"))


def pair_index_bytes(count, available=None):
    """Spatial index budget for ``count`` global pairs, or 0 when it would not fit.

    Without the index every block restriction scans all pair rows of the grid, twice per
    sweep, which dominated two-level sweeps. The core admits the index when the budget
    covers its construction workspace (64 bytes per stencil slot, 16 slots per pair) and
    retains 16 bytes per nonzero slot; it does not change the rows or the field.
    """
    from field_memory import available_memory

    need = 4096 + int(count) * 16 * 64
    if available is None:
        available = available_memory()[0]
    if available is not None and need > available // 4:
        print(
            f"[field] WARNING: the pair index needs {need >> 20} MiB; blocks scan all pairs",
            file=sys.stderr,
            flush=True,
        )
        return 0
    return need


def _report_long_pairs(summary, *, coarse, block_checkpoints, available=None):
    """Log what the long same-fibre pairs are and refuse a run that has none.

    A run whose chains are all shorter than the smallest lag would be the short-pair run
    under an identity that claims long pairs, and an experiment on it would show nothing.
    """
    from field_memory import available_memory

    from .long_pairs import COARSE_BYTES_PER_PAIR

    def say(text):
        print(f"[field] {text}", file=sys.stderr, flush=True)

    lengths = summary["chain_length_um"]
    if not summary["count"]:
        raise ValueError(
            "fibre_long_lags_um produced no pairs: longest chain is "
            f"{lengths['max']:.6g} um ({summary['chains']} chains, "
            f"{sum(summary['dropped_outside'])} pairs outside the grid, "
            f"{sum(summary['dropped_short_chord'])} with a chord below the grid spacing)"
        )
    say(
        f"long fibre pairs: {summary['count']} from {summary['chains']} chains "
        f"(length max {lengths['max']:.6g} um, median {lengths['median']:.6g} um)"
    )
    for i, lag in enumerate(summary["lags_um"]):
        say(
            f"long fibre pairs, lag {lag:g} um: {summary['count_by_lag'][i]} pairs, "
            f"{summary['chains_reaching_lag'][i]} chains reach it, "
            f"{summary['dropped_outside'][i]} outside the grid, "
            f"{summary['dropped_short_chord'][i]} short chords"
        )
        if not summary["count_by_lag"][i]:
            say(f"WARNING: lag {lag:g} um produced no long fibre pairs")
    if coarse:
        need = summary["count"] * COARSE_BYTES_PER_PAIR
        if available is None:
            available = available_memory()[0]
        say(f"long fibre pairs may add about {need >> 20} MiB to the coarse operator")
        if available is not None and need > available // 4:
            say(
                "WARNING: the coarse operator with long fibre pairs may not fit in memory; "
                "use fewer lags"
            )
    if block_checkpoints:
        say(
            "WARNING: long fibre pairs with block checkpoints read far chunks from disk at "
            "every block; slow, not wrong"
        )


def _long_pairs_pinned(run, identity):
    """Whether a field checkpoint pins the long pairs; refuse one made with other pairs.

    Called before the catalog is built or opened, so a refused resume writes nothing into
    the run and never meets the catalog's own "remove" advice, which would have a valid
    run's catalog deleted.
    """
    path = run / "field/CHECKPOINT.json"
    if not path.exists():
        return False
    saved = json.loads(path.read_bytes())["identity"].get("source_identity", {})
    grid = ("origin_xyz", "spacing_xyz", "shape_zyx")
    asked = json.loads(json.dumps(identity, allow_nan=False))
    found = dict(saved.get("fibre_long_pairs") or {})
    found.pop("catalog_sha256", None)
    if (
        found != asked["fibre_long_pairs"]
        or saved.get("fibres") != asked["fibres"]
        or any(saved.get("geometry", {}).get(k) != asked["geometry"][k] for k in grid)
    ):
        raise ValueError(
            "checkpoint identity differs: this run's field was solved with "
            + (f"long fibre pairs {found}" if found else "no long fibre pairs")
            + f", not {asked['fibre_long_pairs']}, or with other fibres or another grid; "
            "use the run's own settings or a new run directory"
        )
    return True


def _pair_points(db, meta, fibres, geometry, maps, lo, hi, *, max_pairs=None, stop=None):
    """Fibre pair endpoints (XYZ) sampled inside the box ``lo..hi``, or None."""
    block_origin = np.asarray(geometry["origin_xyz"]) + lo[::-1] * geometry["spacing_xyz"]
    block_shape = hi - lo
    block_upper = block_origin + (block_shape[::-1] - 1) * geometry["spacing_xyz"]
    a = []
    b = []
    count = 0
    if meta["prediction"] == "qual-v2" or fibres.get("spatial_index"):
        rows = db.execute(
            "SELECT c.points FROM curve_bounds b JOIN curves c ON c.id=b.id "
            "WHERE b.max_x>=? AND b.min_x<=? AND b.max_y>=? AND b.min_y<=? "
            "AND b.max_z>=? AND b.min_z<=? ORDER BY c.id",
            tuple(v for pair in zip(block_origin, block_upper) for v in pair),
        )
    else:
        axes = map_axes(meta, geometry, lo, hi)
        keys = itertools.product(
            *(range(int(axis[0]) // maps.chunk, int(axis[-1]) // maps.chunk + 1) for axis in axes)
        )
        rows = (
            row
            for key in keys
            for row in db.execute(
                "SELECT points FROM curves WHERE tile=?", ("_".join(map(str, key)),)
            )
        )
    for (raw,) in rows:
        if stop and stop():
            raise InterruptedError("CPU preparation stopped")
        if max_pairs is not None and len(raw) > (max_pairs + 1) * 24 + 4096:
            from field_runtime import ResourceUnavailable

            raise ResourceUnavailable("CPU curve exceeds its preparation slot")
        points = np.load(io.BytesIO(raw), allow_pickle=False)
        if max_pairs is not None and (
            not isinstance(points, np.ndarray)
            or points.ndim != 2
            or points.shape[1] != 3
            or points.dtype not in (np.float32, np.float64)
            or not np.isfinite(points).all()
        ):
            raise ValueError("CPU curve must contain finite float32/float64 XYZ points")
        if meta["prediction"] == "qual-v2" or fibres.get("spatial_index"):
            left, right = spline_pairs(
                points,
                block_origin,
                block_upper,
                min(geometry["spacing_xyz"]),
                max_pairs=None if max_pairs is None else max_pairs - count,
            )
        else:
            points = points[::3]
            if len(points) < 2:
                continue
            inside = ((points >= block_origin) & (points <= block_upper)).all(1)
            valid = inside[:-1] & inside[1:]
            left, right = points[:-1][valid], points[1:][valid]
        count += len(left)
        if max_pairs is not None and count > max_pairs:
            from field_runtime import ResourceUnavailable

            raise ResourceUnavailable("CPU constraint rows exceed their preparation slot")
        if len(left):
            a.append(left)
            b.append(right)
    if not a:
        return None
    return np.concatenate(a), np.concatenate(b)
