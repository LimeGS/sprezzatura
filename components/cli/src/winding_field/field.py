"""Automatic observation orientation, bounded fibre constraints and core solves."""

import json
import math
import sys
import time
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import torch

from block_solver import solve_blocks
from field_constraints import combine_constraints, pair_constraints
from field_store import BlockStore
from .surface_sources import FieldSource, chunk_cache_floor
from .artifacts import Tiles
from .config import (
    fibre_long_pairs,
    field_geometry,
    native_field_identity,
    validate_field_cpu,
    validate_field_kernel,
)
from .util import atomic_json, digest, file_sha

from .field_orientation import (
    calibration as calibration,
    finish_calibration as finish_calibration,
    coordinates as coordinates,
    _sheet_margin as _sheet_margin,
    sheet_inconsistent as sheet_inconsistent,
    oriented as oriented,
    _orientation_receipt as _orientation_receipt,
    initial_field as initial_field,
    map_axes as map_axes,
    ORIENTATION_MIN_DOT as ORIENTATION_MIN_DOT,
    PRIOR_GRADIENT_MIN_DENSITY as PRIOR_GRADIENT_MIN_DENSITY,
    FIELD_ORIENTATIONS as FIELD_ORIENTATIONS,
    SHEET_CHECK_RADII as SHEET_CHECK_RADII,
    SHEET_CHECK_DIRECTIONS as SHEET_CHECK_DIRECTIONS,
    SHEET_CHECK_MAX_DISAGREEMENT as SHEET_CHECK_MAX_DISAGREEMENT,
    SHEET_CHECK_MIN_PROBES as SHEET_CHECK_MIN_PROBES,
    RADIAL_FALLBACK_WARNING as RADIAL_FALLBACK_WARNING,
    ORIENTATION_CLASSES as ORIENTATION_CLASSES,
)
from .field_pairs import (
    spline_samples as spline_samples,
    spline_pairs as spline_pairs,
    global_pair_constraints as global_pair_constraints,
    _global_pair_catalog as _global_pair_catalog,
    pair_index_bytes as pair_index_bytes,
    _report_long_pairs as _report_long_pairs,
    _long_pairs_pinned as _long_pairs_pinned,
    _pair_points as _pair_points,
)
from .field_provider import (
    _native_combined as _native_combined,
    _CombinedStencilProvider as _CombinedStencilProvider,
)
from .field_plan import (
    memory_plan as memory_plan,
    block_options as block_options,
    MEMORY_TIERS as MEMORY_TIERS,
)


def _owned_chunks(
    run,
    order,
    chunk,
    shape,
    identity,
    maps,
    meta,
    cal,
    prior=None,
    sheet=None,
    orientation=None,
):
    """Chunks with supported observations, cached in the run for resumes."""
    from .field_prior import owned_chunks

    geometry = identity["geometry"]
    key = dict(maps=identity["maps"], geometry=geometry, chunk=chunk)
    if "orientation" in identity:
        key["orientation"] = identity["orientation"]
    path = run / "FIELD_SCOPE.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["key"] == key:
            return [tuple(k) for k in saved["owned"]]

    def supported(lo, hi):
        return bool(
            sample_prior(
                maps, meta, geometry, cal, lo, hi, prior, sheet=sheet, orientation=orientation
            )[2].any()
        )

    owned = owned_chunks(order, chunk, shape, supported)
    if not owned:
        raise ValueError("no field chunk has supported observations")
    atomic_json(path, dict(key=key, owned=[list(k) for k in owned]))
    return owned


def sample_prior(
    maps,
    meta,
    geometry,
    cal,
    lo,
    hi,
    prior=None,
    stats=None,
    sheet=None,
    orientation=None,
):
    """Oriented observations on field nodes ``lo..hi``; ``prior``, ``stats`` and ``sheet``
    as in ``oriented`` (stats count map nodes when the maps and field grids differ)."""
    names = ("normals", "density", "support")
    if all(geometry[k] == meta[k] for k in ("origin_xyz", "spacing_xyz", "shape_zyx")):
        data = maps.read_many(names, lo, hi)
        xyz = coordinates(lo, hi, meta)
        return oriented(data, xyz, cal, prior, stats, sheet, (lo, meta), orientation=orientation)

    def transform(data, start):
        hi = start + data["support"].shape
        target, weights, valid = oriented(
            data,
            coordinates(start, hi, meta),
            cal,
            prior,
            stats,
            sheet,
            (start, meta),
            orientation=orientation,
        )
        return dict(target=target, weights=weights, support=valid)

    data = maps.sample(names, map_axes(meta, geometry, lo, hi), transform)
    valid = data["support"]
    data["target"][~valid] = 0
    data["weights"][~valid] = 1e-3
    return data["target"], data["weights"], valid


def open_field(run, support_policy="observed"):
    """A completed field run's checkpoint; ``support_policy`` "observed" (default) admits
    observed nodes, "stored" every stored node."""
    run = Path(run)
    meta = json.loads((run / "FIELD.json").read_bytes())
    descriptor = dict(
        kind="chunks",
        path=str((run / "field/CHECKPOINT.json").resolve()),
        sha256=meta["checkpoint_sha256"],
        support_policy=support_policy,
    )
    # Retain at least one decoded chunk so a field stored as a few large blocks is not
    # decoded again for every read; affects memory only.
    floor = chunk_cache_floor(descriptor, meta["geometry"])
    return FieldSource(descriptor, meta["geometry"], cache_bytes=max(64 << 20, floor))


def _constraint_rows(
    db, meta, fibres, geometry, maps, lo, hi, weight, *, max_pairs=None, stop=None, native=False
):
    """Immutable ordinary-provider rows; no live field or exterior targets."""
    pairs = _pair_points(db, meta, fibres, geometry, maps, lo, hi, max_pairs=max_pairs, stop=stop)
    if pairs is None:
        return None
    block_origin = np.asarray(geometry["origin_xyz"]) + lo[::-1] * geometry["spacing_xyz"]
    if native:
        from constraint_templates import StencilConstraints
        from sprezzatura.restrict import restrict

        archive = StencilConstraints.pairs(
            *pairs, block_origin, geometry["spacing_xyz"], tuple(hi - lo), weight=weight
        )

        def no_exterior(_):
            raise ValueError("local fibre pairs requested an exterior node")

        return restrict(archive, (0, 0, 0), archive.shape, no_exterior)
    return pair_constraints(
        *pairs, block_origin, geometry["spacing_xyz"], tuple(hi - lo), weight=weight
    )


def solve(run, config, stop=None, *, sweep_target=None, convergence=None):
    validate_field_cpu(config, convergence=convergence is not None)
    from .field_advice import observer_options, require_observer, record_verification, finish

    if type(config.get("field_advice", False)) is not bool:
        raise ValueError("field_advice must be boolean")
    if config.get("field_advice"):
        require_observer()
    budget = config.get("prepared_cache_bytes", 0)
    if type(budget) is not int or budget < 0:
        raise ValueError("prepared_cache_bytes must be a nonnegative integer")
    constraint_budget = config.get("constraint_cache_bytes", 0)
    if type(constraint_budget) is not int or constraint_budget < 0:
        raise ValueError("constraint_cache_bytes must be a nonnegative integer")
    observation_budget = config.get("observation_cache_bytes", 0)
    if type(observation_budget) is not int or observation_budget < 0:
        raise ValueError("observation_cache_bytes must be a nonnegative integer")
    field_cache_bytes = config.get("field_cache_bytes", 64 << 20)
    if type(field_cache_bytes) is not int or field_cache_bytes < 0:
        raise ValueError("field_cache_bytes must be a nonnegative integer")
    preconditioner = config.get("preconditioner", "jacobi")
    if preconditioner not in ("jacobi", "amg"):
        raise ValueError("block workflows require preconditioner='jacobi' or 'amg'")
    kernel = config.get("field_kernel", "eager")
    if "field_dtype" in config and kernel != "native":
        raise ValueError("--field-dtype requires --field-kernel native")
    validate_field_kernel(
        kernel,
        preconditioner,
        budget,
        config.get("field_dtype", "float64"),
        devices=config.get("field_local_devices") or [config.get("device", "cpu")],
    )
    native_solver = native_field_identity(config)
    status_policy = config.get("field_status_policy", "all")
    if status_policy not in ("all", "checkpoints"):
        raise ValueError("field_status_policy must be all or checkpoints")
    run = Path(run)
    meta = json.loads((run / "PREPARED.json").read_bytes())
    fibres = json.loads((run / "FIBRES.json").read_bytes())
    bounded = meta.get("bounded_preparation", False)
    if config.get("field_cpu_workers", 0) and bounded:
        raise ValueError("CPU preparation pool supports only ordinary static providers")
    maps = Tiles(run / ("coarse/maps" if bounded else "maps"), readonly=convergence is not None)
    if (
        maps.identity() != meta["tiles_sha256"]
        or file_sha(run / "fibres/fibres.sqlite") != fibres["sha256"]
    ):
        raise ValueError("prepared maps or fibres changed")
    cal = meta["calibration"] if bounded else calibration(maps, meta)
    inherited = None
    if config.get("field_prior_calibration") == "inherit":
        # A tile's own ROI centroid is not the scroll centre: radial orientation from it
        # flips normals across the tile and against the coarse. Use the prior's calibration.
        source = Path(config["field_prior"]).expanduser() / "CALIBRATION.json"
        if not source.is_file():
            raise ValueError("field prior has no CALIBRATION.json to inherit")
        cal = json.loads(source.read_bytes())
        inherited = file_sha(source)
    atomic_json(run / "CALIBRATION.json", cal)
    geometry = field_geometry(meta, None if bounded else config.get("field_spacing_um"))
    geometry.update(voxel_um=1.0, sheet_step=1.0)
    shape = tuple(geometry["shape_zyx"])
    chunk = config.get("field_chunk", 64)
    if type(chunk) is not int or chunk < 4:
        raise ValueError("field chunk must be at least 4")
    identity = dict(
        maps=meta["tiles_sha256"],
        fibres=fibres["sha256"],
        geometry=geometry,
        calibration=cal,
        fibre_weight=config.get("fibre_weight", 1.0),
        algorithm="physical-trilinear-prior-v2",
    )
    if inherited is not None:
        identity["calibration_source"] = dict(kind="field_prior", sha256=inherited)
    # Experimental long same-fibre pairs: absent unless asked for, so other runs keep their
    # identity. Everything that would drop or misread such a pair is refused here.
    long_spec = fibre_long_pairs(config)
    if long_spec is not None:
        from . import long_pairs

        if bounded or convergence is not None:
            raise ValueError(
                "fibre_long_lags_um is not supported with bounded preparation or field-converge"
            )
        if fibres.get("coordinates") != "XYZ micrometres":
            raise ValueError("fibre_long_lags_um requires fibres recorded in XYZ micrometres")
        if not _global_pair_catalog(meta, fibres):
            raise ValueError(
                "fibre_long_lags_um requires imported or qual-v2 fibres (spatial index)"
            )
        identity["fibre_long_pairs"] = long_pairs.field_identity(*long_spec)
        long_pinned = _long_pairs_pinned(run, identity)
    default_orientation = (
        "tile-sync" if meta.get("surface_method") == "winding-surface" else "radial"
    )
    orientation = config.get("field_orientation", default_orientation)
    orientation_sheet = None
    if orientation not in FIELD_ORIENTATIONS:
        raise ValueError("field_orientation must be " + " or ".join(FIELD_ORIENTATIONS))
    if orientation == "tile-sync":
        if meta.get("surface_method") != "winding-surface":
            raise ValueError("field_orientation tile-sync requires winding-surface observations")
        identity["orientation"] = dict(
            rule="tile-sync-v1",
            winding_surface_sha256=file_sha(run / "WINDING_SURFACE.json"),
        )
    if orientation == "prior-gradient":
        if bounded or not config.get("field_prior"):
            raise ValueError(
                "field_orientation prior-gradient requires field_prior and ordinary preparation"
            )
        # Only recorded when not radial, so radial runs keep their identity and resume.
        # v2: the gradient reads the prior's stored values (v1 required observed corners).
        identity["orientation"] = dict(
            rule="prior-gradient-central-v2",
            prior_values="stored-finite",
            min_dot=ORIENTATION_MIN_DOT,
            min_gradient_per_density=PRIOR_GRADIENT_MIN_DENSITY,
            fallback="radial",
        )
        share = config.get("field_orientation_max_disagreement")
        least = config.get("field_orientation_min_probes")
        orientation_sheet = dict(
            max_disagreement=float(SHEET_CHECK_MAX_DISAGREEMENT if share is None else share),
            min_probes=SHEET_CHECK_MIN_PROBES if least is None else least,
        )
        probes = len(SHEET_CHECK_RADII) * SHEET_CHECK_DIRECTIONS
        if not 0 <= orientation_sheet["max_disagreement"] <= 1:
            raise ValueError("field_orientation_max_disagreement must be from 0 to 1")
        if type(orientation_sheet["min_probes"]) is not int or not (
            0 <= orientation_sheet["min_probes"] <= probes
        ):
            raise ValueError(f"field_orientation_min_probes must be an integer from 0 to {probes}")
        if least is not None and orientation_sheet["max_disagreement"] >= 1:
            raise ValueError(
                "field_orientation_min_probes requires field_orientation_max_disagreement below 1"
            )
        if orientation_sheet["max_disagreement"] < 1:
            # v3: also drop prior-signed nodes the prior contradicts along their own sheet.
            # A share of 1, the default, flags nothing and keeps the v2 identity, so v2 runs
            # resume; a v3 run resumes only with its share given again.
            identity["orientation"].update(
                rule="prior-gradient-central-v3",
                sheet_check=dict(
                    rule="tangent-probes-v1",
                    radii_nodes=list(SHEET_CHECK_RADII),
                    directions=SHEET_CHECK_DIRECTIONS,
                    **orientation_sheet,
                ),
            )
        else:
            orientation_sheet = None
    elif any(
        config.get(k) is not None
        for k in ("field_orientation_max_disagreement", "field_orientation_min_probes")
    ):
        raise ValueError("the orientation sheet check requires field_orientation prior-gradient")
    model_stencil = None
    model_audit = None
    if meta.get("surface_method") == "winding-surface":
        from . import winding_surface

        model_stencil, model_audit = winding_surface.model_constraints(run, geometry, config)
        identity["winding_model_constraints"] = model_audit
    pair_provider = None
    if bounded or convergence is not None:
        from .bounded_constraints import build, PairCatalog

        status = build(
            run / "pairs",
            run / "fibres/fibres.sqlite",
            fibres["sha256"],
            geometry,
            weight=identity["fibre_weight"],
            quota_bytes=config.get("bounded_bytes", 12 << 30) // 8,
            reserve_bytes=config.get("reserve_bytes", 0),
            stop=stop,
        )
        if status == "PAUSED":
            maps.close()
            return dict(status="PAUSED")
        pair_provider = PairCatalog(
            run / "pairs", geometry, cache_bytes=config.get("constraint_cache_bytes", 0)
        )
        identity.update(
            algorithm="global-arclength-pairs-coarse-prior-v1",
            pairs=file_sha(run / "pairs/PAIRS.json"),
        )
        if convergence is not None:
            identity.update(
                algorithm="global-arclength-pairs-coarse-prior-v1"
                if bounded
                else "global-arclength-pairs-full-prior-v1",
                mode="automatic-convergence-v1",
            )
    root = run / "field"

    def preparation_stopped():
        return (root / "STOP").exists() or bool(stop and stop())

    from .field_budget import effective_budget, extend

    # The audited budget equals the configured one until a field is extended
    # (field_budget.extend), for ordinary and bounded fields alike.
    sweeps = effective_budget(root, config.get("sweeps", 4))
    if sweep_target is not None and (type(sweep_target) is not int or sweep_target < sweeps):
        raise ValueError("invalid field sweep target")

    options, observation_budget = block_options(
        config, geometry, shape, chunk, sweeps, convergence=convergence, bounded=bounded
    )
    memory = options["memory_report"]
    field_cache_bytes = options["cache_bytes"]
    coarse_factor = options.get("coarse_factor", 0)
    prior = None
    orientation_prior = None
    scope = config.get("field_scope", "all")
    if scope not in ("all", "supported"):
        raise ValueError("field_scope must be all or supported")
    if scope == "supported" and (not config.get("field_prior") or convergence is not None):
        raise ValueError("field_scope supported requires field_prior and a fixed sweep budget")
    if config.get("field_prior"):
        from .field_prior import FieldPrior, fixed_provider, scoped_fixed

        if bounded:
            raise ValueError("field_prior supports ordinary (unbounded) preparation only")
        prior = FieldPrior(config["field_prior"], geometry, meta.get("source"))
        # The prior seeds and gauges the solve, so it is part of the numerical problem.
        identity["field_prior"] = prior.identity
        if orientation == "prior-gradient":
            orientation_prior = prior
        if scope == "supported":
            total = len(options["order"])
            owned = _owned_chunks(
                run,
                options["order"],
                chunk,
                shape,
                identity,
                maps,
                meta,
                cal,
                orientation_prior,
                orientation_sheet,
                orientation=orientation,
            )
            options.update(order=owned, partial_order=True)
            identity["field_scope"] = dict(
                mode="supported-chunks-v1", owned_chunks=len(owned), total_chunks=total
            )
        anchor_index, anchor_value = prior.anchor(
            options["order"], chunk, shape, lambda lo, hi: coordinates(lo, hi, geometry)
        )
        identity["field_prior"]["anchor"] = dict(index_zyx=list(anchor_index), value=anchor_value)
        if scope == "supported":

            def start(lo, hi):
                xyz = coordinates(lo, hi, geometry)
                return prior.initial(xyz, initial_field(xyz, geometry, cal))

            options["fixed"] = scoped_fixed(
                anchor_index, anchor_value, options["order"], chunk, shape, start
            )
        else:
            options["fixed"] = fixed_provider(anchor_index, anchor_value)
    db = sqlite3.connect((run / "fibres/fibres.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    row_count = 0
    static_rows = {}
    static_bytes = 0
    cpu_inputs = None
    cache_stats = dict(
        budget=constraint_budget,
        hits=0,
        misses=0,
        builds=0,
        entries=0,
        retained_bytes=0,
        peak_bytes=0,
        peak_entries=0,
        denied_entries=0,
    )
    # Static per-box observations (target, weights, support); never field values.
    observations = {}
    observation_state = dict(retain=bool(observation_budget), bytes=0)
    solve_boxes = set()
    for key in options["order"]:
        low = np.array(key) * chunk
        high = np.minimum(low + chunk, shape)
        solve_boxes.add(
            tuple(
                map(
                    int,
                    (
                        *np.maximum(low - options["halo"], 0),
                        *np.minimum(high + options["halo"], shape),
                    ),
                )
            )
        )
    observation_stats = dict(
        budget=observation_budget,
        hits=0,
        misses=0,
        entries=0,
        retained_bytes=0,
        peak_bytes=0,
        peak_entries=0,
        denied_entries=0,
    )

    def source_receipt():
        return {"maps": meta["tiles_sha256"]}

    from .observation_store import MODES as DISK_MODES, ObservationStore, key_document

    disk_mode = config.get("field_observation_disk", "auto")
    if disk_mode not in DISK_MODES:
        raise ValueError("field_observation_disk must be " + " or ".join(DISK_MODES))
    observation_disk = dict(store=None)

    def observation_store():
        """The on-disk observation cache, opened at the first box (the identity is final)."""
        if disk_mode == "off":
            return None
        if observation_disk["store"] is None:
            # Leave room for two field generations and the run's reserve.
            floor = options["reserve_bytes"] + 16 * math.prod(shape) + (1 << 30)
            observation_disk["store"] = ObservationStore(
                run, key_document(identity, chunk, options["halo"]), floor_bytes=floor
            )
        return observation_disk["store"]

    def stored_box(key):
        """Whether ``load`` reads this solve box from the disk store instead of computing it."""
        store = observation_store() if key in solve_boxes else None
        return store is not None and not rows_from_pool(key) and store.has(key)

    def disk_stats():
        store = observation_disk["store"]
        return dict(mode=disk_mode) if store is None else dict(store.stats, mode=disk_mode)

    def rows_from_pool(key):
        """Whether a box's constraint rows still need the CPU pool (block pairs, not cached)."""
        return (
            cpu_inputs is not None
            and options["constraints"] is constraints
            and key not in static_rows
        )

    # prior-gradient orientation: node counts, each solved observation box once (halos
    # included); the CPU pool keeps its own (CPUFieldInputs.stats["orientation"]).
    orientation_stats = {}
    orientation_boxes = set()

    def compute_observations(lo, hi, stats=None):
        if bounded:
            values = maps.read_many(("target", "weights", "support"), lo, hi)
            target, weights, valid = (values[k] for k in ("target", "weights", "support"))
        else:
            target, weights, valid = sample_prior(
                maps,
                meta,
                geometry,
                cal,
                lo,
                hi,
                orientation_prior,
                stats,
                orientation_sheet,
                orientation=orientation,
            )
        return target, weights, valid, source_receipt()

    def release_observations():
        observations.clear()
        observation_state.update(retain=False, bytes=0)
        observation_stats.update(entries=0, retained_bytes=0)

    observation_workers = dict(pool=None)

    def observation_pool(lo, hi):
        """Pooled observations of a solve box (ordinary fields), or None to compute inline."""
        from . import field_init

        if bounded or len(options["order"]) < 2 or math.prod(shape) < field_init.POOL_MIN_NODES:
            return None
        if observation_workers["pool"] is None:
            workers = min(pool_workers()[1], len(options["order"]))
            if workers < 2:
                return None
            boxes = []
            for key in options["order"]:
                low = np.array(key) * chunk
                high = np.minimum(low + chunk, shape)
                boxes.append(
                    (
                        np.maximum(low - options["halo"], 0),
                        np.minimum(high + options["halo"], shape),
                    )
                )
            observation_workers["pool"] = field_init.ObservationPool(
                observation_spec(), boxes, workers
            )
        return observation_workers["pool"].get(
            lo,
            hi,
            retained=lambda key: (
                (observation_state["retain"] and key in observations)
                or (observation_store() is not None and observation_store().has(key))
            ),
        )

    def load(lo, hi):
        key = tuple(map(int, (*lo, *hi)))
        cached = observations.get(key)
        # The CPU pool skips a box only when both static inputs are retained.
        if cached is not None and (cpu_inputs is None or key in static_rows):
            observation_stats["hits"] += 1
            return (*cached, source_receipt())
        store = observation_store() if key in solve_boxes else None
        counted = orientation_prior is not None and key not in orientation_boxes
        queued = (
            cpu_inputs is not None
            and cpu_inputs.pending
            and cpu_inputs.pending[0][:2] == (tuple(map(int, lo)), tuple(map(int, hi)))
        )
        # The CPU pool skips the boxes on disk (stored_box); it computes every other box.
        present = not queued and stored_box(key)
        stored = store.get(key) if present else None
        computed = stored is None
        if stored is not None:
            *arrays, counts = stored
            values = (*arrays, source_receipt())
            if observation_workers["pool"] is not None:
                observation_workers["pool"].futures.pop(key, None)
        elif cpu_inputs is not None and not present:
            values = cpu_inputs.load(lo, hi)
            counts = cpu_inputs.last_orientation
            # The CPU pool counts the boxes it computes itself (cpu_inputs.stats).
            counted = False
        else:
            counts = {}
            pooled = None if cpu_inputs is not None else observation_pool(lo, hi)
            if pooled is None:
                values = compute_observations(lo, hi, counts if orientation_prior else None)
            else:
                values, counts = pooled
                values = (*values, source_receipt())
        if counted:
            for name, count in counts.items():
                orientation_stats[name] = orientation_stats.get(name, 0) + count
        orientation_boxes.add(key)
        if computed:
            observation_stats["misses"] += 1
            if store is not None:
                store.put(key, *values[:3], counts)
        if observation_state["retain"] and cached is None and key in solve_boxes:
            arrays = tuple(values[:3])
            charge = 4096 + sum(a.nbytes for a in arrays)
            if charge <= observation_budget - observation_state["bytes"]:
                for array in arrays:
                    array.setflags(write=False)
                observations[key] = arrays
                observation_state["bytes"] += charge
                observation_stats.update(
                    entries=len(observations),
                    retained_bytes=observation_state["bytes"],
                    peak_bytes=observation_state["bytes"],
                    peak_entries=len(observations),
                )
            else:
                observation_stats["denied_entries"] += 1
        return values

    def _fibre_block_rows(lo, hi, read_nodes):
        nonlocal row_count, static_bytes
        key = tuple(map(int, (*lo, *hi)))
        if key in static_rows:
            cache_stats["hits"] += 1
            rows = static_rows[key]
            row_count += 0 if rows is None else rows.matrix.shape[0]
            return rows
        prefetched = cpu_inputs.constraints(lo, hi, read_nodes) if cpu_inputs is not None else None
        cache_stats["misses"] += 1
        cache_stats["builds"] += 1
        result = (
            prefetched
            if cpu_inputs is not None
            else _constraint_rows(
                db,
                meta,
                fibres,
                geometry,
                maps,
                lo,
                hi,
                identity["fibre_weight"],
                native=kernel == "native",
            )
        )
        if result is None:
            if static_bytes + 4096 <= constraint_budget:
                static_rows[key] = None
                static_bytes += 4096
                cache_stats.update(
                    entries=len(static_rows),
                    retained_bytes=static_bytes,
                    peak_bytes=static_bytes,
                    peak_entries=len(static_rows),
                )
            else:
                cache_stats["denied_entries"] += 1
            return None
        row_count += result.matrix.shape[0]
        charge = 4096 + result.targets.nbytes + sum(a.nbytes for a in result._structural_arrays())
        if charge <= constraint_budget - static_bytes:
            static_rows[key] = result.with_targets(result.targets)
            static_bytes += charge
            cache_stats.update(
                entries=len(static_rows),
                retained_bytes=static_bytes,
                peak_bytes=static_bytes,
                peak_entries=len(static_rows),
            )
        else:
            cache_stats["denied_entries"] += 1
        return result

    def constraints(lo, hi, read_nodes):
        rows = _fibre_block_rows(lo, hi, read_nodes)
        if model_stencil is None:
            return rows
        return combine_constraints([rows, model_stencil.restrict(lo, hi, read_nodes)])

    def native_constraints(lo, hi, read_nodes):
        from sprezzatura.restrict import combine, restrict

        rows = _fibre_block_rows(lo, hi, read_nodes)
        if model_stencil is None:
            return rows
        return combine(rows, restrict(model_stencil, lo, hi, read_nodes))

    constraints.native = native_constraints
    constraints.prepared_key = (
        (lambda lo, hi: digest([fibres["sha256"], model_stencil.digest]))
        if model_stencil is not None
        else (lambda lo, hi: fibres["sha256"])
    )
    # Fibre and model delta pairs constrain differences only, never the constant offset (no core gauge probe).
    constraints.anchors_constant = False
    if pair_provider is not None:
        options["constraints"] = (
            _CombinedStencilProvider(pair_provider, model_stencil)
            if model_stencil is not None
            else pair_provider
        )
    elif fibres.get("count", 0) == 0 and model_stencil is not None:
        options["constraints"] = model_stencil
    else:
        options["constraints"] = constraints
    # Two-level Schwarz needs the global pair set: with block-sampled pairs the union of
    # block problems is not the global one and the sweeps plateau (175A plan-192, fibre
    # weight 1000: coarse residual ~1.0 with block pairs, x0.41 per sweep with global).
    pair_scope = config.get("field_pair_scope", "global" if coarse_factor else "block")
    if pair_scope not in ("block", "global"):
        raise ValueError("field_pair_scope must be block or global")
    if pair_scope == "block" and coarse_factor and len(options["order"]) > 1:
        print(
            "[field] WARNING: --field-coarse-factor with --field-pair-scope block stalls; "
            "use global pairs",
            file=sys.stderr,
            flush=True,
        )
    pair_catalog = None
    setup_seconds = {}

    def pool_workers():
        """(pair template, observation) worker counts: the CPU share of ``default_workers``
        is split when both pools run, so they do not oversubscribe the cores."""
        from .global_pairs import default_workers

        share = default_workers()
        observed = not bounded and not config.get("field_cpu_workers", 0)
        if observed and pair_scope == "global" and len(options["order"]) > 1:
            return max(1, share - share // 2), max(1, share // 2)
        return share, share

    if long_spec is not None and pair_scope != "global":
        raise ValueError("fibre_long_lags_um requires field_pair_scope global")
    if (
        pair_scope == "global"
        and pair_provider is None
        and (len(options["order"]) > 1 or long_spec is not None)
    ):
        # Several blocks: one global pair set, restricted per crop with exterior terms.
        if _global_pair_catalog(meta, fibres):
            # The same rows from a catalog on disk: the in-memory set does not fit a scroll.
            from . import global_pairs

            started = time.perf_counter()
            status = global_pairs.build(
                run / "field-pairs",
                run / "fibres/fibres.sqlite",
                fibres["sha256"],
                geometry,
                shape,
                workers=global_pairs.default_workers(),
                stop=stop,
            )
            setup_seconds["pair_catalog"] = time.perf_counter() - started
            if status == "PAUSED":
                maps.close()
                return dict(status="PAUSED")
            long = {}
            if long_spec is not None:
                started = time.perf_counter()
                status = long_pairs.build(
                    run / "field-long-pairs",
                    run / "fibres/fibres.sqlite",
                    fibres["sha256"],
                    geometry,
                    shape,
                    long_spec[0],
                    stop=stop,
                    pinned=long_pinned,
                )
                setup_seconds["long_pair_catalog"] = time.perf_counter() - started
                if status == "PAUSED":
                    maps.close()
                    db.close()
                    return dict(status="PAUSED")
                # The main process checks the arrays against the manifest; workers do not.
                long_summary = long_pairs.LongPairs(
                    run / "field-long-pairs", geometry, shape, verify=True
                )
                # The checkpoint pins the pairs actually used, not only the rule's name.
                identity["fibre_long_pairs"]["catalog_sha256"] = long_summary.digest
                long_summary = long_summary.summary()
                _report_long_pairs(
                    long_summary,
                    coarse=bool(coarse_factor) and len(options["order"]) > 1,
                    block_checkpoints=memory["checkpoint"] == "block",
                )
                long = dict(long=(run / "field-long-pairs", long_spec[1]))
            rows = global_pairs.GlobalPairs(
                run / "field-pairs",
                geometry,
                shape,
                identity["fibre_weight"],
                cache_bytes=constraint_budget,
                **long,
            )
            if len(rows):
                boxes = []
                for key in options["order"]:
                    low = np.array(key) * chunk
                    high = np.minimum(low + chunk, shape)
                    boxes.append(
                        (
                            np.maximum(low - options["halo"], 0),
                            np.minimum(high + options["halo"], shape),
                        )
                    )
                rows.prefetch(
                    boxes,
                    pool_workers()[0],
                    engine_sha256=None if native_solver is None else native_solver["engine_sha256"],
                )
                pair_catalog = rows
            else:
                rows = None
        else:
            rows = global_pair_constraints(
                db, meta, fibres, geometry, maps, shape, identity["fibre_weight"], constraint_budget
            )
        row_count = (
            0 if rows is None else rows.count if hasattr(rows, "count") else len(rows._weights)
        )
        if rows is None:
            options["constraints"] = model_stencil
        elif model_stencil is not None:
            from constraint_templates import StencilConstraints

            if isinstance(rows, StencilConstraints):
                from winding_surface_observations import concat_stencil_constraints

                options["constraints"] = concat_stencil_constraints([rows, model_stencil])
            else:
                options["constraints"] = _CombinedStencilProvider(rows, model_stencil)
        else:
            options["constraints"] = rows
        identity["pair_scope"] = "global-grid-v1"

    def initial_values(keys):
        """(key, start, valid) per chunk; ordinary fields compute them in worker processes."""
        from .global_pairs import default_workers

        workers = min(default_workers(), len(keys))
        if bounded or workers < 2:
            for key in keys:
                lo = np.array(key) * chunk
                hi = np.minimum(lo + chunk, shape)
                _, _, valid, _ = compute_observations(lo, hi)
                xyz = coordinates(lo, hi, geometry)
                start = initial_field(xyz, geometry, cal)
                if prior is not None:
                    start = prior.initial(xyz, start)
                yield key, start, valid
            return
        from .field_init import initial_chunks

        yield from initial_chunks(observation_spec(), keys, chunk, shape, workers)

    def observation_spec():
        """What a worker process needs to sample observations as ``compute_observations``."""
        return dict(
            run=str(run.resolve()),
            meta=meta,
            geometry=geometry,
            calibration=cal,
            orientation=orientation,
            sheet=orientation_sheet,
            prior=None
            if prior is None
            else dict(
                path=str(config["field_prior"]),
                field_json_sha256=prior.identity["field_json_sha256"],
            ),
        )

    try:
        checkpoint = root / "CHECKPOINT.json"
        if not checkpoint.exists():
            # Publish only a complete initial checkpoint; failed admission is retryable.
            with TemporaryDirectory(prefix=".field-init-", dir=run) as temporary:
                initial = Path(temporary) / "field"
                solve_blocks(initial, shape, chunk, identity, load, stop=lambda: True, **options)
                initial.rename(root)
        saved = json.loads(checkpoint.read_bytes())
        previous = saved["identity"]
        if kernel == "native" or previous.get("kernel") == "native":
            if previous.get("kernel") != kernel or previous.get("native_solver") != native_solver:
                raise ValueError("native field solver differs from the checkpoint")
        if not saved["progress"].get("initialization_done") and not saved["progress"].get("solver"):
            store_type = BlockStore
            if kernel == "native":
                from field_store import NativeBlockStore

                store_type = NativeBlockStore
            with store_type(
                root,
                shape,
                chunk,
                saved["identity"],
                resume=True,
                cache_bytes=field_cache_bytes,
                reserve_bytes=options["reserve_bytes"],
                max_bytes=options.get("max_bytes"),
            ) as store:
                progress = store.manifest["progress"]
                todo = [
                    key
                    for key in options["order"]
                    if "-".join(map(str, key)) not in store.manifest["chunks"]
                ]
                started = time.perf_counter()
                for key, start, valid in initial_values(todo):
                    if stop and stop():
                        return dict(status="PAUSED")
                    store.commit(key, start, progress, valid)
                setup_seconds["initial_values"] = time.perf_counter() - started
                progress["initialization_done"] = True
                store.save_progress(progress)
        if config.get("field_cpu_workers", 0):
            from .field_cpu import CPUFieldInputs

            boxes = []
            for key in options["order"]:
                low = np.array(key) * chunk
                high = np.minimum(low + chunk, shape)
                boxes.append(
                    (
                        tuple(map(int, np.maximum(low - options["halo"], 0))),
                        tuple(map(int, np.minimum(high + options["halo"], shape))),
                    )
                )
            spec = dict(
                run=str(run.resolve()),
                meta=meta,
                fibres=fibres,
                geometry=geometry,
                calibration=cal,
                weight=identity["fibre_weight"],
                boxes=boxes,
                # Workers open the prior themselves; absent for radial orientation.
                **(
                    dict(
                        orientation_prior=dict(
                            run=str(prior.run),
                            field_json_sha256=prior.identity["field_json_sha256"],
                            sheet=orientation_sheet,
                        )
                    )
                    if orientation_prior is not None
                    else {}
                ),
                **(dict(orientation="tile-sync") if orientation == "tile-sync" else {}),
                cache_bytes=constraint_budget + budget + observation_budget,
                **(dict(engine_sha256=native_solver["engine_sha256"]) if native_solver else {}),
            )
            cpu_inputs = CPUFieldInputs(
                spec,
                workers=config["field_cpu_workers"],
                max_bytes=config["field_cpu_buffer_bytes"],
                cache=static_rows,
                observations=observations,
                skip=stored_box,
                stop=preparation_stopped,
            )
        if bounded:
            device = torch.device(config.get("device", "cpu"))
            if device.type == "cuda":
                # A fresh resume has not initialized the CUDA allocator through inference.
                torch.empty(0, device=device)
                torch.cuda.reset_peak_memory_stats(device)
        if convergence is not None:
            options.update(
                observer_options(
                    config.get("field_advice", False),
                    root,
                    geometry,
                    reserve_bytes=options["reserve_bytes"],
                )
            )
            return convergence.solve(
                root, shape, chunk, identity, load, geometry, cal, pair_provider, options, stop
            )
        options.update(
            observer_options(
                config.get("field_advice", False),
                root,
                geometry,
                reserve_bytes=options["reserve_bytes"],
            )
        )
        result = solve_blocks(root, shape, chunk, identity, load, resume=True, stop=stop, **options)
        if (
            result["status"] == "SWEEP_BUDGET_REACHED"
            and sweep_target is not None
            and sweep_target > sweeps
        ):
            options["sweeps"] = extend(
                root,
                sweep_target,
                config.get("sweeps", 4),
                reopen=not bounded,
                reserve_bytes=options["reserve_bytes"],
                max_bytes=options.get("max_bytes"),
            )
            result = solve_blocks(
                root, shape, chunk, identity, load, resume=True, stop=stop, **options
            )
        result["effective_threads"] = torch.get_num_threads()
        finish(options.get("observer"))
        static_rows.clear()
        static_bytes = 0
        cache_stats.update(entries=0, retained_bytes=0)
        release_observations()
        if result["status"] != "SWEEP_BUDGET_REACHED":
            return dict(
                status="PAUSED",
                solver=result,
                constraint_cache_stats=cache_stats,
                observation_cache_stats=observation_stats,
                observation_disk_stats=disk_stats(),
            )
        receipt = dict(
            status="FIELD_READY",
            geometry=geometry,
            checkpoint_sha256=file_sha(checkpoint),
            effective_threads=torch.get_num_threads(),
            calibration=cal,
            solver=result,
            global_converged=False,
            physical_acceptance=False,
            fibre_constraint_rows=row_count,
            constraint_cache_stats=cache_stats,
            observation_cache_stats=observation_stats,
            observation_disk_stats=disk_stats(),
            numerical_status=(
                "local solves converged; sweep budget exhausted"
                if result["local_solves_converged"]
                else "local solves not converged; sweep budget exhausted"
            ),
        )
        if cpu_inputs is not None:
            receipt["field_cpu_stats"] = cpu_inputs.stats
        # Execution receipts: the catalog's own template cache (not constraint_cache_stats)
        # and setup wall seconds.
        if pair_catalog is not None:
            receipt["global_pair_stats"] = dict(pair_catalog.stats, budget=pair_catalog.cache_bytes)
        if observation_workers["pool"] is not None:
            receipt["observation_pool_stats"] = dict(
                observation_workers["pool"].stats, workers=observation_workers["pool"].workers
            )
        receipt["setup_seconds"] = setup_seconds
        if long_spec is not None:
            receipt["fibre_long_pairs"] = dict(identity["fibre_long_pairs"], **long_summary)
        if bounded:
            from .global_residual import verify

            backend = dict(
                name="canonical-block-solver",
                device=str(torch.empty(0, device=device).device),
                configured_device=str(device),
                dtype=config.get("field_dtype", "float64"),
                field_chunk=chunk,
                halo=options["halo"],
            )
            if native_solver is not None:
                backend["native_solver"] = native_solver
            if device.type == "cuda":
                backend.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    gpu_name=torch.cuda.get_device_name(device),
                )
                if native_solver is not None:
                    backend.update(
                        peak_memory_scope="torch_allocator_primary_device_only",
                        native_peak_allocated_bytes=None,
                    )
            descriptor = dict(
                kind="chunks",
                path=str(checkpoint.resolve()),
                sha256=receipt["checkpoint_sha256"],
                support_policy="stored",
            )
            advisor = options.get("observer")
            regions = [] if advisor is not None else None
            verification_started = time.perf_counter() if advisor is not None else None
            with FieldSource(descriptor, geometry, cache_bytes=64 << 20) as source:
                # Decode the hash-bound gauge chunk through the same verified reader.
                gauge_offset = source._load("0-0-0", tuple(min(chunk, n) for n in shape))[1]

                def read(lo, hi):
                    value, present = source.read(lo, hi)
                    if not present.all():
                        raise ValueError("global verification requires complete stored field")
                    return value

                verification = verify(
                    shape,
                    chunk,
                    geometry["spacing_xyz"],
                    read,
                    load,
                    constraints=options["constraints"]
                    if native_solver is not None
                    else pair_provider,
                    native=native_solver is not None,
                    rtol=options["rtol"],
                    stop=stop,
                    gauge_offset=gauge_offset,
                    **(dict(regions=regions) if advisor is not None else {}),
                )
                source.validate(hashes=True)
            verification.update(
                checkpoint_sha256=receipt["checkpoint_sha256"], solver_backend=backend
            )
            if verification["status"] != "PAUSED" and (
                verification["fixed_storage_max_error"] != 0
                or not all(math.isfinite(verification[k]) for k in ("residual_l2", "rhs_l2"))
            ):
                raise ValueError("global verification found invalid gauge or nonfinite residual")
            record_verification(
                advisor,
                receipt["checkpoint_sha256"],
                verification,
                verification_started,
                sweep=len(result["completed_sweeps"]),
                regions=regions,
            )
            atomic_json(run / "GLOBAL_RESIDUAL.json", verification)
            if verification["status"] == "PAUSED" or (
                not verification["global_converged"] and options["nonconvergence_policy"] == "fail"
            ):
                return dict(
                    status="PAUSED",
                    solver=result,
                    verification=verification,
                    reason="global numerical verification not passed; sweep budget is not convergence",
                )
            receipt.update(
                global_converged=verification["global_converged"],
                verification=verification,
                solver_backend=backend,
                numerical_status=receipt["numerical_status"]
                + "; "
                + (
                    "stored global normal equations and codec-encoded zero gauge verified"
                    if verification["global_converged"]
                    else "stored global normal equations not converged"
                ),
            )
        if prior is not None:
            receipt["field_prior"] = identity["field_prior"]
        if "field_scope" in identity:
            receipt["field_scope"] = identity["field_scope"]
        if orientation_prior is not None:
            pooled = cpu_inputs.stats.get("orientation", {}) if cpu_inputs is not None else {}
            receipt["orientation"] = _orientation_receipt(
                identity["orientation"], orientation_stats, pooled
            )
        elif orientation == "tile-sync":
            receipt["orientation"] = identity["orientation"]
        if model_audit is not None:
            receipt["winding_model_constraints"] = model_audit
        atomic_json(run / "FIELD.json", receipt)
        return receipt
    except InterruptedError:
        if cpu_inputs is None or not preparation_stopped():
            raise
        status = json.loads((root / "STATUS.json").read_bytes())
        status.update(status="CHECKPOINTED_STOP")
        status.pop("error", None)
        atomic_json(root / "STATUS.json", status)
        finish(options.get("observer"))
        return dict(
            status="PAUSED",
            solver=status,
            constraint_cache_stats=cache_stats,
            observation_cache_stats=observation_stats,
            observation_disk_stats=disk_stats(),
        )
    finally:
        if cpu_inputs is not None:
            cpu_inputs.close()
        static_rows.clear()
        cache_stats.update(entries=0, retained_bytes=0)
        release_observations()
        maps.close()
        db.close()
        if prior is not None:
            prior.close()
        if pair_provider is not None:
            pair_provider.__exit__()
        if observation_workers["pool"] is not None:
            observation_workers["pool"].close()
        if pair_catalog is not None:
            pair_catalog.close()
