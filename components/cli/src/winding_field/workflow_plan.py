"""Plan ROI bounds, I/O and per-stage resource requirements."""

import math
import os
from pathlib import Path
import shutil

import numpy as np

from .config import (
    field_geometry,
    validate_config,
    validate_observations,
)
from .io import bounds
from .util import digest

from .workflow_stages import stage_path


def _input_chunk_axes(config, lo, hi, chunks):
    stride = config.get("stride", 1) if config.get("fibres") and config.get("lasagna_input") else 1
    return [
        range(a // c, (a + (b - a - 1) // stride * stride) // c + 1)
        if stride <= c
        else tuple(i // c for i in range(a, b, stride))
        for a, b, c in zip(lo, hi, chunks)
    ]


def plan_volume(config, volume, stages, *, open_volume):
    validate_config(config)
    if config.get("reuse_from") or config.get("reuse_from_sha256"):
        from .reuse import validate_reuse_request

        if not config.get("reuse_from"):
            raise ValueError("reuse requires --reuse-from")
        validate_reuse_request(Path(config["reuse_from"]), config, config.get("reuse_from_sha256"))
    from .input_settings import check_recipe_sources

    check_recipe_sources(config)
    own = volume is None
    volume = open_volume(config) if own else volume
    try:
        lo, hi = bounds(
            config.get("roi_lo", [0, 0, 0]), config.get("roi_hi", list(volume.shape)), volume.shape
        )
        stride = config.get("stride", 1)
        shape = (hi - lo - 1) // stride + 1
        if min(shape) < 2:
            raise ValueError("ROI needs at least two observation samples per axis")
        validate_observations(config, volume, shape)
        method = "external-afv" if config.get("fibres") else config.get("prediction", "classical")
        from .config import effective_surface_model

        surface_kind = effective_surface_model(config)
        halo = (
            0
            if (
                (
                    surface_kind == "winding-surface"
                    and method in ("external-afv", "winding-surface")
                )
                or (method == "external-afv" and config.get("lasagna_input"))
            )
            else 40 * stride
        )
        input_lo = np.maximum(0, lo - halo)
        input_hi = np.minimum(volume.shape, hi + halo)
        if method in ("sd2", "qual-v2"):
            core = 48 if method == "qual-v2" else 32
            start = (lo // stride) // core * core
            end = ((lo // stride + shape - 1) // core + 1) * core
            input_lo = np.maximum(0, lo % stride + start * stride - halo)
            input_hi = np.minimum(volume.shape, lo % stride + (end + 40 - 1) * stride + 1)
        chunk_count = math.prod(
            len(a) for a in _input_chunk_axes(config, input_lo, input_hi, volume.chunks)
        )
        ct_bytes = int(chunk_count) * math.prod(volume.chunks) * volume.dtype.itemsize
        observations = dict(
            shape_zyx=shape.tolist(),
            spacing_xyz=(np.asarray(volume.spacing_xyz) * stride).tolist(),
            origin_xyz=(np.asarray(volume.origin_xyz) + lo[::-1] * volume.spacing_xyz).tolist(),
            frame=digest(volume.identity),
        )
        lasagna_staging = lasagna_workspace = lasagna_import = lasagna_products = 0
        lasagna_input = None
        lasagna_grids = {}
        winding_tiles_input = None
        winding_tiles_bytes = 0
        if surface_kind == "winding-surface":
            from . import winding_surface

            if config.get("winding_tiles"):
                winding_tiles_input = winding_surface.source_identity(
                    config["winding_tiles"], volume.identity, observations
                )
                winding_tiles_bytes = math.prod(shape.tolist()) * 16
            else:
                tile_info = winding_surface.tile_plan(shape, config)
                voxel_total = sum(math.prod(t["shape_zyx"]) for t in tile_info["tiles"])
                winding_tiles_bytes = voxel_total * 24
        elif config.get("lasagna_input"):
            from .lasagna_input import source_identity, streamed

            if streamed(config):
                from contextlib import ExitStack
                from tempfile import TemporaryDirectory
                from .lasagna_stream import LasagnaInput

                with ExitStack() as stack:
                    output = Path(config.get("output", "."))
                    root = (
                        output
                        if (output / "lasagna-import/IDENTITY.json").exists()
                        else stack.enter_context(TemporaryDirectory())
                    )
                    with LasagnaInput(volume, root, config) as reader:
                        lasagna_input = reader.identity
            else:
                if config.get("bounded_preparation") and not config.get("fibres"):
                    raise ValueError(
                        "bounded preparation cannot use calibrated physical-frame imports"
                    )
                lasagna_input = source_identity(
                    config["lasagna_input"],
                    config.get("lasagna_geometry"),
                    volume.identity,
                    observations,
                    volume.cache,
                )
            lasagna_import = math.prod(shape.tolist()) * (21 + volume.dtype.itemsize)
        elif method != "classical":
            from .lasagna import input_geometry, CHUNK

            staged = input_geometry(
                volume, dict(observations, stride=stride, roi_lo_zyx=lo.tolist())
            )
            stage_shape = np.asarray(staged["shape_zyx"])
            from .config import lasagna_downsamples

            product_shape = (
                np.asarray(volume.shape) if config.get("bounded_preparation") else stage_shape
            )
            product_origin = (
                np.asarray(volume.origin_xyz)
                if config.get("bounded_preparation")
                else np.asarray(volume.origin_xyz)
                + np.asarray(staged["source_start_zyx"])[::-1] * volume.spacing_xyz
            )
            for name, factor in lasagna_downsamples(config).items():
                reduced = (product_shape + factor - 1) // factor
                size = math.prod(((reduced + CHUNK - 1) // CHUNK * CHUNK).tolist())
                lasagna_grids[name] = dict(
                    downsample=factor,
                    shape_zyx=reduced.tolist(),
                    spacing_xyz=(np.asarray(observations["spacing_xyz"]) * factor).tolist(),
                    origin_xyz=product_origin.tolist(),
                    estimated_array_bytes=size,
                )
                lasagna_products += size
            lasagna_staging = (
                math.prod(((stage_shape + CHUNK - 1) // CHUNK * CHUNK).tolist())
                * volume.dtype.itemsize
            )
            # Upstream predict3d keeps float32 accumulators and weights on the reduced output
            # grids (cos /2, vectors /4) while it runs, then encodes them as uint8; it never
            # holds the staged volume at full resolution in float32. Measured on a 256^3
            # PHerc Paris 4 crop: peak lasagna-source 44 MB for 24 MB staged, versus 1.24 GB
            # under the former whole-volume 32 B/voxel term. Two bytes per staged voxel
            # bounds those accumulators uncompressed.
            lasagna_workspace = lasagna_staging * 2
            stage_lo = np.asarray(staged["source_start_zyx"])
            stage_hi = stage_lo + (stage_shape - 1) * stride + 1
            input_lo = np.minimum(input_lo, stage_lo)
            input_hi = np.maximum(input_hi, stage_hi)
            chunk_count = np.prod(
                (input_hi - 1) // volume.chunks - input_lo // volume.chunks + 1, dtype=np.int64
            )
            ct_bytes = int(chunk_count) * math.prod(volume.chunks) * volume.dtype.itemsize
        field = field_geometry(observations, config.get("field_spacing_um"))
        if config.get("bounded_preparation"):
            from .bounded_coarse import endpoint_grid

            field = endpoint_grid(observations, config["field_spacing_um"])
        observation_nodes = math.prod(shape.tolist())
        field_nodes = math.prod(field["shape_zyx"])
        prepare_bytes = (
            observation_nodes * 48
            + lasagna_staging
            + lasagna_workspace
            + lasagna_import
            + lasagna_products
            + winding_tiles_bytes
        )
        fibre_bytes = observation_nodes * 12
        if config.get("fibres"):
            fibre_bytes += Path(config["fibres"]).stat().st_size * 4
        spline_bytes = 0
        if method == "qual-v2":
            spline_bytes = observation_nodes * 8 + math.prod((shape // 2).tolist()) * 18
            fibre_bytes += observation_nodes * 8 + spline_bytes
        output_bytes = prepare_bytes + fibre_bytes + field_nodes * 40
        path = stage_path(config)
        terminal = path[-1][0]
        extra = {}
        if config.get("bounded_preparation"):
            output_bytes = config.get("bounded_bytes", 12 << 30)
            prepare_bytes = output_bytes // 4
            fibre_bytes = output_bytes // 2
            spline_bytes = lasagna_staging = lasagna_workspace = 0
            extra.update(
                bounded_preparation=True,
                solver_device=config.get("device", "cpu"),
                field_chunk=config.get("field_chunk", 64),
                field_halo=config.get("field_halo", 2),
                solver_dtype="float64",
                canonical_windows=dict(qual=128, qual_core=48, lasagna=64, lasagna_core=32),
                output_budget_is_cap=True,
                geometry_bytes_are_data_dependent=True,
            )
            factor = config.get("fibre_downsample", 2)
            extra["fibre_tracing"] = dict(
                downsample=factor,
                shape_zyx=(shape // factor).tolist(),
                spacing_xyz=(np.asarray(observations["spacing_xyz"]) * factor).tolist(),
                origin_xyz=(
                    np.asarray(observations["origin_xyz"])
                    + np.asarray(observations["spacing_xyz"]) * (factor - 1) / 2
                ).tolist(),
            )
        folders = (
            "maps",
            "lasagna",
            "lasagna-source",
            "winding-surface-source",
            "winding-surface-import",
            "fibres",
            "field",
            "meshes",
            "flat",
            "surfaces",
            "original",
        )
        if config.get("bounded_preparation"):
            folders = (*folders, "coarse", "pairs")
        product_reserve = config.get("reserve_bytes", 1 << 30)
        if terminal == "tifxyz":
            request = config["tifxyz_request"]
            scratch = int(request["scratch_gib"] * (1 << 30))
            reserve = int(request["reserve_disk_gib"] * (1 << 30))
            # Bounded retained work + TIFF allowance, independent of native face count.
            direct_bytes = min(
                scratch,
                36_000_000 + (256 << 20) + 256 * request["max_pixels"] * len(request["levels"]),
            )
            products = dict(
                prepare=prepare_bytes,
                fibres=fibre_bytes,
                field=field_nodes * 40,
                tifxyz=direct_bytes,
            )
            if config.get("bounded_preparation"):
                products["field"] = output_bytes - prepare_bytes - fibre_bytes
            output_bytes = sum(products.values())
            folders = (
                "maps",
                "lasagna",
                "lasagna-source",
                "winding-surface-source",
                "winding-surface-import",
                "fibres",
                "field",
                "tifxyz",
            )
            product_reserve = max(product_reserve, reserve)
            extra.update(
                stages=[name for name, _ in path],
                estimated_products_by_stage=products,
                tifxyz_scratch_bytes=scratch,
                tifxyz_reserve_disk_bytes=reserve,
                reserve_ram_bytes=2 << 30,
                experimental=True,
                comparison_status="UNMEASURED",
                comparison_reason="reference OOM",
            )
        elif terminal == "surfaces":
            extra.update(
                stages=[name for name, _ in path],
                surface_time_limit_s=config.get("surface_time_limit_s", 1800.0),
                coverage_target=config.get("coverage_target", 1.0),
                performance_target="UNMEASURED",
                optional_mesh_derived_tifxyz=config.get("export_tifxyz", False),
            )
        if config.get("bounded_preparation") and terminal == "tifxyz":
            folders = (*folders, "coarse", "pairs")
        if surface_kind == "winding-surface":
            extra["winding_tiles_input"] = winding_tiles_input
        output = Path(config["output"])
        parent = output if output.exists() else output.parent
        written = sum(
            p.stat().st_size for name in folders for p in (output / name).rglob("*") if p.is_file()
        )
        remaining = 0 if terminal in stages else max(0, output_bytes - written)
        while not parent.exists():
            parent = parent.parent
        free = shutil.disk_usage(parent).free
        reserve = config.get("reserve_bytes", 1 << 30)
        cache_free = shutil.disk_usage(volume.cache).free
        shared = os.stat(parent).st_dev == os.stat(volume.cache).st_dev
        fits = (
            ct_bytes <= volume.limit
            and ct_bytes + reserve < cache_free
            and remaining + product_reserve + (ct_bytes if shared else 0) < free
        )
        mode = config.get("ct_mode", "auto")
        if mode == "auto":
            mode = "download" if volume.remote and fits else "stream" if volume.remote else "local"
        if mode == "download" and not fits and volume.remote and not stages:
            raise ValueError(
                "requested CT download exceeds cache or available-space budget; increase budget or use stream"
            )
        return dict(
            source=volume.identity,
            prediction=method,
            roi_lo_zyx=lo.tolist(),
            roi_hi_zyx=hi.tolist(),
            shape_zyx=shape.tolist(),
            surface_method="winding-surface"
            if surface_kind == "winding-surface"
            else "external-lasagna"
            if lasagna_input
            else "classical"
            if method == "classical"
            else "lasagna",
            lasagna_input=lasagna_input,
            estimated_lasagna_import_bytes=lasagna_import,
            lasagna_output_grids=lasagna_grids,
            estimated_lasagna_output_bytes=0
            if config.get("bounded_preparation")
            else lasagna_products,
            observations=observations,
            field=field,
            input_lo_zyx=input_lo.tolist(),
            input_hi_zyx=input_hi.tolist(),
            ct_policy=mode,
            estimated_ct_bytes=ct_bytes,
            estimated_products_bytes=output_bytes,
            estimated_spline_dense_bytes=spline_bytes,
            estimated_lasagna_staging_bytes=lasagna_staging,
            estimated_lasagna_workspace_bytes=lasagna_workspace,
            existing_products_bytes=written,
            estimated_remaining_bytes=remaining,
            free_bytes=free,
            reserve_bytes=reserve,
            cache_free_bytes=cache_free,
            shared_filesystem=shared,
            physical_accuracy="UNVALIDATED",
            **extra,
        )
    finally:
        if own:
            volume.close()
