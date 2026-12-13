"""Spiral calibration and extraction shared by the command and scientific SDK."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Recipe = dict[str, Any]
PathLike = str | Path
FIBRE_FAMILY = "H"
EXTRACTION_WORKERS = 1
ORIENTATION = ("z_direction_is_top_to_bottom", "left_handed_coordinates", "spiral_outward_sense")


@dataclass(frozen=True, kw_only=True)
class SpiralScan:
    """The catalog registers handedness even when CT sampling is disabled."""

    source: str | None = None
    scroll: str | None = None
    scan: str | None = None
    level: int = 0
    voxel_um: float | None = None
    cache: str | None = None
    offline: bool = False

    def select(self) -> Recipe:
        if not self.scroll:
            return {}
        from .io import resolve_source

        return resolve_source(self.scroll, None, self.scan, cache=self.cache, offline=self.offline)

    @contextmanager
    def ct_line(
        self, request: Recipe, selected: Recipe, *, enabled: bool, required: bool = False
    ) -> Iterator[Any]:
        source = self.source or selected.get("source")
        if required and not source:
            raise ValueError("--phase auto requires --source or --scroll")
        if not enabled or not source:
            yield None
            return
        from .io import Volume
        from .spiral_calibration import ct_line_from_volume

        voxel = self.voxel_um if self.voxel_um is not None else selected.get("voxel_um")
        volume = Volume(source, voxel_um=voxel, level=self.level, cache=self.cache)
        try:
            yield ct_line_from_volume(volume, float(request["geometry"]["voxel_um"]))
        finally:
            volume.close()


def _catalog_orientation(request: Recipe, selected: Recipe) -> None:
    if request.get("grid_layout") == "catalog" or any(k in request for k in ORIENTATION):
        for key in ORIENTATION[:2]:
            if key not in request and key in selected:
                request[key] = selected[key]
    elif request.get("h") is None and all(k in selected for k in ORIENTATION[:2]):
        from .spiral_orientation import (
            handedness_from_sense,
            radial_w_sign,
            spiral_outward_sense_for,
        )
        from .surface_sources import FieldSource

        sense = spiral_outward_sense_for(
            selected["z_direction_is_top_to_bottom"], selected["left_handed_coordinates"]
        )
        with FieldSource(request["field"], request["geometry"]) as src:
            w_sign = radial_w_sign(src, request["umbilicus"])
        request["h"] = handedness_from_sense(sense, w_sign)


def _correction(path: PathLike | None, request: Recipe, allow_no_gain: bool):
    if not path:
        return None
    from .correction_workflow import load_correction

    return load_correction(path, request, allow_no_gain=allow_no_gain)


@dataclass(frozen=True)
class SpiralRecipe:
    """A field descriptor or calibrated recipe, independent of any command parser."""

    values: Mapping[str, Any]

    @classmethod
    def load(cls, path: PathLike) -> SpiralRecipe:
        """Resolve relative field and mask paths against the descriptor directory."""
        from .export_settings import read_recipe

        return cls(read_recipe(path))

    def calibrate(
        self,
        output: PathLike,
        *,
        scan: SpiralScan = SpiralScan(),
        fibres: PathLike | None = None,
        geometry: PathLike | None = None,
        family: str = FIBRE_FAMILY,
        apply_estimates: bool = False,
        no_ct: bool = False,
        orientation: Recipe | None = None,
        settings: Recipe | None = None,
        correction: PathLike | None = None,
        allow_no_gain: bool = False,
    ) -> Recipe:
        from .spiral_calibration import calibrate_spiral

        request = dict(self.values)
        sidecar = _correction(correction, request, allow_no_gain)
        selected = scan.select()
        axes = {key: selected[key] for key in ORIENTATION[:2] if key in selected}
        axes.update({key: request[key] for key in ORIENTATION if key in request})
        axes.update(orientation or {})
        with scan.ct_line(request, selected, enabled=not no_ct) as ct:
            return calibrate_spiral(
                request,
                output,
                fibres=(fibres, geometry, family) if fibres else None,
                ct=ct,
                orientation=axes or None,
                correction=sidecar,
                settings=settings,
                apply_estimates=apply_estimates,
            )

    def correct(
        self,
        output: PathLike,
        *,
        fibres: PathLike | None = None,
        geometry: PathLike | None = None,
        family: str = FIBRE_FAMILY,
        verified_patches: Sequence[str] | None = None,
        patch_frame: Recipe | None = None,
        settings: Recipe | None = None,
    ) -> Recipe:
        from .correction_workflow import correct_field

        if not fibres and not verified_patches:
            raise ValueError("give --fibres-afv, --verified-patches, or both")
        return correct_field(
            dict(self.values),
            output,
            fibres=(fibres, geometry, family) if fibres else None,
            verified_patches=verified_patches,
            patch_frame=patch_frame,
            settings=settings,
        )

    def extract(
        self,
        output: PathLike,
        *,
        turns: tuple[int, int],
        scan: SpiralScan = SpiralScan(),
        slab: int | None = None,
        workers: int = EXTRACTION_WORKERS,
        turn_workers: int | None = None,
        validate_hashes: bool = True,
        resume: bool = False,
        keep_pieces: bool = False,
        correction: PathLike | None = None,
        allow_no_gain: bool = False,
        splice_patches: Sequence[str] | None = None,
        splice_settings: Recipe | None = None,
        splice_frame: Recipe | None = None,
    ) -> Recipe:
        from .spiral_grid import extract_spiral

        request = dict(self.values)
        if slab is not None:
            request["slab"] = slab
        selected = scan.select()
        _catalog_orientation(request, selected)
        sidecar = _correction(correction, request, allow_no_gain)
        automatic = request.get("phase") == "auto"
        with scan.ct_line(request, selected, enabled=automatic, required=automatic) as ct:
            return extract_spiral(
                request,
                turns,
                output,
                workers=workers,
                turn_workers=turn_workers,
                validate_hashes=validate_hashes,
                resume=resume,
                keep_pieces=keep_pieces,
                correction=sidecar,
                splice_patches=splice_patches,
                splice_settings=splice_settings,
                splice_frame=splice_frame,
                ct=ct,
            )
