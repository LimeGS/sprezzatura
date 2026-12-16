"""Run every measurement on several tracers, rank them and write JSON plus a Markdown table.

Ranking order (Leo, 2026-12-14: a sheet jump costs more than a short fibre):
1. sheet jumps per metre (winding labelling when given, else neighbour consensus), lower first;
2. drift across sheets along jump-free pieces, in steps of ``DRIFT_STEP`` wraps per cm, lower
   first; only with a winding labelling;
3. switches between reference fibres per metre, lower first;
4. re-seeds per mm of reference, lower first;
5. same-chain continuity at matched coverage, higher first;
6. reference coverage, higher first;
7. total length, higher first.
Values are rounded to two significant figures before sorting, so noise does not reorder ties.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import geometry, reference, sheet
from .curves import Curve, tree_of

DRIFT_STEP = 0.25  # wraps per cm; smaller drift differences do not reorder tracers


def clip(curves: list[Curve], lo, hi) -> list[Curve]:
    """Pieces of each curve inside the box ``lo <= xyz < hi`` (voxels). Every piece keeps the
    reference identity of its curve, so a fibre that leaves and re-enters the box is one tree."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    out = []
    for c in curves:
        inside = np.all((c.xyz >= lo) & (c.xyz < hi), axis=1)
        cuts = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
        for n, (a, b) in enumerate(zip(cuts[::2], cuts[1::2])):
            if b - a >= 2:
                out.append(
                    Curve(
                        f"{c.id}#{n}" if len(cuts) > 2 else c.id,
                        c.xyz[a:b],
                        c.family,
                        None,
                        c.meta | {"tree": tree_of(c)},
                    )
                )
    return out


def _per_m(per_1000_vox, voxel_um):
    return None if per_1000_vox is None else per_1000_vox / 1000.0 / (voxel_um * 1e-6)


def _sig(v, digits=2):
    if v is None or not math.isfinite(v) or v == 0:
        return 0.0 if v == 0 else math.inf
    return round(v, -math.floor(math.log10(abs(v))) + digits - 1)


def evaluate(
    tracers: dict[str, list[Curve]],
    voxel_um: float,
    refs: list[Curve] | None = None,
    label=None,
    label_name: str | None = None,
    sheet_spacing: float | None = None,
    ref_params: reference.RefParams | None = None,
    sheet_params: sheet.SheetParams | None = None,
    workers: int = 1,
) -> dict:
    rp = ref_params or reference.RefParams()
    sp = sheet_params or sheet.SheetParams()
    rows: dict[str, dict] = {}
    for name, curves in tracers.items():
        row: dict = {
            "geometry": geometry.lengths(curves, voxel_um)
            | geometry.sharp_turns(curves, voxel_um)
        }
        if label is not None:
            s = sheet.score_labelled(curves, label, sp)
            s["sheet_jumps_per_m"] = _per_m(s["sheet_jumps_per_1000_vox"], voxel_um)
            d = s["drift_wraps_per_1000_vox"]
            s["drift_wraps_per_cm"] = (
                None if d is None else d / 1000.0 / (voxel_um * 1e-4)
            )
            row["sheet"] = s | {"labelling": label_name}
        if sheet_spacing:
            c = sheet.consensus_shift(
                curves, sheet.ConsensusParams(sheet_spacing=sheet_spacing), workers
            )
            c["consensus_jumps_per_m"] = _per_m(
                c["consensus_jumps_per_1000_vox"], voxel_um
            )
            row["consensus"] = c
        if refs:
            r = reference.score(refs, curves, rp)
            r["reference_switches_per_m"] = _per_m(
                r["reference_switches_per_1000_vox"], voxel_um
            )
            restarts_1000 = r.get("restarts_per_1000_vox_reference")
            r["restarts_per_mm_reference"] = (
                None if restarts_1000 is None else restarts_1000 / voxel_um
            )
            row["reference"] = r
        rows[name] = row

    if refs and len(tracers) > 1:
        target = min(rows[n]["reference"]["coverage"] for n in tracers)
        for name, curves in tracers.items():
            prefix = reference.matched_prefix(refs, curves, target, rp)
            m = reference.score(refs, prefix, rp)
            rows[name]["matched"] = {
                "target_coverage": target,
                "coverage": m["coverage"],
                "curves_kept": len(prefix),
                "same_chain_continuity": m.get("same_chain_continuity"),
                "reference_switches_per_m": _per_m(
                    m.get("reference_switches_per_1000_vox"), voxel_um
                ),
            }

    def key(name):
        r = rows[name]
        empty = r["geometry"]["curves"] == 0
        no_cov = (
            refs is not None and (r.get("reference") or {}).get("coverage", 0.0) <= 0.0
        )
        jumps = (r.get("sheet") or {}).get("sheet_jumps_per_m")
        if jumps is None:
            jumps = (r.get("consensus") or {}).get("consensus_jumps_per_m")
        need_jumps = label is not None or bool(sheet_spacing)
        unscored = empty or no_cov or (need_jumps and jumps is None)
        ref = r.get("reference", {})
        cont = (r.get("matched") or ref).get("same_chain_continuity")
        drift = (r.get("sheet") or {}).get("drift_wraps_per_cm")
        if unscored:
            return (
                1,
                math.inf,
                math.inf,
                math.inf,
                math.inf,
                0.0,
                -(ref.get("coverage") or 0.0),
                -r["geometry"]["total_length_mm"],
            )
        return (
            0,
            _sig(jumps if jumps is not None else 0.0),
            math.floor((drift or 0.0) / DRIFT_STEP),
            _sig(ref.get("reference_switches_per_m") or 0.0),
            _sig(ref.get("restarts_per_mm_reference") or 0.0),
            -_sig(cont or 0.0),
            -_sig(ref.get("coverage") or 0.0),
            -_sig(r["geometry"]["total_length_mm"]),
        )

    floor = None
    if refs and label is not None:
        # Jumps the labelling reports on the human fibres themselves: no tracer can score
        # below this with the same labelling (spiralfiteval reads every metric against a floor).
        floor = sheet.score_labelled(refs, label, sp)
        floor["sheet_jumps_per_m"] = _per_m(floor["sheet_jumps_per_1000_vox"], voxel_um)

    consensus_floor = None
    if refs and sheet_spacing:
        consensus_floor = sheet.consensus_shift(
            refs, sheet.ConsensusParams(sheet_spacing=sheet_spacing)
        )
        consensus_floor["consensus_jumps_per_m"] = _per_m(
            consensus_floor["consensus_jumps_per_1000_vox"], voxel_um
        )

    ranking = sorted(rows, key=key)
    return {
        "labelling_floor_on_reference": floor,
        "consensus_floor_on_reference": consensus_floor,
        "voxel_um": voxel_um,
        "parameters": {
            "reference": asdict(rp),
            "sheet": asdict(sp),
            "sheet_spacing_vox": sheet_spacing,
        },
        "ranking": ranking,
        "tracers": rows,
    }


def _fmt(v, digits=3):
    if v is None:
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.{digits}g}"


def markdown(result: dict) -> str:
    cols = [
        ("Sheet jumps/m", lambda r: (r.get("sheet") or {}).get("sheet_jumps_per_m")),
        (
            "Consensus jumps/m",
            lambda r: (r.get("consensus") or {}).get("consensus_jumps_per_m"),
        ),
        ("Drift wraps/cm", lambda r: (r.get("sheet") or {}).get("drift_wraps_per_cm")),
        (
            "Ref switches/m",
            lambda r: (r.get("reference") or {}).get("reference_switches_per_m"),
        ),
        (
            "Re-seeds/mm",
            lambda r: (r.get("reference") or {}).get("restarts_per_mm_reference"),
        ),
        ("Coverage", lambda r: (r.get("reference") or {}).get("coverage")),
        (
            "Continuity",
            lambda r: (r.get("reference") or {}).get("same_chain_continuity"),
        ),
        (
            "Matched continuity",
            lambda r: (r.get("matched") or {}).get("same_chain_continuity"),
        ),
        ("Length mm", lambda r: r["geometry"]["total_length_mm"]),
        ("N50 mm", lambda r: r["geometry"]["n50_mm"]),
        ("Turns >60°/m", lambda r: r["geometry"]["sharp_turns_per_m"]),
    ]
    used = [
        c
        for c in cols
        if any(c[1](result["tracers"][n]) is not None for n in result["ranking"])
    ]
    head = "| Rank | Tracer | " + " | ".join(c[0] for c in used) + " |"
    sep = "|---|---|" + "---:|" * len(used)
    lines = [head, sep]
    for i, name in enumerate(result["ranking"], 1):
        r = result["tracers"][name]
        lines.append(
            f"| {i} | {name} | " + " | ".join(_fmt(c[1](r)) for c in used) + " |"
        )
    return "\n".join(lines) + "\n"


def summary(result: dict) -> str:
    text = markdown(result)
    floor = result.get("labelling_floor_on_reference")
    if floor:
        text += (
            f"\nLabelling floor: the human reference fibres themselves show "
            f"{_fmt(floor['sheet_jumps_per_m'])} sheet jumps/m under the same labelling.\n"
        )
    return text


def write(result: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "fibre_quality.json").write_text(json.dumps(result, indent=2, default=float))
    (out / "fibre_quality.md").write_text(summary(result))
