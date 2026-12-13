"""Calibrate observations and choose a consistent physical orientation."""

import sys

import numpy as np


def calibration(maps, meta):
    matrix = np.zeros((3, 3))
    centre = np.zeros(3)
    count = 0
    density_sum = 0.0
    for key in maps.keys():
        data = maps.load(key)
        valid = data["support"]
        normal = data["normals"][valid].astype(float)
        matrix += normal.T @ normal
        lo, _ = maps.box(key)
        coords = np.argwhere(valid) + lo
        centre += (coords[:, ::-1] * meta["spacing_xyz"] + meta["origin_xyz"]).sum(0)
        count += len(coords)
        density_sum += float(data["density"][valid].sum(dtype=np.float64))
    return finish_calibration(matrix, centre, count, density_sum)


def finish_calibration(matrix, centre, count, density_sum):
    if count == 0 or density_sum <= 0:
        raise ValueError("no supported sheets in the requested CT domain")
    eigenvalues, vectors = np.linalg.eigh(matrix)
    axis = vectors[:, -1]
    axis *= 1 if axis[np.argmax(abs(axis))] >= 0 else -1
    concentration = float(eigenvalues[-1] / max(eigenvalues.sum(), 1e-12))
    return dict(
        mode="planar" if concentration > 0.65 else "radial-z",
        axis_xyz=axis.tolist(),
        centre_xyz=(centre / count).tolist(),
        mean_density_per_um=density_sum / count,
        orientation_concentration=concentration,
        supported_voxels=count,
        physical_accuracy="UNVALIDATED",
        topology="local chart; global sheet continuity unverified",
    )


def coordinates(lo, hi, meta):
    z, y, x = np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij")
    return np.stack((x, y, z), axis=-1) * meta["spacing_xyz"] + meta["origin_xyz"]


# Normals closer than this (|cos|) to perpendicular to the orientation direction get no sign.
ORIENTATION_MIN_DOT = 0.15
# --field-orientation prior-gradient: a prior gradient weaker than this fraction of the local
# sheet density (the bottom of a valley, a flat prior) gives no sign.
PRIOR_GRADIENT_MIN_DENSITY = 0.3
FIELD_ORIENTATIONS = ("radial", "prior-gradient", "tile-sync")
# The prior-gradient sheet check (see sheet_inconsistent): probe radii in nodes of the maps'
# lattice, directions per radius in the node's tangent plane, and the check's defaults. The
# check is off unless a share below 1 is given: on the 175A corner tiles it moved the seam
# gate from 20.06% to 19.67%, so it is kept as an experiment, not as part of the rule.
SHEET_CHECK_RADII = (3, 6)
SHEET_CHECK_DIRECTIONS = 8
SHEET_CHECK_MAX_DISAGREEMENT = 1.0
SHEET_CHECK_MIN_PROBES = 0


def _sheet_margin(spacing_xyz):
    """Probe radii in µm and the ZYX lattice margin that holds every rounded probe."""
    spacing = np.asarray(spacing_xyz, float)
    radii = np.asarray(SHEET_CHECK_RADII, float) * spacing.mean()
    # rint(r * d / s) <= ceil(r_max / s) for |d| <= 1, so no probe leaves the margin.
    return radii, np.ceil(radii.max() / spacing - 1e-9).astype(int)[::-1]


def sheet_inconsistent(normals, density, along, candidates, gradient, defined, spacing_xyz, sheet):
    """Prior-signed nodes whose sign the prior contradicts along their own sheet.

    The prior's floor can cross a sheet where the scroll was crushed: the gradient sign then
    flips along the sheet and signs part of it inward. For each ``candidates`` node the prior
    gradient is read at SHEET_CHECK_DIRECTIONS directions in the node's tangent plane (normal
    ``normals``) at each of SHEET_CHECK_RADII, rounded to lattice nodes. ``gradient`` and
    ``defined`` cover the node lattice grown by _sheet_margin. A probe counts where the gradient
    is defined, at least PRIOR_GRADIENT_MIN_DENSITY x the node's density and farther than
    ORIENTATION_MIN_DOT from perpendicular to the normal. A node with at least
    ``sheet["min_probes"]`` counted probes is flagged when more than
    ``sheet["max_disagreement"]`` of them give the sign opposite to its own (``along``).

    The probes depend only on the node's normal and density and on the global prior, so tiles
    that share a node flag it alike, wherever their faces cut its neighbourhood.
    """
    shape = candidates.shape
    radii, margin = _sheet_margin(spacing_xyz)
    spacing = np.asarray(spacing_xyz, float)
    angles = np.arange(SHEET_CHECK_DIRECTIONS) * (2 * np.pi / SHEET_CHECK_DIRECTIONS)
    grown = defined.shape
    gradient = gradient.reshape(-1, 3)
    defined = defined.reshape(-1)
    normals = normals.reshape(-1, 3)
    nodes = np.flatnonzero(candidates)
    flagged = np.zeros(candidates.size, bool)
    batch = 1 << 20  # bounds the per-probe temporaries
    for start in range(0, len(nodes), batch):
        part = nodes[start : start + batch]
        at_node = np.stack(np.unravel_index(part, shape), axis=1) + margin
        normal = normals[part].astype(float)
        unit = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        u = np.cross(unit, np.eye(3)[np.argmin(abs(unit), axis=1)])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(unit, u)
        positive = along.reshape(-1)[part] > 0
        floor = PRIOR_GRADIENT_MIN_DENSITY * density.reshape(-1)[part]
        counted = np.zeros(len(part), np.int64)
        against = np.zeros(len(part), np.int64)
        for radius in radii:
            for angle in angles:
                step = np.rint(radius * (np.cos(angle) * u + np.sin(angle) * v) / spacing)
                probe = np.ravel_multi_index((at_node + step[:, ::-1].astype(int)).T, grown)
                g = gradient[probe]
                magnitude = np.linalg.norm(g, axis=1)
                sign = np.sum(normal * g, axis=1) / np.maximum(magnitude, 1e-300)
                usable = defined[probe] & (magnitude >= floor) & (abs(sign) > ORIENTATION_MIN_DOT)
                counted += usable
                against += usable & ((sign > 0) != positive)
        flagged[part] = (counted >= sheet["min_probes"]) & (
            against > sheet["max_disagreement"] * counted
        )
    return flagged.reshape(shape)


def oriented(data, xyz, cal, prior=None, stats=None, sheet=None, lattice=None, orientation=None):
    """Sheet-normal targets signed outward, with weights and the nodes that keep them.

    By default (radial) a normal is signed against the direction from the calibration
    centre (or the planar axis). In a flattened scroll that fails near the plane the
    sheets were pressed into: normals there are nearly perpendicular to the radial
    direction, so a wedge of nodes is dropped and a tilted sheet takes its tilt's sign.

    With ``prior`` (a FieldPrior; --field-orientation prior-gradient) a normal is signed
    against the prior's own gradient (FieldPrior.gradient: stored values, observed or
    not) wherever it is defined, and dropped where that gradient is nearly perpendicular
    to the normal or weaker than PRIOR_GRADIENT_MIN_DENSITY x the sheet density. With
    ``sheet`` (max_disagreement, min_probes) a node so signed is also dropped where
    sheet_inconsistent flags it; ``lattice`` (lo_zyx, meta) then places ``xyz`` on the map
    lattice. The radial rule remains where the gradient is undefined. ``stats``, a dict,
    accumulates the supported nodes and their split into prior_signed, prior_dropped,
    prior_inconsistent, radial_signed and radial_dropped.
    """
    if orientation == "tile-sync" and prior is None:
        valid = np.asarray(data["support"], dtype=bool) & (
            np.linalg.norm(data["normals"], axis=-1) > 0.5
        )
        target = (data["normals"] * data["density"][..., None]).astype(np.float32)
        target[~valid] = 0
        weights = np.where(valid, 1.0, 1e-3).astype(np.float32)
        return target, weights, valid
    direction = np.asarray(cal["axis_xyz"]) if cal["mode"] == "planar" else xyz - cal["centre_xyz"]
    if cal["mode"] != "planar":
        direction[..., 2] = 0
        direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-12)
    dot = np.sum(data["normals"] * direction, axis=-1)
    valid = data["support"] & (abs(dot) > ORIENTATION_MIN_DOT)
    if prior is not None:
        if sheet is None:
            gradient, defined = prior.gradient(xyz)
        else:
            # One gradient over the lattice grown by the probe margin: the nodes' own values
            # are its interior, the same as prior.gradient(xyz) node by node.
            lo, meta = lattice
            shape = data["support"].shape
            margin = _sheet_margin(meta["spacing_xyz"])[1]
            low = np.asarray(lo) - margin
            grown = prior.gradient(coordinates(low, low + shape + 2 * margin, meta))
            inner = tuple(slice(m, m + n) for m, n in zip(margin, shape))
            gradient, defined = grown[0][inner], grown[1][inner]
        magnitude = np.linalg.norm(gradient, axis=-1)
        along = np.sum(data["normals"] * gradient, axis=-1) / np.maximum(magnitude, 1e-300)
        kept = (
            data["support"]
            & (abs(along) > ORIENTATION_MIN_DOT)
            & (magnitude >= PRIOR_GRADIENT_MIN_DENSITY * data["density"])
        )
        inconsistent = np.zeros_like(kept)
        if sheet is not None:
            inconsistent = sheet_inconsistent(
                data["normals"],
                data["density"],
                along,
                kept & defined,
                *grown,
                meta["spacing_xyz"],
                sheet,
            )
        dot = np.where(defined, along, dot)
        valid = np.where(defined, kept & ~inconsistent, valid)
        if stats is not None:
            support = data["support"]
            for name, count in (
                ("supported", support),
                ("prior_signed", support & defined & valid),
                ("prior_dropped", support & defined & ~kept),
                ("prior_inconsistent", defined & inconsistent),
                ("radial_signed", support & ~defined & valid),
                ("radial_dropped", support & ~defined & ~valid),
            ):
                stats[name] = stats.get(name, 0) + int(np.count_nonzero(count))
    target = (
        data["normals"] * np.where(dot >= 0, 1.0, -1.0)[..., None] * data["density"][..., None]
    ).astype(np.float32)
    target[~valid] = 0
    weights = np.where(valid, 1.0, 1e-3).astype(np.float32)
    return target, weights, valid


# A prior-gradient run whose radial fallback exceeds this share is reported as a warning.
RADIAL_FALLBACK_WARNING = 0.05
ORIENTATION_CLASSES = (
    "prior_signed",
    "prior_dropped",
    "prior_inconsistent",
    "radial_signed",
    "radial_dropped",
)


def _orientation_receipt(rule, *counters):
    """The orientation rule with its node counts and shares, also logged on stderr.

    The ORIENTATION_CLASSES partition the supported nodes (prior_inconsistent: dropped by
    the sheet check); radial_fallback is the sum of the two radial ones.
    """
    total = dict.fromkeys(("supported", *ORIENTATION_CLASSES), 0)
    for counter in counters:
        for name, count in counter.items():
            total[name] += int(count)
    total["radial_fallback"] = total["radial_signed"] + total["radial_dropped"]
    supported = total["supported"]
    shares = {
        name + "_share": total[name] / supported if supported else None
        for name in (*ORIENTATION_CLASSES, "radial_fallback")
    }
    receipt = dict(
        rule, counted="each solved observation box once, halos included", **total, **shares
    )
    if supported:
        share = {name: f"{value:.1%}" for name, value in shares.items()}
        warning = "WARNING: " if shares["radial_fallback_share"] > RADIAL_FALLBACK_WARNING else ""
        print(
            f"[field] {warning}orientation prior-gradient over {supported} supported nodes: "
            f"prior gradient signed {share['prior_signed_share']}, dropped "
            f"{share['prior_dropped_share']}, dropped by the sheet check "
            f"{share['prior_inconsistent_share']}; radial fallback {share['radial_fallback_share']} "
            f"(signed {share['radial_signed_share']}, dropped {share['radial_dropped_share']})",
            file=sys.stderr,
            flush=True,
        )
    return receipt


def initial_field(xyz, meta, cal):
    if cal["mode"] == "planar":
        return (
            np.sum((xyz - meta["origin_xyz"]) * cal["axis_xyz"], axis=-1)
            * cal["mean_density_per_um"]
        )
    radius = np.linalg.norm((xyz - cal["centre_xyz"])[..., :2], axis=-1)
    first = np.linalg.norm((np.array(meta["origin_xyz"]) - cal["centre_xyz"])[:2])
    return (radius - first) * cal["mean_density_per_um"]


def map_axes(meta, geometry, lo, hi):
    return [
        np.clip(
            (
                geometry["origin_xyz"][2 - i]
                - meta["origin_xyz"][2 - i]
                + np.arange(a, b) * geometry["spacing_xyz"][2 - i]
            )
            / meta["spacing_xyz"][2 - i],
            0,
            meta["shape_zyx"][i] - 1,
        )
        for i, (a, b) in enumerate(zip(lo, hi))
    ]
