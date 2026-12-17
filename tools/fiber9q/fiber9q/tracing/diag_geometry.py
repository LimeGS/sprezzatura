"""Compare T=1 field shapes at the same S1A annotation coordinates.

Widths measure the model response along isolated cross sections. Parallel pairs are
local diagnostics. Other fibres may exist even where no tree is annotated.
"""

import itertools
import struct
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from . import map_charts as charts
from . import map_profiles as ref
from .map_models import LABELS

# 48 intervals between the two annotated centres, plus half a gap per side.
_AXIS = np.arange(-24, 73) / 48
_BANDS = {"27–72": (3, 8), "72–90": (8, 10), "90–108": (10, 12)}


def _parents(truth, runs):
    # ref._read has already checked every run and the exact payload length.
    trees = [0]
    with truth.open("rb") as handle:
        handle.seek(4)
        for _ in range(int(runs[-1])):
            _, tree, n = struct.unpack("<IiI", handle.read(12))
            trees.append(tree)
            handle.seek(12 * n, 1)
    return np.array(trees, np.int32)[runs]


def _pairs(row, truth):
    """Pick one transverse connector per distinct unordered annotation-tree pair."""
    p, runs, family = ref._read(row, truth)
    parent = _parents(truth, runs)
    edge = np.minimum(p, np.array(row["shape"]) - 1 - p).min(1)
    i = (
        np.flatnonzero(
            (runs[:-8] == runs[8:]) & (family[4:-4] != 255) & (edge[4:-4] >= 6)
        )
        + 4
    )
    tangent = p[i + 4] - p[i - 4]
    norm = np.linalg.norm(tangent, axis=1)
    good = norm >= 3
    i, tangent = i[good], tangent[good] / norm[good, None]
    # Uniformly limit query sites, keeping the full set of potential neighbours.
    count = min(4096, len(i))
    sites = np.arange(count) * len(i) // max(1, count)
    neighbours = cKDTree(p[i]).query_ball_point(p[i[sites]], 12, return_sorted=True)
    pairs = {}
    for a, indices in zip(sites, neighbours, strict=True):
        b = np.asarray(indices, dtype=np.intp)
        b = b[(parent[i[b]] != parent[i[a]]) & (family[i[b]] == family[i[a]])]
        if not b.size:
            continue
        delta = p[i[b]] - p[i[a]]
        d = np.linalg.norm(delta, axis=1)
        ok = (
            (d < 12)
            & (abs(tangent[b] @ tangent[a]) >= np.cos(np.deg2rad(20)))
            & (abs(delta @ tangent[a]) <= 0.25 * d)
            & (abs((delta * tangent[b]).sum(1)) <= 0.25 * d)
        )
        if not ok.any():
            continue
        # Apply the lower limit to the nearest transverse neighbour. An
        # oblique sample farther along that same fibre can exceed 27 µm.
        k = np.argmin(np.where(ok, d, np.inf))
        if d[k] < 3:
            continue
        left, right = sorted((i[a], i[b[k]]), key=parent.__getitem__)
        pairs.setdefault((parent[left], parent[right]), set()).add((d[k], left, right))
    # Use a median-distance observation. Reject connectors where the nearest
    # trace to the midpoint belongs to a third tree (including unknown families).
    rows = [sorted(values)[len(values) // 2] for values in pairs.values()]
    ab = np.array([r[1:] for r in rows], dtype=np.intp).reshape(-1, 2)
    if len(ab):
        _, near = cKDTree(p).query(p[ab].mean(1))
        ab = ab[(parent[ab] == parent[near, None]).any(1)]
    left, right = ab.T
    delta = p[right] - p[left]
    loc = p[left, None] + delta[:, None] * _AXIS[None, :, None]
    return loc, family[left], np.linalg.norm(delta, axis=1)


def _sample(maps, loc, family=None):
    """Interpolate sparse trilinear samples, using FP32 sums as in map_profiles."""
    result = np.zeros(loc.shape[:2])
    lo = np.clip(np.floor(loc).astype(np.int32), 0, np.array(maps.shape[1:]) - 2)
    w = np.clip(loc - lo, 0, 1)
    for corner in itertools.product((0, 1), repeat=3):
        coords = tuple((lo + corner).transpose(2, 0, 1))
        vh = maps[(slice(None), *coords)]
        p = vh[0] + vh[1]
        if not (np.all((vh >= 0) & (vh <= 1)) and np.all(p <= 1.00001)):
            raise ValueError("Invalid map response")
        values = (
            np.clip(p, 0, 1)
            if family is None
            else np.where(family[:, None] == 1, vh[0], vh[1])
        )
        result += np.where(corner, w, 1 - w).prod(2) * values
    return result


def _masks(y):
    """Recover per-ray masks under the existing map_profiles._summary rules."""
    maximum = y.max(1)
    top = np.isclose(y, maximum[:, None], rtol=0.0, atol=1e-12)
    first = top.argmax(1)
    last = len(ref._GRID) - 1 - top[:, ::-1].argmax(1)
    offset = (ref._GRID[first] + ref._GRID[last]) / 2
    peak = (
        (maximum >= 0.5)
        & (abs(offset) <= 1.5)
        & (top.sum(1) == last - first + 1)
        & (last - first < len(ref._GRID) - 1)
    )
    below = y < maximum[:, None] / 2
    index = np.arange(len(ref._GRID))
    width = (
        peak
        & (below & (index < first[:, None])).any(1)
        & (below & (index > last[:, None])).any(1)
    )
    return peak, width, np.abs(offset) * ref._PITCH


def _profiles(samples):
    masks = {k: _masks(y) for k, y in samples.items()}
    peaks = np.logical_and.reduce([m[0] for m in masks.values()])
    widths = np.logical_and.reduce([m[1] for m in masks.values()])
    rows = {}
    for k, y in samples.items():
        peak, width, offset = masks[k]
        radial = 0.5 * (y[:, : ref._MID + 1][:, ::-1] + y[:, ref._MID :])
        rows[k] = {
            "support": len(y),
            "detected": int(peak.sum()),
            "undetected": int((~peak).sum()),
            "fwhm_valid": int(width.sum()),
            "fwhm_censored": int((peak & ~width).sum()),
            "common_peaks": int(peaks.sum()),
            "common_widths": int(widths.sum()),
            "fwhm_um": ref._summary(y[widths])["fwhm_um"],
            "peak_abs_um": float(np.median(offset[peaks])) if peaks.any() else None,
            "contrast": float((radial[:, 0] - radial[:, 12]).mean())
            if len(y)
            else None,
            "mean_profile": radial.mean(0).tolist()
            if len(y)
            else [None] * radial.shape[1],
        }
    return rows


def _saddle(y, distance):
    """Measure a central dip relative to the weaker endpoint neighbourhood."""
    # Search within 20% of the gap (at most 1.5 voxels) of each tree.
    radius = np.minimum(0.2, 1.5 / distance)
    windows = [abs(_AXIS - a) <= radius[:, None] for a in (0, 1)]
    low = np.minimum.reduce([np.where(w, y, 0).max(1) for w in windows])
    both = low >= 0.5
    trough = y[:, (1 / 3 <= _AXIS) & (_AXIS <= 2 / 3)].min(1)
    depth = np.maximum(0, 1 - trough / np.where(both, low, 1))
    separate = np.zeros(len(y), bool)
    for j in np.flatnonzero(both & (depth >= 0.2 - 1e-12)):
        # Also require the local maxima themselves to clear the dip,
        # even if a window's largest value is on its outer boundary.
        peaks = find_peaks(
            np.round(y[j], 12), height=max(0.5, round(trough[j] / 0.8, 12))
        )[0]
        separate[j] = all(w[j, peaks].any() for w in windows)
    return both, depth, separate


def _parallels(samples, distance):
    scores = {k: _saddle(y, distance) for k, y in samples.items()}
    paired = np.logical_and.reduce([s[0] for s in scores.values()])

    def summarize(k, mask):
        y = samples[k][mask]
        both, depth, separate = scores[k]
        common = mask & paired
        return {
            "support": len(y),
            "both": int(both[mask].sum()),
            "common": int(common.sum()),
            "two_peaks": int(separate[mask].sum()),
            "two_peak_rate": float(separate[mask].mean()) if len(y) else None,
            "valley_depth": float(depth[common].mean()) if common.any() else None,
            "mean_profile": y.mean(0).tolist() if len(y) else [None] * len(_AXIS),
        }

    return {
        k: {
            **summarize(k, np.ones(len(distance), bool)),
            "by_distance": {
                label: summarize(k, (distance >= lo) & (distance < hi))
                for label, (lo, hi) in _BANDS.items()
            },
        }
        for k in samples
    }


def measure(row: dict, truth: Path, paths: dict[str, Path]) -> dict:
    """Sample each T=1 V/H file at identical isolated rays and parallel pairs."""
    if not paths:
        raise ValueError("Expected at least one map")
    rays, _, _ = ref._sections(row, truth)
    links, family, distance = _pairs(row, truth)
    shape = (2, *row["shape"])
    profiles, parallels = {}, {}
    for model, path in paths.items():
        if path.stat().st_size != np.prod(shape) * 4:
            raise ValueError("Invalid map size")
        maps = np.memmap(path, "<f4", "r", shape=shape)
        profiles[model] = _sample(maps, rays)
        parallels[model] = _sample(maps, links, family)
        del maps
    return {
        "cube": row["id"],
        "order": list(paths),
        "profiles": _profiles(profiles),
        "parallels": _parallels(parallels, distance),
    }


def _mean(values):
    numbers = [n for n in values if n is not None]
    return float(np.mean(numbers)) if numbers else None


def _combine(rows):
    out = {}
    for key, item in rows[0].items():
        values = [r[key] for r in rows]
        if key == "by_distance":
            out[key] = {k: _combine([v[k] for v in values]) for k in _BANDS}
        elif key == "mean_profile":
            out[key] = [_mean(x) for x in zip(*values, strict=True)]
        elif isinstance(item, int):
            out[key] = sum(values)
        else:
            out[key] = _mean(values)
            out[key + "_cubes"] = sum(v is not None for v in values)
    return out


def aggregate(docs: list[dict]) -> dict:
    """Sum counts. Average each metric equally across contributing cubes."""
    ids = [d["cube"] for d in docs]
    if (
        not docs
        or len(ids) != len(set(ids))
        or any(d["order"] != docs[0]["order"] for d in docs)
    ):
        raise ValueError("Expected distinct cubes with paired model order")
    order = docs[0]["order"]
    return {
        "cubes": ids,
        "order": order,
        "radii_um": (ref._GRID[ref._MID :] * ref._PITCH).tolist(),
        "fraction": _AXIS.tolist(),
        **{
            key: {m: _combine([d[key][m] for d in docs]) for m in order}
            for key in ("profiles", "parallels")
        },
    }


def _label(model):
    key, _, suffix = model.partition("_")
    methods = {"prob": "prob.", "logit": "logits", "rank": "rangos"}
    return (
        f"{key} · {methods[suffix]}" if suffix in methods else LABELS.get(model, model)
    )


def _color(model, index):
    if model in charts._MODELS:
        return charts._MODELS[model][1]
    return ("#73379d", "#0e6d9f", "#907009")[index % 3]


def _curve(ax, order, rows, x, title, xlabel):
    charts._style(ax, title)
    for j, k in enumerate(order):
        y = np.array(rows[k]["mean_profile"], float)
        ax.plot(
            x,
            y,
            color=_color(k, j),
            lw=2,
            linestyle="-" if k in LABELS else "--",
            marker="osD^vPX"[j % 7],
            ms=5,
            markevery=(j % 3, max(3, len(x) // 8)),
        )
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(xlabel, color=charts._MUTED, labelpad=5)
    ax.xaxis.set_major_formatter(lambda x, _: charts._number(round(x, 3)))


def _fmt(n):
    if n is None:
        return "—"
    if isinstance(n, int):
        return f"{n:,}".replace(",", " ")
    return f"{n:.2f}".replace(".", ",")


def _percent(n):
    return None if n is None else n * 100


def _table(fig, order, headers, data):
    zone = fig.add_axes((0.055, 0.132, 0.916, 0.30))
    zone.set_axis_off()
    xs = np.linspace(0.18, 0.938, len(headers))
    for x, h in zip(xs, headers, strict=True):
        zone.text(
            x, 1, h, ha="center", va="bottom", color=charts._INK, size=10, weight="bold"
        )
    for j, k in enumerate(order):
        y = 1 - (j + 0.5) / len(order)
        color = _color(k, j)
        if not j % 2:
            zone.axhspan(
                y - 0.5 / len(order), y + 0.5 / len(order), color="#f1f6f8", zorder=-1
            )
        zone.text(
            0.01,
            y,
            _label(k),
            ha="left",
            va="center",
            weight="bold",
            color=color,
            size=11,
        )
        for x, n in zip(xs, data(k), strict=True):
            zone.text(
                x, y, _fmt(n), ha="center", va="center", color=charts._INK, size=11
            )
    zone.set_ylim(0, 1)


def plot(dest: Path, summary: dict) -> None:
    """Render equal-cube curves, pooled counts and paired estimates."""
    order = summary["order"]
    profiles = summary["profiles"]
    p = profiles[order[0]]
    fig = charts._panel(
        "Respuesta transversal sobre los mismos ejes anotados   /   T = 1",
        "El perfil y el contraste incluyen todos los diámetros. El contraste resta la respuesta a 27 µm del valor central. Los recuentos suman los cubos.\n"
        "El ancho a media altura y el desplazamiento absoluto del pico promedian las medianas por cubo con soporte común. Describen el mapa de respuesta.",
    )
    fig.text(
        0.057,
        0.837,
        f"{_fmt(p['support'])} diámetros   ·   {_fmt(p['common_peaks'])} con pico en todos los mapas   ·   {_fmt(p['common_widths'])} con ancho medible en todos los mapas",
        color=charts._MUTED,
        size=12,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(top=0.755, bottom=0.54, left=0.08, right=0.97, wspace=0.35)
    _curve(
        a,
        order,
        profiles,
        summary["radii_um"],
        "Presencia media · V + H",
        "Distancia al eje (µm)",
    )
    charts._style(b, "Fracción de diámetros por mapa (%)")
    b.grid(False)
    b.set_yticks(range(len(order)), [_label(k) for k in order], fontsize=9)
    b.invert_yaxis()
    b.set_xlim(0, 100)
    start = np.zeros(len(order))
    for field, color, name in (
        ("fwhm_valid", "#007b74", "Ancho válido"),
        ("fwhm_censored", "#e79a3d", "Ancho censurado"),
        ("undetected", "#acbeca", "Sin pico central"),
    ):
        size = (
            np.array([profiles[k][field] for k in order]) * 100 / max(1, p["support"])
        )
        b.barh(
            range(len(order)), size, left=start, color=color, label=name, height=0.73
        )
        start += size
    b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.31),
        frameon=False,
        ncol=3,
        labelcolor=charts._INK,
        fontsize=9,
    )
    _table(
        fig,
        order,
        [
            "Sin pico",
            "Censurados",
            "Válidos",
            "Ancho (µm)",
            "Desvío (µm)",
            "Centro",
            "Contraste",
        ],
        lambda k: (
            [
                profiles[k][key]
                for key in (
                    "undetected",
                    "fwhm_censored",
                    "fwhm_valid",
                    "fwhm_um",
                    "peak_abs_um",
                )
            ]
            + [profiles[k]["mean_profile"][0], profiles[k]["contrast"]]
        ),
    )
    charts._save(fig, dest / "profiles.png")

    parallel = summary["parallels"]
    p = parallel[order[0]]
    fig = charts._panel(
        "Separación de fibras paralelas de la misma familia   /   T = 1",
        "Se exigen dos máximos locales ≥ 0,5 y una caída central ≥ 20 % respecto del extremo menor. El valle se mide en pares con ambos extremos visibles en todos los mapas.\n"
        "Las curvas y las tasas incluyen los pares sin detección. Los recuentos se suman y los promedios dan igual peso a cada cubo con datos. Los intervalos excluyen el límite superior.",
    )
    fig.text(
        0.057,
        0.837,
        f"Pares de árboles distintos · {_fmt(p['support'])}   /   Visibles en todos los mapas · {_fmt(p['common'])}   /   Cada curva usa el canal de la familia anotada",
        color=charts._MUTED,
        size=12,
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(top=0.755, bottom=0.54, wspace=0.25)
    for ax, band in zip(axes, _BANDS, strict=True):
        group = {k: parallel[k]["by_distance"][band] for k in order}
        n = group[order[0]]["support"]
        _curve(
            ax,
            order,
            group,
            summary["fraction"],
            f"{band} µm  ·  n = {n}",
            "Ejes anotados en 0 y 1",
        )
        ax.set_xticks([-0.5, 0, 0.5, 1, 1.5])
        for x in (0, 1):
            ax.axvline(x, color=charts._MUTED, ls=":", lw=1, zorder=-1)

    def cells(k):
        r = parallel[k]
        return [
            r["both"],
            r["two_peaks"],
            _percent(r["two_peak_rate"]),
            _percent(r["valley_depth"]),
            *[_percent(r["by_distance"][b]["two_peak_rate"]) for b in _BANDS],
        ]

    _table(
        fig,
        order,
        [
            "Ambos ≥ 0,5",
            "Dos picos",
            "Dos picos (%)",
            "Valle (%)",
            *[f"{b} µm (%)" for b in _BANDS],
        ],
        cells,
    )
    charts._save(fig, dest / "parallels.png")
