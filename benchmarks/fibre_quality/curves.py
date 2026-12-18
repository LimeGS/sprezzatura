"""Polylines in one voxel frame, and readers for the trace and reference formats in use.

Every reader returns ``Curve`` objects in XYZ voxel coordinates of one chosen frame. The caller
states the frame change of each input with ``scale`` and ``offset``: ``xyz = raw * scale + offset``.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Curve:
    """One connected polyline. ``wrap`` is the known wrap index for synthetic truth only."""

    id: str
    xyz: np.ndarray
    family: str = "unknown"
    wrap: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def length(self) -> float:
        if len(self.xyz) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.xyz, axis=0), axis=1).sum())


def resample(xyz: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every ``step`` voxels of arc length or closer, and their arc positions."""
    xyz = np.asarray(xyz, np.float64)
    seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    if arc[-1] <= 0:
        return xyz[:1].copy(), np.zeros(1)
    n = max(int(np.ceil(arc[-1] / step)), 1)
    s = np.linspace(0.0, arc[-1], n + 1)
    out = np.stack([np.interp(s, arc, xyz[:, k]) for k in range(3)], axis=1)
    return out, s


def _frame(xyz, scale, offset):
    return np.asarray(xyz, np.float64) * float(scale) + np.asarray(offset, np.float64)


def load_afv(path, scale=1.0, offset=(0.0, 0.0, 0.0), limit=None) -> list[Curve]:
    """Read an AFV v1 SQLite archive (``fibers`` + ``blocks`` of little-endian float64 XYZ)."""
    db = sqlite3.connect(
        Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    )
    try:
        cols = {r[1] for r in db.execute("PRAGMA table_info(fibers)")}
        fam = "family" if "family" in cols else "'unknown'"
        rows = db.execute(
            f"SELECT id,{fam},annotation FROM fibers ORDER BY id"
        ).fetchall()
        curves = []
        for fid, family, annotation in rows[:limit]:
            parts = [
                np.frombuffer(raw, "<f8").reshape(-1, 3)
                for (raw,) in db.execute(
                    "SELECT points FROM blocks WHERE fiber_id=? ORDER BY first_segment",
                    (fid,),
                )
            ]
            if not parts:
                continue
            pts = np.concatenate([parts[0]] + [p[1:] for p in parts[1:]])
            family = family or "unknown"
            if family == "unknown" and annotation:
                tag = (json.loads(annotation).get("hv_classification") or {}).get(
                    "manual_tag"
                )
                family = tag if tag in ("V", "H") else family
            curves.append(Curve(str(fid), _frame(pts, scale, offset), str(family)))
        return curves
    finally:
        db.close()


def load_traces_json(path, scale=1.0, offset=(0.0, 0.0, 0.0)) -> list[Curve]:
    """Read ``{"curves": [{"id", "family", "points_xyz"}]}`` or a bare curve list."""
    data = json.loads(Path(path).read_text())
    items = data["curves"] if isinstance(data, dict) else data
    return [
        Curve(
            str(c["id"]),
            _frame(c["points_xyz"], scale, offset),
            str(c.get("family", "unknown")),
        )
        for c in items
        if len(c["points_xyz"]) >= 2
    ]


def load_npz(path, scale=1.0, offset=(0.0, 0.0, 0.0)) -> list[Curve]:
    """Read M×3 ``points_xyz`` with K+1 ``offsets`` and optional ``chain_ids`` / ``family``."""
    with np.load(path, allow_pickle=False) as d:
        pts, off = d["points_xyz"], d["offsets"]
        ids = d["chain_ids"] if "chain_ids" in d else np.arange(len(off) - 1)
        fam = d["family"] if "family" in d else np.array(["unknown"] * (len(off) - 1))
    return [
        Curve(str(ids[k]), _frame(pts[off[k] : off[k + 1]], scale, offset), str(fam[k]))
        for k in range(len(off) - 1)
        if off[k + 1] - off[k] >= 2
    ]


def load_spzfibr(path, scale=1.0, offset=(0.0, 0.0, 0.0)) -> list[Curve]:
    """Read ``sprezzatura fibres`` output ``fibres.bin``: magic ``SPZFIBR1``, then records of
    family byte (0 V, 1 H), uint32 point count and that many float32 XYZ sample indices."""
    data = Path(path).read_bytes()
    if data[:8] != b"SPZFIBR1":
        raise ValueError(f"{path}: not a SPZFIBR1 file")
    out, pos, k = [], 8, 0
    while pos < len(data):
        if len(data) - pos < 5 or data[pos] not in (0, 1):
            raise ValueError(f"{path}: invalid SPZFIBR1 record header")
        family = "V" if data[pos] == 0 else "H"
        n = int(np.frombuffer(data, "<u4", 1, pos + 1)[0])
        if n < 2 or n > (len(data) - pos - 5) // 12:
            raise ValueError(f"{path}: invalid SPZFIBR1 point count")
        pts = np.frombuffer(data, "<f4", 3 * n, pos + 5).reshape(n, 3)
        pos += 5 + 12 * n
        out.append(Curve(str(k), _frame(pts, scale, offset), family))
        k += 1
    return out


def _trace_scale(fiber: dict) -> float:
    """Grid the fibre was traced on (L0 voxels per trace voxel), as spiralfiteval reads it."""
    c = Counter(
        float(s["trace_to_base_scale"])
        for s in (
            cp.get("segment_to_next") or {} for cp in fiber.get("control_points") or []
        )
        if s.get("trace_to_base_scale")
    )
    return max(c, key=lambda v: (c[v], v)) if c else 1.0


def load_eval_fibres(directory, level=2, min_points=20) -> list[Curve]:
    """Read the organisers' Paris 4 ``eval_fibers/*.json`` into level-``level`` voxel centres.

    A point traced on a grid ``s`` times coarser than L0 sits at L0 ``p + (s - 1) / 2``; the
    level-L index of an L0 position ``q`` is ``(q - (2**L - 1) / 2) / 2**L`` (spiralfiteval).
    """
    out = []
    for f in sorted(Path(directory).glob("*.json")):
        d = json.loads(f.read_text())
        s = _trace_scale(d)
        q = np.asarray(d["line_points"], np.float64) + (s - 1) / 2
        p = (q - (2**level - 1) / 2) / 2**level
        if len(p) >= min_points:
            tag = (d.get("hv_classification") or {}).get("automatic_tag") or "unknown"
            out.append(Curve(f.stem, p, str(tag)))
    return out


def load_nml_reference(path, scale=1.0, offset=(0.0, 0.0, 0.0)) -> list[Curve]:
    """Read a fiber-continuity reference JSON (WEBKNOSSOS trees). Each nonbranch path is a curve
    whose id is ``<tree>/<path>``; the tree id is kept in ``meta['tree']``."""
    data = json.loads(Path(path).read_text())
    out = []
    for tree in data["trees"]:
        tid = str(tree["attributes"]["id"])
        nodes = {n["id"]: np.asarray(n["xyz"], np.float64) for n in tree["nodes"]}
        adj: dict = {k: [] for k in nodes}
        for e in tree["edges"]:
            adj[e["source"]].append(e["target"])
            adj[e["target"]].append(e["source"])
        seen = set()
        ends = [k for k, v in adj.items() if len(v) != 2] or list(adj)[:1]
        n = 0
        for start in ends:
            for nxt in adj[start]:
                if (start, nxt) in seen:
                    continue
                path = [start, nxt]
                seen |= {(start, nxt), (nxt, start)}
                while len(adj[path[-1]]) == 2 and path[-1] not in ends:
                    a, b = adj[path[-1]]
                    step = b if a == path[-2] else a
                    if (path[-1], step) in seen:
                        break
                    seen |= {(path[-1], step), (step, path[-1])}
                    path.append(step)
                xyz = _frame(np.stack([nodes[k] for k in path]), scale, offset)
                out.append(Curve(f"{tid}/{n}", xyz, meta={"tree": tid}))
                n += 1
    return out


def load_any(path, scale=1.0, offset=(0.0, 0.0, 0.0)) -> list[Curve]:
    """Pick a reader from the path: AFV, NPZ, eval-fibre folder, reference JSON or trace JSON."""
    p = Path(path)
    if p.is_dir():
        curves = load_eval_fibres(p)
        for curve in curves:
            curve.xyz = _frame(curve.xyz, scale, offset)
        return curves
    if p.suffix == ".afv":
        return load_afv(p, scale, offset)
    if p.suffix == ".npz":
        return load_npz(p, scale, offset)
    if p.suffix == ".bin":
        return load_spzfibr(p, scale, offset)
    head = json.loads(p.read_text())
    if isinstance(head, dict) and "trees" in head:
        return load_nml_reference(p, scale, offset)
    return load_traces_json(p, scale, offset)


def tree_of(curve: Curve) -> str:
    """Reference identity used for switch counting: the tree when known, else the curve."""
    return str(curve.meta.get("tree", curve.id))
