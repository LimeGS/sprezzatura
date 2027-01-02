"""Pinned Dataset004 inputs and continuous in-cube skeleton chains."""

from __future__ import annotations

import csv
import hashlib
import itertools
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

BASE = "https://dl.ash2txt.org/datasets/fiber-skeletons/Dataset004_sk-fibers-binary-20250728/"
UM = 7.91


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cases(root: Path, download: bool = False) -> Iterator[tuple[Path, Path, str]]:
    with Path(__file__).with_name("dataset004.csv").open() as file:
        rows = list(csv.DictReader(file))
    if len({r["ct"] for r in rows}) != 31 or len(rows) != 31:
        raise ValueError("expected 31 unique CT volumes")
    for row in rows:
        for kind, remote in (("ct", "imagesTr"), ("nml", "nml")):
            path = root / kind / row[kind]
            if download and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(".part")
                urllib.request.urlretrieve(BASE + remote + "/" + path.name, temp)
                if digest(temp) != row[kind + "_sha256"]:
                    raise ValueError(f"download digest mismatch: {path}")
                temp.replace(path)
            if digest(path) != row[kind + "_sha256"]:
                raise ValueError(f"input digest mismatch: {path}")
        yield root / "ct" / row["ct"], root / "nml" / row["nml"], row["ct_sha256"]


@dataclass
class Chain:
    tree: int
    points: np.ndarray  # local ZYX vertices, including clipped endpoints
    edges: np.ndarray  # original node ids per segment, in traversal order


def clip(
    points: np.ndarray, edges: np.ndarray, side: int, tree: int
) -> Iterator[Chain]:
    """Intersect each segment with [0,side-1]^3. Never join across missing CT."""
    p = points[:-1]
    d = np.diff(points, axis=0)
    moving = d != 0
    safe = np.where(moving, d, 1)
    a, b = -p / safe, (side - 1 - p) / safe
    lo = np.maximum(0, np.where(moving, np.minimum(a, b), -np.inf).max(1))
    hi = np.minimum(1, np.where(moving, np.maximum(a, b), np.inf).min(1))
    valid = (hi > lo) & np.all(moving | ((p >= 0) & (p <= side - 1)), axis=1)
    ix = np.flatnonzero(valid)
    if not ix.size:
        return
    breaks = (np.diff(ix) != 1) | (hi[ix[:-1]] < 1) | (lo[ix[1:]] > 0)
    for run in np.split(ix, np.flatnonzero(breaks) + 1):
        start, end = run[0], run[-1]
        v = points[start : end + 2].copy()
        v[0] = p[start] + lo[start] * d[start]
        v[-1] = p[end] + hi[end] * d[end]
        yield Chain(tree, np.clip(v, 0, side - 1), edges[run])


def paths(
    tree: ET.Element, origin: np.ndarray, side: int, stats: dict
) -> Iterator[Chain]:
    """Contract only linked coincident nodes. Trace undirected edges exactly once."""
    nodes = {
        int(n.attrib["id"]): tuple(float(n.attrib[k]) for k in "zyx")
        for n in tree.iter("node")
    }
    pairs = [
        (int(e.attrib["source"]), int(e.attrib["target"])) for e in tree.iter("edge")
    ]
    root = {u: u for u in nodes}

    def find(u: int) -> int:
        while root[u] != u:
            root[u] = root[root[u]]
            u = root[u]
        return u

    for u, v in pairs:
        if nodes[u] == nodes[v]:
            root[find(u)] = find(v)
            stats["zero_links"] += 1
    adj = defaultdict(list)
    for i, (u, v) in enumerate(pairs):
        if nodes[u] != nodes[v]:
            adj[find(u)].append((i, u, v))
            adj[find(v)].append((i, v, u))
    stats["branches"] += sum(len(a) > 2 for a in adj.values())
    used = set()
    for start in sorted(adj, key=lambda n: (len(adj[n]) == 2, n)):
        for arc in adj[start]:
            if arc[0] in used:
                continue
            edges = []
            while True:
                i, u, v = arc
                used.add(i)
                edges.append((u, v))
                options = adj[find(v)]
                if len(options) != 2:
                    break
                arc = options[0] if options[0][0] != i else options[1]
                if arc[0] in used:
                    break
            vertices = (
                np.array([nodes[edges[0][0]]] + [nodes[v] for _, v in edges]) - origin
            )
            stats["source_um"] += (
                np.linalg.norm(np.diff(vertices, axis=0), axis=1).sum() * UM
            )
            yield from clip(vertices, np.asarray(edges), side, int(tree.attrib["id"]))


def read(ct_path: Path, nml: Path) -> tuple[np.ndarray, np.ndarray, list[Chain], dict]:
    ct = tifffile.memmap(ct_path, mode="r")
    _, z, y, x, size, _ = ct_path.stem.split("_")
    origin = np.array([z, y, x], int)
    side = int(size)
    doc = ET.parse(nml)
    box = doc.find("./parameters/userBoundingBox[@name='Full Cube']")
    scale = doc.find("./parameters/scale")
    if (
        ct.dtype != np.uint8
        or ct.shape != (side,) * 3
        or side not in (256, 512)
        or box is None
        or scale is None
        or scale.get("unit") != "micrometer"
        or any(float(scale.attrib[k]) != UM for k in "xyz")
        or any(int(box.attrib[k]) != side for k in ("width", "height", "depth"))
        or not np.array_equal(origin, [int(box.attrib["topLeft" + k]) for k in "ZYX"])
    ):
        raise ValueError(f"unregistered volume: {ct_path}")
    stats = {"zero_links": 0, "branches": 0, "source_um": 0.0}
    chains = list(
        itertools.chain.from_iterable(
            paths(t, origin, side, stats) for t in doc.iter("thing")
        )
    )
    if not chains:
        raise ValueError("no in-box edges")
    return ct, origin, chains, stats


def resample(chain: Chain) -> tuple[np.ndarray, np.ndarray, float]:
    """One midpoint per equal arc bin of at most one CT voxel."""
    d = np.linalg.norm(np.diff(chain.points, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(d)]
    count = int(np.ceil(s[-1]))
    step = s[-1] / count
    at = (np.arange(count) + 0.5) * step
    i = np.searchsorted(s, at, side="right") - 1
    return (
        chain.points[i]
        + (chain.points[i + 1] - chain.points[i]) * ((at - s[i]) / d[i])[:, None],
        chain.edges[i],
        step,
    )
