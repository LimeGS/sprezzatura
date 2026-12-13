"""Preserve mesh correspondence during decimation and CT prefetch."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .util import atomic_json, file_sha

from .scroll_files import _json


# --- render-ct --------------------------------------------------------------------------


def _indexed_mesh(reader):
    """(vertices_xyz, faces) of a single-level bundle, faces as 0-based vertex rows."""
    reader.validate()
    ids, vertices = [], []
    for row in reader.db.execute("SELECT id,x,y,z FROM vertices ORDER BY id"):
        ids.append(row[0])
        vertices.append(row[1:])
    ids = np.asarray(ids, np.int64)
    faces = np.asarray(
        reader.db.execute("SELECT a,b,c FROM faces ORDER BY id").fetchall(), np.int64
    )
    reader.validate()
    return np.asarray(vertices, np.float64), np.searchsorted(ids, faces)


class DecimationRefused(ValueError):
    """The edge collapse returned no mesh (e.g. non-manifold edges); render the source mesh."""


def _collapsible(vertices, faces):
    """Drop degenerate faces and give every fan of a vertex its own copy of that vertex.

    libigl's edge collapse closes the boundary with a vertex at infinity and refuses a mesh
    that is then not edge-manifold. One vertex where two sheets or two boundary loops touch
    is enough, and whole-scroll isosurfaces have a few (68 of 821,728 on a PHerc0175A
    level): the collapse then returns an empty mesh. Geometry is unchanged: copies share the
    position, and only faces of (near-)zero area are dropped.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first, second = (
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    area = 0.5 * np.linalg.norm(np.cross(first, second), axis=1)
    keep = area > 1e-6 * np.median(area) if len(area) else np.zeros(0, bool)
    faces = faces[keep]
    count = len(faces)
    # Corners (face, slot) of faces that share an edge belong to one fan at both endpoints.
    corner = np.arange(3 * count, dtype=np.int64).reshape(count, 3)
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    corner_a, corner_b = corner.ravel(), corner[:, [1, 2, 0]].ravel()
    low = np.where(a < b, corner_a, corner_b)
    high = np.where(a < b, corner_b, corner_a)
    key = np.minimum(a, b) * np.int64(len(vertices)) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    i, j = order[:-1][same], order[1:][same]
    # libigl does not return on an edge with three or more faces, and needs one orientation.
    if (len(same) > 1 and (same[1:] & same[:-1]).any()) or ((a[i] < b[i]) == (a[j] < b[j])).any():
        raise DecimationRefused("mesh has non-manifold or inconsistently oriented edges")
    rows, cols = np.concatenate([low[i], high[i]]), np.concatenate([low[j], high[j]])
    fans, label = connected_components(
        coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(3 * count, 3 * count)),
        directed=False,
    )
    pair, inverse = np.unique(faces.ravel() * np.int64(max(fans, 1)) + label, return_inverse=True)
    owner = pair // max(fans, 1)
    extra = np.flatnonzero(np.r_[False, owner[1:] == owner[:-1]])
    identifier = owner.copy()
    identifier[extra] = len(vertices) + np.arange(len(extra))
    vertices = np.concatenate([vertices, vertices[owner[extra]]])
    return vertices, identifier[inverse].reshape(-1, 3), int((~keep).sum()), len(extra)


def decimate_bundle(mesh, factor, output, *, sample=200_000, seed=0):
    """Edge-collapse (libigl qslim) a single-level bundle to 1/factor of its faces.

    Rendering samples CT at every pixel of the flattened surface, so triangles only need
    to follow the surface, not the field grid: on PHerc0175A 1/9 (95 um edges) moved the
    surface by at most 1.05 um while cutting flatten+assemble ~10x. The receipt reports
    the measured deviation of a sample of original vertices from the new surface.

    Raises DecimationRefused for a mesh the collapse cannot take (an edge with three or
    more faces, mixed orientation, or an empty result); an interrupted earlier attempt in
    ``output`` is replaced, a completed one for the same request is reused.
    """
    import shutil

    from .native_mesh import import_mesh
    from .surface_mesh import MeshReader

    with MeshReader(mesh) as reader:
        meta = reader.manifest["metadata"]
        levels = reader.manifest["levels"]
        vertices, faces = _indexed_mesh(reader)
    if len(levels) != 1:
        raise ValueError("decimation needs a single-level bundle")
    output = Path(output)
    if output.exists():
        done = output / "DECIMATION.json"
        if done.is_file() and (output / "mesh/MESH.json").is_file():
            receipt = _json(done)
            if (receipt.get("factor"), receipt.get("source_faces")) == (factor, len(faces)):
                return output / "mesh", receipt
        shutil.rmtree(output)
    out_v, out_f, stats = decimate_arrays(vertices, faces, factor, sample=sample, seed=seed)
    output.mkdir(parents=True, exist_ok=True)
    source = output / "decimated.npz"
    np.savez(source, vertices_xyz=out_v, faces=out_f)
    geometry = {
        k: meta[k]
        for k in ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step")
    }
    if "spiral" in meta:
        geometry["spiral"] = meta["spiral"]
    import_mesh({"path": str(source), "sha256": file_sha(source)}, output / "mesh", geometry)
    receipt = dict(factor=factor, source_level=levels[0]["level"], **stats)
    atomic_json(output / "DECIMATION.json", receipt)
    return output / "mesh", receipt


def decimate_arrays(vertices, faces, factor, *, sample=200_000, seed=0):
    """Edge-collapse (libigl qslim) ``faces`` to 1/factor; returns vertices, faces, stats.

    ``stats`` holds the source and kept face counts, the repairs :func:`_collapsible` made
    and the distance of a sample of source vertices from the new surface, in the units of
    ``vertices`` (``deviation_um`` when those are micrometres). Raises DecimationRefused
    for a mesh the collapse cannot take.
    """
    import igl

    target = max(1, len(faces) // factor)
    clean_v, clean_f, degenerate, copies = _collapsible(vertices, faces)
    out_v, out_f, _, _ = igl.qslim(
        np.asfortranarray(clean_v), np.asfortranarray(clean_f.astype(np.int32)), target
    )
    if not len(out_f):
        raise DecimationRefused("edge collapse returned no faces; the mesh is not collapsible")
    rng = np.random.default_rng(seed)
    probe = vertices[rng.choice(len(vertices), min(sample, len(vertices)), replace=False)]
    distance = np.sqrt(
        igl.point_mesh_squared_distance(probe, out_v, np.asarray(out_f, np.int32))[0]
    )
    stats = dict(
        source_faces=len(faces),
        faces=int(len(out_f)),
        dropped_degenerate_faces=degenerate,
        split_vertex_fans=copies,
        sampled_vertices=len(probe),
        deviation_um=dict(
            p50=float(np.median(distance)),
            p99=float(np.percentile(distance, 99)),
            max=float(distance.max()),
        ),
    )
    return np.asarray(out_v, np.float64), np.asarray(out_f, np.int64), stats


def micrometre_bundle(mesh, output):
    """The bundle ``mesh`` with its coordinates in micrometres, or ``mesh`` if they already are.

    Rendering samples the CT and writes TIFXYZ from micrometre world coordinates. A mesh
    from a published field stores voxels of ``voxel_um`` instead (PHerc Paris 4: 9.6 um);
    read as micrometres, it lands ``voxel_um`` times too close to the CT origin. The copy
    keeps the vertices, faces and frame and scales coordinates, origin and spacing by
    ``voxel_um``; a completed copy of the same source is reused.
    """
    import shutil

    from .native_mesh import import_mesh
    from .surface_mesh import MeshReader

    with MeshReader(mesh) as reader:
        meta = reader.manifest["metadata"]
        unit = float(meta["voxel_um"])
        if unit == 1.0:
            return mesh, None
        if len(reader.manifest["levels"]) != 1:
            raise ValueError("unit conversion needs a single-level bundle")
        receipt = dict(source_manifest_sha256=reader.manifest_sha, source_voxel_um=unit)
        output = Path(output)
        if output.exists():
            done = output / "MICROMETRES.json"
            if done.is_file() and (output / "mesh/MESH.json").is_file() and _json(done) == receipt:
                return output / "mesh", receipt
        vertices, faces = _indexed_mesh(reader)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    source = output / "micrometres.npz"
    np.savez(source, vertices_xyz=vertices * unit, faces=faces)
    geometry = dict(
        frame=meta["frame"],
        voxel_um=1.0,
        origin_xyz=[float(v) * unit for v in meta["origin_xyz"]],
        spacing_xyz=[float(v) * unit for v in meta["spacing_xyz"]],
        shape_zyx=meta["shape_zyx"],
        sheet_step=meta["sheet_step"],
    )
    if "spiral" in meta and isinstance(meta["spiral"], dict):
        sp = dict(meta["spiral"])
        if "umbilicus_xyz" in sp:
            sp["umbilicus_xyz"] = [[float(v) * unit for v in p] for p in sp["umbilicus_xyz"]]
        geometry["spiral"] = sp
    import_mesh({"path": str(source), "sha256": file_sha(source)}, output / "mesh", geometry)
    atomic_json(output / "MICROMETRES.json", receipt)
    return output / "mesh", receipt


def mesh_ct_chunks(reader, volume, margin=1):
    """CT chunk indices (ZYX) that rasterizing and trilinear sampling the mesh can touch."""
    origin = np.asarray(volume.origin_xyz, float)
    spacing = np.asarray(volume.spacing_xyz, float)
    chunks = np.asarray(volume.chunks, np.int64)
    last = np.asarray(volume.shape, np.int64) - 1
    keys = set()
    for triangles, _ in reader.triangles(batch_size=65536):
        grid = (triangles - origin) / spacing
        lo = np.clip(np.floor(grid.min(1)).astype(np.int64)[:, ::-1] - margin, 0, last)
        hi = np.clip(np.ceil(grid.max(1)).astype(np.int64)[:, ::-1] + margin, 0, last)
        klo, khi = lo // chunks, hi // chunks
        single = (klo == khi).all(1)
        keys.update(map(tuple, np.unique(klo[single], axis=0).tolist()))
        for a, b in zip(klo[~single].tolist(), khi[~single].tolist()):
            keys.update(itertools.product(*(range(x, y + 1) for x, y in zip(a, b))))
    return sorted(keys)


def prefetch_ct(volume, keys, workers):
    """Fill the CT cache with ``keys`` using parallel connections; returns bytes fetched."""
    from concurrent.futures import ThreadPoolExecutor

    separator = volume.metadata.get("dimension_separator", ".")
    prefix = volume.array_path + "/" if volume.array_path else ""

    names = [prefix + separator.join(map(str, key)) for key in keys]
    # Chunks of this set already in a shared cache are as old as the level that fetched
    # them: without this, fetching the rest evicts them and the offline render misses.
    volume.keep_cached(names)

    def fetch(name):
        raw = volume._native_bytes(name)
        return 0 if raw is None else len(raw)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(fetch, names))
