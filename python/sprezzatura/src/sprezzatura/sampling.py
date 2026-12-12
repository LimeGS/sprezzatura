"""Resample an exported winding-field grid from NPY or pinned Zarr v2 data."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack, closing
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from zipfile import ZipFile

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

__all__ = ["read_grid", "sample_ct_stack", "sample_npy", "sample_zarr"]

_MAX_PIXELS = 4_000_000


@cache
def _dtypes():
    import numpy as np

    return tuple(map(np.dtype, ("u1", "u2", "f4", "f8")))


def _map_npy(path: str | Path):
    import numpy as np

    volume = np.load(path, mmap_mode="r", allow_pickle=False)
    if isinstance(volume, np.lib.npyio.NpzFile):
        volume.close()
        raise TypeError("expected a single NPY array")
    return volume


def _vector(values):
    import numpy as np

    v = np.require(values, dtype=np.float64, requirements=("C", "A"))
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("expected three finite XYZ values")
    return v


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_npy(
    source: str | Path,
    metadata: Mapping[str, Any],
    points_xyz: ArrayLike,
    normals_xyz: ArrayLike,
    depth_offsets: ArrayLike,
    *,
    frame: str,
    voxel_um: float,
    library: str | Path,
    support: str | Path | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], dict[str, Any]]:
    """Sample a memory-mapped NPY volume, optionally with a boolean NPY support map.

    Keep the source files immutable until the call returns. For an audited file
    export with before/after input hashes use the sampling command.
    """
    if support is not None:
        metadata = {**metadata, "support": _map_npy(support)}
    return sample_ct_stack(
        _map_npy(source),
        metadata,
        points_xyz,
        normals_xyz,
        depth_offsets,
        frame=frame,
        voxel_um=voxel_um,
        library=library,
    )


def sample_ct_stack(
    ct: ArrayLike,
    metadata: Mapping[str, Any],
    points_xyz: ArrayLike,
    normals_xyz: ArrayLike,
    depth_offsets: ArrayLike,
    *,
    frame: str,
    voxel_um: float,
    library: str | Path,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], dict[str, Any]]:
    """Sample an aligned ZYX volume at depth offsets along world-space normals.

    Return values and validity in layer, height, width order plus the sampling
    receipt. Depths use the grid's world units. The caller owns the buffers.
    """
    import numpy as np

    ct = np.asarray(ct)
    if (
        ct.ndim != 3
        or min(ct.shape) < 2
        or ct.dtype not in _dtypes()
        or not ct.flags.c_contiguous
        or not ct.flags.aligned
    ):
        raise ValueError(
            "expected aligned C-order ZYX CT in uint8, uint16, float32 or float64"
        )
    origin, spacing, points, normals, offsets, um = _request(
        ct.shape, metadata, points_xyz, normals_xyz, depth_offsets, frame, voxel_um
    )
    support = metadata.get("support")
    if support is not None:
        support = np.asarray(support)
        if (
            support.shape != ct.shape
            or support.dtype != bool
            or not support.flags.c_contiguous
        ):
            raise ValueError("expected C-order boolean CT support matching CT shape")
    lib = Path(library).resolve(strict=True)
    sha = _sha(lib)
    stack, mask = _dense_stack(
        _stack_kernel(lib), ct, support, origin, spacing, points, normals, offsets
    )
    if sha != _sha(lib):
        raise ValueError("invalid native CT request or changed sampler")
    return _result(stack, mask, sha, frame, um, origin, spacing, offsets)


def _stack_kernel(lib):
    """Bind once per sampling operation, never globally across requests."""
    call = ctypes.CDLL(str(lib)).wf_ct_stack_v1
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    call.argtypes = [
        ptr,
        ctypes.c_int,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        size,
        ptr,
        size,
        ptr,
        ptr,
    ]
    call.restype = ctypes.c_int
    return call


def _dense_stack(call, ct, support, origin, spacing, points, normals, offsets):
    """Call the dense ABI with validated and aligned native arrays."""
    import numpy as np

    shape = np.asarray(ct.shape, dtype=np.uintp)
    stack = np.empty((offsets.size, *points.shape[:2]), np.float32)
    mask = np.empty(stack.shape, bool)
    rc = call(
        ct.ctypes.data,
        _dtypes().index(ct.dtype),
        shape.ctypes.data,
        None if support is None else support.ctypes.data,
        origin.ctypes.data,
        spacing.ctypes.data,
        points.ctypes.data,
        normals.ctypes.data,
        points.size // 3,
        offsets.ctypes.data,
        offsets.size,
        stack.ctypes.data,
        mask.ctypes.data,
    )
    if rc:
        raise ValueError("invalid native CT request or changed sampler")
    return stack, mask


def _request(shape, metadata, points_xyz, normals_xyz, depth_offsets, frame, voxel_um):
    import numpy as np

    if "shape_zyx" in metadata and tuple(metadata["shape_zyx"]) != tuple(shape):
        raise ValueError("CT shape mismatch")
    if not isinstance(frame, str) or not frame or frame != metadata.get("frame"):
        raise ValueError("frame mismatch")
    um = float(metadata["voxel_um"])
    if (
        not np.isfinite(um)
        or um <= 0
        or not np.isclose(um, voxel_um, rtol=1e-12, atol=0)
    ):
        raise ValueError("voxel_um mismatch")
    origin, spacing = _vector(metadata["origin_xyz"]), _vector(metadata["spacing_xyz"])
    points, normals = np.asarray(points_xyz), np.asarray(normals_xyz)
    offsets = np.require(depth_offsets, dtype=np.float64, requirements=("C", "A"))
    if (
        points.ndim != 3
        or points.shape[-1] != 3
        or normals.shape != points.shape
        or offsets.ndim != 1
        or not offsets.size
        or not points.size
        or points.size // 3 > _MAX_PIXELS
        or offsets.size * (points.size // 3) > 64_000_000
        or not np.isfinite(offsets * um).all()
    ):
        raise ValueError("expected bounded H,W,3 maps and finite depth offsets")
    points, normals = [
        np.require(a, dtype=np.float64, requirements=("C", "A"))
        for a in (points, normals)
    ]
    if np.any(spacing <= 0):
        raise ValueError("expected positive spacing")
    return origin, spacing, points, normals, offsets, um


def _result(stack, mask, sha, frame, um, origin, spacing, offsets):
    return (
        stack,
        mask,
        {
            "status": "SAMPLED" if mask.any() else "NO_COVERAGE",
            "sampler_sha256": sha,
            "frame": frame,
            "voxel_um": um,
            "ct_origin_xyz": origin.tolist(),
            "ct_spacing_xyz": spacing.tolist(),
            "depth_offsets_world": offsets.tolist(),
            "depth_offsets_um": (offsets * um).tolist(),
            "shape_lhw": list(stack.shape),
            "valid_samples_per_layer": mask.sum(axis=(1, 2)).tolist(),
            "interpolation": "trilinear",
            "out_of_bounds": "NaN",
            "hole_filling": False,
            "normal_direction": "exported triangle winding; writing face unknown",
            "ink": "NOT_MEASURED",
        },
    )


def _sample_blocks(volume, points, normals, offsets, origin, spacing, lib, sha):
    """Convert to global fractional indices once, then gather only touched boxes."""
    import numpy as np

    shape = np.array(volume.shape[::-1], dtype=np.int64)
    if np.any(shape < 2) or np.any(shape > 2**52):
        raise ValueError("invalid CT extent")
    stack = np.full((len(offsets), *points.shape[:2]), np.nan, dtype=np.float32)
    valid = np.zeros(stack.shape, dtype=bool)
    xyz = points.reshape(-1, 3)
    vectors = normals.reshape(-1, 3)
    # The caller already validated the grid and global metadata. Each crop
    # uses local fractional indices, a unit step and one zero-depth layer.
    dtype = volume.dtype.newbyteorder("=")
    kernel = _stack_kernel(Path(lib).resolve(strict=True))
    zero = np.zeros(3)
    unit = np.ones(3)
    layer_offset = np.zeros(1)
    chunks = np.asarray(volume.chunks[::-1], dtype=np.int64)
    for start in range(0, len(xyz), 65536):
        p = xyz[start : start + 65536]
        n = vectors[start : start + 65536]
        covered = np.isfinite(p).all(axis=1)
        if not np.allclose(np.linalg.norm(n[covered], axis=1), 1, rtol=0, atol=1e-7):
            raise ValueError("invalid covered normals")
        for layer, offset in enumerate(offsets):
            coords = (p + offset * n - origin) / spacing
            select = np.flatnonzero(
                covered & ((coords >= 0) & (coords <= shape - 1)).all(axis=1)
            )
            if not len(select):
                continue
            # Group by all touched chunk endpoints as well as a bounded
            # spatial cell. Exact integer positions need no forward chunk.
            cell = coords[select].astype(np.int64)
            upper = np.ceil(coords[select]).astype(np.int64)
            keys = np.column_stack((cell // 32, cell // chunks, upper // chunks))
            order = np.lexsort(keys.T)
            cuts = np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)) + 1
            for group in np.split(order, cuts):
                lo = cell[group].min(axis=0)
                hi = upper[group].max(axis=0) + 1
                crop = volume.read(lo[::-1].tolist(), hi[::-1].tolist())
                if (
                    tuple(crop.shape) != tuple((hi - lo)[::-1])
                    or crop.dtype.newbyteorder("=") != dtype
                ):
                    raise ValueError("CT reader returned wrong crop")
                # The ABI needs two nodes per dimension. Extend singleton
                # axes in memory, without reading or pinning unrelated data.
                if 1 in crop.shape:
                    crop = np.pad(
                        crop, [(0, int(k == 1)) for k in crop.shape], mode="edge"
                    )
                indices = select[group]
                data, mask = _dense_stack(
                    kernel,
                    np.require(crop, dtype=dtype, requirements=("C", "A")),
                    None,
                    zero,
                    unit,
                    (coords[indices] - lo)[None, ...],
                    n[indices][None, ...],
                    layer_offset,
                )
                stack[layer].ravel()[start + indices] = data.ravel()
                valid[layer].ravel()[start + indices] = mask.ravel()
    if sha != _sha(lib):
        raise ValueError("CT sampler changed between crops")
    return stack, valid


def _sample_native_blocks(volume, points, normals, offsets, origin, spacing, lib, sha):
    """Gather bounded boxes through the pinned reader on the calling thread."""
    import numpy as np

    index = ctypes.POINTER(ctypes.c_size_t)
    pointer = ctypes.c_void_p
    reader = ctypes.CFUNCTYPE(ctypes.c_int, pointer, index, index, pointer)
    failure = None

    def record_failure(_kind, error, _traceback):
        # ctypes cannot propagate an exception through C. Stop the gather and
        # restore the original exception before returning any partial results.
        nonlocal failure
        failure = error
        return True

    dtype = volume.dtype.newbyteorder("=")

    @reader
    def read(_context, lo, hi, target):
        with ExitStack() as stack:
            stack.push(record_failure)
            start, stop = lo[:3], hi[:3]
            crop = volume.read(start, stop)
            shape = tuple(b - a for a, b in zip(start, stop, strict=True))
            if crop.shape != shape or crop.dtype.newbyteorder("=") != dtype:
                raise ValueError("CT reader returned wrong crop")
            data = np.ascontiguousarray(crop, dtype=np.float64)
            ctypes.memmove(target, data.ctypes.data, data.nbytes)
            return 0
        return 1

    shape = np.asarray(volume.shape, dtype=np.uintp)
    chunks = np.asarray(volume.chunks, dtype=np.uintp)
    if shape.shape != (3,) or chunks.shape != (3,):
        raise ValueError("expected three CT dimensions")
    stack = np.empty((len(offsets), *points.shape[:2]), np.float32)
    valid = np.empty(stack.shape, bool)
    call = ctypes.CDLL(str(Path(lib).resolve(strict=True))).wf_ct_crop_stack_v1
    call.argtypes = [
        reader,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        ctypes.c_size_t,
        pointer,
        ctypes.c_size_t,
        pointer,
        pointer,
    ]
    call.restype = ctypes.c_int
    rc = call(
        read,
        None,
        shape.ctypes.data,
        chunks.ctypes.data,
        origin.ctypes.data,
        spacing.ctypes.data,
        points.ctypes.data,
        normals.ctypes.data,
        points.size // 3,
        offsets.ctypes.data,
        offsets.size,
        stack.ctypes.data,
        valid.ctypes.data,
    )
    if failure is not None:
        raise failure
    if rc == 3:
        raise MemoryError("native CT crop allocation failed")
    if rc or sha != _sha(lib):
        raise ValueError("invalid native CT crop request or changed sampler")
    return stack, valid


def sample_zarr(
    source: str | Path,
    metadata: Mapping[str, Any],
    points: ArrayLike,
    normals: ArrayLike,
    offsets: ArrayLike,
    *,
    frame: str,
    voxel_um: float,
    library: str | Path,
    cache: str | Path,
    level: int = 0,
    offline: bool = False,
    native_crops: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], dict[str, Any]]:
    """Sample Zarr v2 through the installed CLI reader and capture chunk pins.

    Return layers, validity and receipt as in sample_ct_stack. Set native_crops
    to plan touched boxes in C++ and offline to require cached remote inputs.
    """
    import numpy as np
    from winding_field.io import Volume

    url = urlsplit(str(source))
    if url.scheme and (
        url.scheme not in ("http", "https", "s3")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("expected a public CT source without credentials or query")
    if "support" in metadata:
        raise ValueError("external support requires the NPY path")
    library = Path(library).resolve(strict=True)
    sha = _sha(library)
    with (
        tempfile.TemporaryDirectory() as temp,
        closing(
            Volume(
                str(source),
                level=level,
                cache=cache,
                offline=offline,
                voxel_um=voxel_um,
                decoded_cache_bytes=64 << 20,
            )
        ) as volume,
    ):
        origin, spacing, points, normals, offsets, um = _request(
            volume.shape, metadata, points, normals, offsets, frame, voxel_um
        )
        if volume.dtype.newbyteorder("=") not in _dtypes():
            raise ValueError("unsupported CT dtype")
        if not np.allclose(
            origin * um, volume.origin_xyz, rtol=1e-12, atol=0
        ) or not np.allclose(spacing * um, volume.spacing_xyz, rtol=1e-12, atol=0):
            raise ValueError("CT physical geometry mismatch")
        volume.bind_ledger(Path(temp) / "pins.sqlite")
        with (
            volume.capture_pins() as pins,
            volume.verified_chunks(pins=pins),
            volume.chunk_batch(),
        ):
            gather = _sample_native_blocks if native_crops else _sample_blocks
            stack, mask = gather(
                volume, points, normals, offsets, origin, spacing, library, sha
            )
        if volume.remote:
            volume.validate_metadata()
        if mask.any() and not pins:
            raise ValueError("CT samples have no source pins")
        _, _, receipt = _result(stack, mask, sha, frame, um, origin, spacing, offsets)
        receipt["zarr"] = {**volume.identity, "chunks_sha256": pins}
        return stack, mask, receipt


def read_grid(path: str | Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate a surface export NPZ and return its XYZ points and normals."""
    import numpy as np

    # Bound each member before allocating. Surface exports use NPY 1.0.
    arrays = []
    with ZipFile(path) as archive:
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("duplicate grid members")
        for key in ("points_xyz", "normals_xyz", "valid"):
            with archive.open(key + ".npy") as f:
                if np.lib.format.read_magic(f) != (1, 0):
                    raise ValueError("expected NPY 1.0 grid members")
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                tail, expected = (
                    ((), np.bool_) if key == "valid" else ((3,), np.float64)
                )
                if (
                    fortran
                    or shape[2:] != tail
                    or len(shape) < 2
                    or min(shape) < 1
                    or shape[0] * shape[1] > _MAX_PIXELS
                    or dtype != expected
                ):
                    raise ValueError("invalid surface grid member")
                data = np.empty(shape, dtype)
                if f.readinto(data) != data.nbytes or f.read(1):
                    raise ValueError("grid payload size mismatch")
                arrays.append(data)
    xyz, normals, valid = arrays
    if normals.shape != xyz.shape:
        raise ValueError("grid normals and XYZ coordinates must have the same shape")
    if not np.array_equal(np.isfinite(xyz).all(-1), valid):
        raise ValueError("grid validity differs from XYZ coverage")
    return xyz, normals


# Retain the name used by the original source-tree adapter.
_read_grid = read_grid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "ct-metadata", "grid", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ct", type=Path)
    source.add_argument("--zarr")
    parser.add_argument("--level", type=int)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--native-crops",
        action="store_true",
        help="use the C++ crop planner with the verified Zarr reader",
    )
    parser.add_argument("--ct-support", type=Path)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--voxel-um", type=float, required=True)
    parser.add_argument("--depth-offsets", nargs="+", type=float, required=True)
    args = parser.parse_args(argv)
    if args.zarr is not None:
        if not args.zarr or args.cache is None or args.ct_support is not None:
            parser.error("--zarr requires --cache and cannot take --ct-support")
    elif (
        args.level is not None
        or args.cache is not None
        or args.offline
        or args.native_crops
    ):
        parser.error("--level, --cache, --offline and --native-crops require --zarr")
    import numpy as np

    sources = [args.grid, args.ct_metadata]
    if args.ct:
        sources.append(args.ct)
    if args.ct_support:
        sources.append(args.ct_support)
    hashes = {str(path): _sha(path) for path in sources}
    metadata = json.loads(args.ct_metadata.read_text())
    if args.zarr is not None:
        sample = sample_zarr
        volume = args.zarr
        options = {
            "cache": args.cache,
            "offline": args.offline,
            "native_crops": args.native_crops,
            "level": args.level or 0,
        }
    else:
        sample = sample_npy
        volume = args.ct
        options = {"support": args.ct_support}
    values, valid, receipt = sample(
        volume,
        metadata,
        *read_grid(args.grid),
        args.depth_offsets,
        frame=args.frame,
        voxel_um=args.voxel_um,
        library=args.library,
        **options,
    )
    if not valid.any():
        raise ValueError("CT stack has no covered samples")
    if any(_sha(path) != hashes[str(path)] for path in sources):
        raise ValueError("sampling inputs changed")
    args.output.mkdir(exist_ok=False)
    target = args.output / "ct_stack.npz"
    np.savez(
        target,
        values=values,
        valid=valid,
        depth_offsets=args.depth_offsets,
        depth_offsets_um=receipt["depth_offsets_um"],
    )
    receipt.update(
        inputs_sha256=hashes,
        source_sha256=_sha(__file__),
        stack_sha256=_sha(target),
        backend="wf_ct_crop_stack_v1" if args.native_crops else "wf_ct_stack_v1",
        physical_acceptance=False,
    )
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
