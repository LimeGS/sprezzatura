"""Cross-check filtered Zarr chunks against vc_reader and the source array."""

import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numcodecs as nc
import numpy as np
from vc_reader.reader import decode_chunk


def samples(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    info = np.iinfo(dtype)
    if info.bits == 64:
        # Exercise signed and unsigned wrap without silently rounding to
        # binary64. The largest representable integers are one ULP below
        # 2**63 and 2**64 respectively. Check the true maxima separately.
        signed = info.min < 0
        upper = info.max + 1 - (1024 if signed else 2048)
        values = [upper, info.min, 1, -1 if signed else 0, 2**53 + 2, 2**53 - 1]
        return np.resize(np.array(values, dtype=dtype), shape).astype(dtype)
    data = (
        np.random.default_rng(42)
        .integers(info.min, info.max, size=shape, endpoint=True)
        .astype(dtype)
    )
    data[0, 0, :2] = [info.max, info.min]
    return data


def compare(executable: Path, root: Path) -> tuple[int, int]:
    source = root / "source.zarr"
    source.mkdir()
    expected = root / "reference.npy"
    command = [executable, "--compare", source, expected]
    shape, chunks = (3, 5, 7), (2, 3, 4)
    cases = rejected = 0
    codecs = (None, nc.Zlib(), nc.GZip(), nc.Zstd(), nc.Blosc(), nc.LZ4())
    dtypes = ("|u1", "<u2", ">i2", "<i4", "<i8", ">i8", "<u8", ">u8")
    for dtype, order, mode, codec in product(
        dtypes, "CF", ("delta", "shuffle", "both"), codecs
    ):
        data = samples(dtype, shape)
        # A three-byte shuffle crosses element boundaries for every dtype.
        filters = {
            "delta": (nc.Delta(dtype),),
            "shuffle": (nc.Shuffle(3),),
            "both": (nc.Delta(dtype), nc.Shuffle(data.itemsize)),
        }[mode]
        metadata = {
            "zarr_format": 2,
            "dtype": dtype,
            "shape": shape,
            "chunks": chunks,
            "order": order,
            "filters": [f.get_config() for f in filters],
            "compressor": codec.get_config() if codec else None,
            "fill_value": 0,
            "dimension_separator": "/",
        }
        (source / ".zarray").write_text(json.dumps(metadata))
        for index in np.ndindex(2, 2, 2):
            tile = np.zeros(chunks, dtype=dtype)
            span = tuple(slice(i * n, (i + 1) * n) for i, n in zip(index, chunks))
            crop = data[span]
            tile[tuple(slice(n) for n in crop.shape)] = crop
            raw = tile.tobytes(order=order)
            for transform in filters:
                raw = transform.encode(raw)
            encoded = bytes(codec.encode(raw) if codec else raw)
            if decode_chunk(encoded, metadata) != tile.tobytes():
                raise ValueError("vc_reader disagrees with the source")
            chunk = source.joinpath(*map(str, index))
            chunk.parent.mkdir(parents=True, exist_ok=True)
            chunk.write_bytes(encoded)
        np.save(expected, data)
        subprocess.run(command, check=True)
        cases += 1
        if mode == "delta" and codec is None and data.itemsize == 8:
            # Only the Zarr data contains the inexact integer. The NPY
            # reference stays valid, so its decoder cannot cause this error.
            extreme = data[:2, :3, :4].copy()
            extreme[1, 1, 1] = np.iinfo(dtype).max
            encoded = bytes(filters[0].encode(extreme.tobytes(order=order)))
            if decode_chunk(encoded, metadata) != extreme.tobytes():
                raise ValueError("vc_reader changed the integer maximum")
            (source / "0/0/0").write_bytes(encoded)
            result = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            if (
                result.returncode != 1
                or result.stderr.strip() != "array integer loses precision in binary64"
            ):
                raise ValueError(f"64-bit precision rejection failed: {result}")
            rejected += 1

    # The last case uses an LZ4 block. Prove that size and payload errors
    # fail in the decoder, before the reference comparison.
    chunk = source / "0/0/0"
    valid = chunk.read_bytes()
    for corrupt, message in (
        (valid[:3], "missing LZ4 block"),
        (bytes(4) + valid[4:], "bad LZ4 chunk size"),
        (valid[:-1], "invalid LZ4 block"),
        (valid + b"!", "invalid LZ4 block"),
    ):
        chunk.write_bytes(corrupt)
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 1 or result.stderr.strip() != message:
            raise ValueError(f"LZ4 rejection failed: {result}")
    return cases, rejected


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        checked, rejected = compare(
            Path(sys.argv[1]).resolve(strict=True), Path(directory)
        )
        print(
            f"PASS: {checked} filtered Zarr arrays, {rejected} inexact integer rejections, 4 malformed LZ4 blocks"
        )
