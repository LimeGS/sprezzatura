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


def compare(executable: Path, root: Path) -> int:
    source = root / "source.zarr"
    source.mkdir()
    expected = root / "reference.npy"
    command = [executable, "--compare", source, expected]
    shape, chunks = (3, 5, 7), (2, 3, 4)
    cases = 0
    codecs = (None, nc.Zlib(), nc.GZip(), nc.Zstd(), nc.Blosc(), nc.LZ4())
    for dtype, order, codec in product(("|u1", "<u2", ">i2", "<i4"), "CF", codecs):
        # High bytes and alternating extremes exercise modular delta wrap.
        info = np.iinfo(dtype)
        data = (
            np.random.default_rng(42)
            .integers(info.min, info.max, size=shape, endpoint=True)
            .astype(dtype)
        )
        data[0, 0, :2] = [info.max, info.min]
        filters = (nc.Delta(dtype), nc.Shuffle(data.itemsize))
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
    return cases


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        checked = compare(Path(sys.argv[1]).resolve(strict=True), Path(directory))
        print(f"PASS: {checked} filtered Zarr arrays, 4 malformed LZ4 blocks")
