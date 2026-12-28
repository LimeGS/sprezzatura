"""Small offline checks. Pass --cli to include a synthetic end-to-end run."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import google_crc32c
import numpy as np
from numcodecs import blosc

import fullrun as run
from charts import Atlas
from native_sources import CTStore, Field


def write_fixture(root):
    # Deliberately synthetic. The temporary metadata mimics PHerc1447 only to
    # exercise the dataset guards. Do not include this example in measurements.
    field = root / "mock.zarr"
    ct = root / "mock-ct.zarr"
    field.mkdir()
    ct.mkdir()
    axis = root / "axis.json"
    axis.write_text(json.dumps([[0, 0, 0], [0, 0, 4000]]))
    origin = np.array([0.0, 480.0, 0.0]) * 8.64
    g = {"name": "bytes", "configuration": {"endian": "little"}}
    chunk = [20] * 3
    codec = {
        "name": "sharding_indexed",
        "configuration": {
            "index_location": "end",
            "chunk_shape": chunk,
            "codecs": [g, {"name": "blosc"}],
            "index_codecs": [g, {"name": "crc32c"}],
        },
    }
    meta = {
        "zarr_format": 3,
        "shape": [20, 20, 40],
        "data_type": "float32",
        "fill_value": 0,
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [20, 20, 40]},
        },
        "codecs": [codec],
        "attributes": {
            "origin_xyz_um": origin.tolist(),
            "spacing_xyz_um": [17.28] * 3,
            "units": "turns",
            "ct_origin_xyz_um": [0, 0, 0],
            "ct_voxel_um": 8.64,
            "axis_order": "zyx",
            "scroll": "PHerc1447",
            "scan_id": "20250521151220",
            "variant": "wsm_fibres_r14_huber",
        },
    }
    (field / "zarr.json").write_text(json.dumps(meta))
    _z, y, x = np.indices((20, 20, 40))
    a = (1.016 * (-91.5 + 0.05 * x - np.arctan2(240 + y, x) / (2 * np.pi))).astype(
        "<f4"
    )
    b = b""
    idx = []
    for t in np.split(a, 2, axis=2):
        s = blosc.compress(np.ascontiguousarray(t), clevel=2, shuffle=1, cname=b"zstd")
        idx.append([len(b), len(s)])
        b += s
    footer = np.asarray(idx, dtype="<u8").tobytes()
    run.atomic(
        field / "c/0/0/0",
        b + footer + google_crc32c.value(footer).to_bytes(4, "little"),
    )
    ctmeta = {
        "shape": [24297, 8343, 8343],
        "chunks": [64] * 3,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": None,
        "zarr_format": 2,
        "dtype": "|u1",
    }
    (ct / ".zarray").write_text(json.dumps(ctmeta))
    for key in np.ndindex((2, 9, 3)):
        arr = np.broadcast_to((np.arange(64, dtype="u1") + 64 * key[2]), (64, 64, 64))
        run.atomic(ct / "/".join(map(str, key)), arr.tobytes())
    return axis, field, ct, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli")
    opts = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=".") as t:
        root = Path(t).resolve()
        axis, store, ct, a = write_fixture(root)
        f = Field(str(store))
        w = f.read([2, 2, 8], [18, 18, 28])
        assert np.array_equal(w, a[2:18, 2:18, 8:28])
        t = CTStore(str(ct))
        v = t.read([60, 60, 40], [74, 74, 151])
        assert np.array_equal(v[0, 0], np.arange(40, 151))
        assert np.array_equal(v[0, 0], v[-1, -1])
        y, x = np.indices((12, 44))
        p = np.stack([x, y, np.cos(x)], axis=2)
        keep = np.ones(x.shape, bool)
        domain = []
        for coord in [(0, 0, 0), (0, 0, 1)]:
            start, stop, _, _ = run.bounds(f, coord, 12)
            domain.append(
                run.owned_cells(p, keep, np.zeros(3), np.ones(3), start, stop, f.shape)
            )
        assert np.all(domain[0] ^ domain[1])
        assert not domain[0][0, 20] and domain[1][0, 20]
        m = run.process(
            p, keep, pitch_um=1.0, atlas_path=root / "a.npz", ct=y, owned=domain[0]
        )
        assert m["after"]["passed"] and m["triangles"] == 2 * domain[0].sum()
        assert run.check_boundary(root / "a.npz")["positive_faces"] == m["triangles"]
        atlas = Atlas(root / "a.npz")
        for j in range(len(atlas.segments)):
            ind, _, _, yy = atlas.chart(j)
            assert np.array_equal(y.ravel()[ind], yy)
        corrupt = store / "c/0/0/0"
        orig = corrupt.read_bytes()
        corrupt.write_bytes(orig[:-1] + bytes([orig[-1] ^ 1]))
        try:
            Field(str(store)).load((0, 0, 0))
        except ValueError as e:
            assert "CRC32C" in str(e)
        else:
            raise ValueError("corrupt index mistakenly accepted")
        corrupt.write_bytes(orig)
        if opts.cli:
            args = [
                sys.argv[0],
                "run",
                "--field",
                str(store),
                "--ct",
                str(ct),
                "--axis",
                str(axis),
                "--axis-units",
                "um",
                "--h",
                "-1",
                "--phase",
                "0",
                "--sheet-step",
                "1.016",
                "--out",
                str(root / "result"),
                "--cli",
                opts.cli,
            ]
            for _ in range(2):
                sys.argv = args
                with contextlib.redirect_stdout(io.StringIO()):
                    run.main()
            summary = json.loads((root / "result/summary.json").read_bytes())
            assert (
                summary["inspected_all_candidate_blocks"]
                and not summary["physical_coverage_verified"]
            )
            assert len(summary["results"]) == 2
            for s in summary["results"].values():
                assert s["triangles"] > 0 and s["after"]["passed"]
            print("Synthetic full-run, tiles, reassembly, CT checks and resume passed")
    print(
        "Local V3 field, V2 CT, corrupt CRC32C, ownership, atlas and boundary checks passed"
    )


if __name__ == "__main__":
    main()
