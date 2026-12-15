"""Compare only the reviewed UV channels across CPU implementations."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[2] / "tests/fixtures/oracle/uv-2.1.1.json"
REFERENCE_SHA256 = "a068a0e18ab4fdc31b10616a50f59025dc4ce1766620ab637d3696c069327b05"
STRIP_FACES = "31d17d3ef4b2b8295d0753f4d17952567d80e4d228d259d0eefb29ea1beeb9f1"
UV_ATOL = 1e-8
UV_PRODUCTS = {
    "legacy.parameterize",
    "native_sheet.mean_value_map",
    "matrix.lscm.patches",
    "matrix.lscm.sheet",
    "native.pipeline.default.charts",
    "original.make_map",
}


def references():
    data = REFERENCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA256:
        raise ValueError("UV reference bytes changed")
    values = json.loads(data)
    if values.keys() != UV_PRODUCTS:
        raise ValueError("incomplete UV reference")
    return values


def measure(reference, uv, faces, encode):
    """Re-encode the real product twice, replacing only UV in the second digest."""
    import numpy as np

    expected = np.asarray(reference, dtype=np.float64)
    if (
        uv.dtype != np.float64
        or uv.shape != expected.shape
        or not np.isfinite(uv).all()
        or faces.dtype.kind not in "iu"
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(uv)
    ):
        raise ValueError("invalid UV coordinates or triangle indices")
    delta = np.abs(uv - expected)
    worst = np.unravel_index(delta.argmax(), delta.shape)
    maximum = float(delta[worst])
    with np.errstate(over="raise", invalid="raise"):
        t = uv[faces]
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return {
        "sha256": encode(uv),
        "with_reference_uv": encode(expected),
        "max_abs": maximum,
        "worst_vertex_axis": list(map(int, worst)),
        "nonpositive_faces": int(np.count_nonzero(signed <= 0)),
    }


def evaluate(products, expected, measurements):
    """Require all nine digests. Only a measured UV change may differ."""
    if products.keys() != expected.keys() or measurements.keys() != UV_PRODUCTS:
        raise ValueError("missing or unexpected portable product")
    failed = []
    for name, pinned in expected.items():
        if name not in UV_PRODUCTS:
            valid = products[name] == pinned
        else:
            item = measurements[name]
            valid = (
                item["sha256"] == products[name]
                and item["with_reference_uv"] == pinned
                and 0 <= item["max_abs"] <= UV_ATOL
                and item["nonpositive_faces"] == 0
            )
        if not valid:
            failed.append(name)
    return {
        "status": "FAIL" if failed else "PASS",
        "failed": sorted(failed),
        "identical": sorted(k for k in products if products[k] == expected[k]),
        "uv_atol": UV_ATOL,
        "uv_reference_sha256": REFERENCE_SHA256,
        "uv": measurements,
    }


def charts(reference, paths, digest):
    """Bind both persisted native charts to the digest of the entire export."""
    import numpy as np

    arrays = []
    coordinates = []
    triangles = []
    offset = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != [
                "face_ids",
                "faces",
                "uv",
                "vertex_ids",
                "vertices",
            ]:
                raise ValueError("unexpected chart inventory")
            chunk = [data[k] for k in sorted(data.files)]
        _, faces, uv, _, _ = chunk
        if (
            uv.dtype != np.float64
            or faces.dtype.kind not in "iu"
            or not len(uv)
            or faces.min() < 0
            or faces.max() >= len(uv)
        ):
            raise ValueError("invalid native chart")
        coordinates.append(uv)
        triangles.append(faces + offset)
        offset += len(uv)
        arrays.extend(chunk)
    if len(coordinates) != 2:
        raise ValueError("expected two native charts")

    def encode(values):
        items = arrays.copy()
        items[2::5] = np.split(values, [len(coordinates[0])])
        return digest(*items)

    return measure(
        reference, np.concatenate(coordinates), np.concatenate(triangles), encode
    )


def capture(work):
    """Replay small maps and read the persisted charts of the pinned hash probe."""
    import numpy as np
    from test_flattening_matrix import geometry, matrix, request
    from test_meshes import curved_strip
    from verify import _digest
    from winding_field.flattening import legacy_charts, native_sheet, original

    ref = references()
    v, f = curved_strip()
    if _digest(f) != STRIP_FACES:
        raise ValueError("strip topology changed")
    name = "legacy.parameterize"
    uv, _ = legacy_charts.parameterize(v, f)
    result = {name: measure(ref[name], uv, f, _digest)}

    name = "original.make_map"
    made = original.make_map(v, f)
    keys = sorted(k for k, value in made.items() if isinstance(value, np.ndarray))
    result[name] = measure(
        ref[name],
        made["uv"],
        made["faces"],
        lambda value: _digest(*(value if k == "uv" else made[k] for k in keys)),
    )

    m = matrix()
    for scope in ("patches", "sheet"):
        name = f"matrix.lscm.{scope}"
        folder = work / scope
        folder.mkdir()
        req = request(folder)
        if scope == "patches":
            req["max_patch_faces"] = 32
        mapped = m.build_map(
            *geometry(), folder / "map", m.settings(req, "lscm", scope)
        )
        result[name] = measure(
            ref[name],
            mapped["uv"],
            mapped["faces"],
            lambda value, item=mapped: _digest(
                value,
                item["faces"],
                item["parent"],
                item["world"],
                item["source_face_rows"],
            ),
        )

    name = "native.pipeline.default.charts"
    paths = sorted(
        (work.parent / "work").glob("*/run/surfaces/level-0000/charts/*.npz")
    )
    result[name] = charts(ref[name], paths, _digest)
    name = "native_sheet.mean_value_map"
    cut, _ = native_sheet.cut_component(v, f)
    if not np.array_equal(cut["faces"], f) or not np.array_equal(
        cut["parent"], np.arange(len(v))
    ):
        raise ValueError("disk correspondence changed")
    uv, _ = native_sheet.mean_value_map(cut, lambda: None, diagnostics=work / "mv")
    result[name] = measure(ref[name], uv, cut["faces"], _digest)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=["golden"], required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    # Same clean CLI/Core export and immutable verifier as the hash probe.
    sys.path[:0] = [str(args.work.parent), *os.environ["PYTHONPATH"].split(os.pathsep)]
    print(json.dumps(capture(args.work), allow_nan=False))
