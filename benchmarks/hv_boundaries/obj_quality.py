"""Independent paired checks on the full PHerc1447 normalized segment OBJ."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from numcodecs import blosc
from recto_geometry import bad_faces, shape_stats
from recto_layers import D, reference
from recto_run import score
from replay import CT


def read(path):
    p = []
    faces = []
    attrs = hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            if line.startswith(b"v "):
                p.append([float(x) for x in line.split()[1:4]])
            else:
                attrs.update(line)
                if line.startswith(b"f "):
                    faces.append([int(x.split(b"/")[0]) - 1 for x in line.split()[1:]])
    return np.array(p), np.array(faces), attrs.digest()


def extra_ct(key, directory):
    # Labeling needs a wider CT halo than inference. Keep supplemental
    # chunks separate so a validation run never mutates the input cache.
    path = directory / key
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [
                "curl",
                "--max-filesize",
                "2097152",
                "--max-time",
                "90",
                "-sS",
                "-w",
                "%{http_code}",
                CT + "/" + key.as_posix(),
            ],
            check=True,
            capture_output=True,
        ).stdout
        status, body = result[-3:], result[:-3]
        if status == b"404":
            body = bytes(128**3)
        elif status != b"200" or len(body) != 128**3:
            raise ValueError(f"invalid reference CT chunk {key}")
        with path.open("xb") as f:
            f.write(body)
    return np.fromfile(path, dtype="u1")


def lookup(root, locations, field, extra):
    # Only for the pinned sources in OBJ_PROTOCOL. Read physical chunks once.
    size = np.array([256, 256, 64] if field else [128, 128, 128])
    out = np.empty(len(locations))
    keys = locations // size
    idx = np.lexsort(keys.T)
    cuts = np.flatnonzero((np.diff(keys[idx], axis=0) != 0).any(1)) + 1
    for ids in np.split(idx, cuts):
        key = Path(*map(str, keys[ids[0], ::-1]))
        if field:
            raw = blosc.decompress((root / "c" / key).read_bytes())
            a = np.frombuffer(raw, "<f4")
        elif (root / ".absent" / key).exists():
            out[ids] = 0
            continue
        else:
            a = (
                extra_ct(key, extra)
                if extra and not (root / key).exists()
                else np.fromfile(root / key, dtype="u1")
            )
        out[ids] = a.reshape(tuple(size[::-1]))[tuple((locations[ids] % size).T[::-1])]
    return out


def values(root, xyz, field=False, extra=None):
    q = xyz.reshape(-1, 3)
    cells = np.floor(q).astype(int)
    frac = q - cells
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    samples = lookup(
        root, (cells[:, None] + corners).reshape(-1, 3), field, extra
    ).reshape(-1, 8)
    weights = np.where(corners[None], frac[:, None], 1 - frac[:, None])
    if field:
        grad = []
        for j in range(3):
            d = weights.copy()
            d[:, :, j] = 2 * corners[:, j] - 1
            grad.append((samples * d.prod(2)).sum(1))
        return np.array(grad).T, (samples * weights.prod(2)).sum(1)
    return (samples * weights.prod(2)).sum(1).reshape(xyz.shape[:-1])


def main():
    ap = argparse.ArgumentParser()
    for arg in ("mesh", "corrected", "ct", "field", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument(
        "--fetch-extra-ct",
        type=Path,
        help="Opt in to downloading missing label samples into a separate directory",
    )
    a = ap.parse_args()
    if (
        hashlib.sha256(a.mesh.read_bytes()).hexdigest()
        != "d3adbf36bf04af6f1a8d47af8621e0d6bc6f0f06354def303adabfadb748774e"
    ):
        raise ValueError("expected the pinned segment")
    p, f, digest = read(a.mesh)
    v, faces, other = read(a.corrected)
    if digest != other or len(v) != len(p) or not np.array_equal(f, faces):
        raise ValueError("topology or attributes changed")
    stats = shape_stats(p, f)
    n = np.zeros_like(p)
    for j in range(3):
        np.add.at(n, f[:, j], stats[:, :3])
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    grad, levels = values(a.field, (np.vstack([p, v]) - [0, 480, 0]) / 2, True)
    grad = grad[: len(p)]
    shift_w = abs(levels[len(p) :] - levels[: len(p)])
    n[(n * grad).sum(1) < 0] *= -1
    x = values(a.ct, p[:, None] + n[:, None] * D[None, :, None], extra=a.fetch_extra_ct)
    # The geometric reference never uses the imputed H and V depths.
    refs = np.full((len(x), 2), np.nan)
    for i, row in enumerate(x):
        r = reference(row, np.zeros((len(D), 2)))
        if r is not None:
            refs[i] = r[0], r[4]
    delta = ((v - p) * n).sum(1)
    error = np.linalg.norm((v - p) - delta[:, None] * n, axis=1)
    if error.max() > 1e-8:
        raise ValueError("motion outside the original normal")
    bad = bad_faces(stats, v, f)
    if bad.any() or not np.isfinite(shift_w).all() or shift_w.max() > 0.3500001:
        raise ValueError("mesh or field guard regression")
    use = np.isfinite(refs[:, 0])
    if use.sum() != 268:
        raise ValueError("unexpected reference coverage")
    out = {
        "vertices": len(p),
        "max_change_turns": float(shift_w.max()),
        "faces": len(f),
        "invalid_faces": int(bad.sum()),
        "moved": int((abs(delta) > 1e-8).sum()),
        "zero_ct": int((x.max(1) == 0).sum()),
        "max_shift_vox": float(abs(delta).max()),
        "max_tangent_vox": float(error.max()),
    }
    for j, key in enumerate(["half_height", "threshold80"]):
        ref = refs[use, j]
        d = delta[use] - ref
        out[key] = {
            "before": score(-ref),
            "after": score(d),
            "improved": int((abs(d) < abs(ref) - 1e-8).sum()),
            "worse": int((abs(d) > abs(ref) + 1e-8).sum()),
        }
    np.savetxt(
        a.out.with_suffix(".csv"),
        np.c_[np.arange(len(p)), refs, delta],
        delimiter=",",
        header="vertex,half_height,threshold80,shift",
        comments="",
    )
    a.out.with_suffix(".json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)


if __name__ == "__main__":
    main()
