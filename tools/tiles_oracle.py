"""Compare the installed scroll merge with reference A and an independent dense fit."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (9, 9, 128)
IDS = ("000-000-000", "000-000-001")
# Reference A's CLI-pinned core, from the tree recorded in sources.lock.json.
REFERENCE = {
    "field_store.py": "0fa157803bb3dd7819f15458041d9428671263654313a12945fa9716d33a1c09",
    "winding_surface_observations.py": "bd21a8d65623ca1530bdc011f35bc1f0d433b5027cc41b9835ea54e5bdb60bc0",
}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(reference):
    if reference:
        pin = json.loads((ROOT / "provenance/sources.lock.json").read_bytes())[
            "sources"
        ]["cli"]
        for args, expected in [
            (["rev-parse", "HEAD"], pin["commit"]),
            (["status", "--porcelain"], ""),
        ]:
            actual = subprocess.check_output(["git", "-C", reference, *args], text=True)
            require(
                actual.strip() == expected, "expected clean reference A CLI checkout"
            )
        sys.path.insert(0, str(reference / "src"))

    import field_store
    import winding_surface_observations
    from winding_field import field_prior, scroll, surface_sources

    hashes = {}
    for module in (
        field_store,
        winding_surface_observations,
        scroll,
        field_prior,
        surface_sources,
    ):
        path = Path(module.__file__).resolve()
        cli = module.__name__.startswith("winding_field.")
        prefix = reference / "src" if reference and cli else Path(sys.prefix)
        require(path.is_relative_to(prefix.resolve()), f"unexpected module: {path}")
        hashes[path.name] = digest(path)
        if reference and not cli:
            require(
                hashes[path.name] == REFERENCE[path.name],
                f"reference core drift: {path}",
            )
        else:
            project = ROOT / "components" / ("cli" if cli else "core")
            source = (reference or project) / "src"
            require(
                hashes[path.name]
                == digest(source / (module.__name__.replace(".", "/") + ".py")),
                f"unexpected installed source: {path}",
            )
    return hashes


def write_field(run, values, mask, start, pitch):
    import numpy as np
    from field_store import BlockStore
    from winding_field.util import atomic_json, file_sha

    run.mkdir(parents=True)
    geometry = {
        "frame": "oracle",
        "voxel_um": 1.0,
        "sheet_step": 1.0,
        "origin_xyz": [start * pitch, 0, 0],
        "spacing_xyz": [pitch] * 3,
        "shape_zyx": list(values.shape),
    }
    with BlockStore(run / "field", values.shape, 64, {"geometry": geometry}) as store:
        for k, x in enumerate(range(0, values.shape[2], 64)):
            region = np.s_[:, :, x : x + 64]
            store.commit(
                (0, 0, k), values[region].copy(), {}, observed=mask[region].copy()
            )
    sha = file_sha(run / "field/CHECKPOINT.json")
    atomic_json(run / "FIELD.json", {"geometry": geometry, "checkpoint_sha256": sha})
    return geometry, sha


def fixture(root):
    """Analytic decreasing field. The prior must reverse the planar fallback sign."""
    import numpy as np
    from winding_field.artifacts import Tiles
    from winding_field.util import atomic_json

    prior = root / "prior"
    coarse = 2.125 - np.indices((5, 5, 65))[2] / 8
    _, sha = write_field(prior, coarse, np.ones_like(coarse, bool), 0, 4)
    grid = {
        "shape_zyx": list(SHAPE),
        "origin_zyx_um": [0] * 3,
        "spacing_um": 2,
        "voxel_lo_zyx": [0] * 3,
        "ratio": 1,
    }
    z, y, x = np.indices(SHAPE)
    truth = 2.125 - x / 16
    drift = 0.25 + (z - 4) / 1024 - (y - 4) / 512 + (x - 63.5) / 16384
    tiles = []
    for i, start in enumerate((0, 48)):
        tile = {
            "id": IDS[i],
            "key": [0, 0, i],
            "supported": True,
            "nodes_lo": [0, 0, start],
            "nodes_hi": [8, 8, start + 79],
            "core_lo": [0, 0, i * 64],
            "core_hi": [8, 8, i * 64 + 63],
        }
        tiles.append(tile)
        run = root / "tiles" / tile["id"]
        cut = np.s_[:, :, start : start + 80]
        values = ((1 - 2 * i) * truth + drift)[cut]
        mask = np.ones(SHAPE, bool)
        mask[1, 1, 59] = False  # Shared hole. Both tiles still store the value.
        if i:
            mask[0, 0, 48] = False  # Only the first tile observes this fit sample.
        geom, _ = write_field(run, values, mask[cut], start, 2)
        atomic_json(run / "RUN.json", {"stages": {"field": {}}})
        atomic_json(run / "PREPARED.json", dict(geom, surface_method="winding-surface"))
        maps = Tiles(run / "maps", values.shape, 64, identity="analytic")
        try:
            phase = (1 + np.cos(2 * np.pi * (truth[cut] - 0.25))) / 2
            chunks = maps.keys()  # ZYX chunk iterator.
            for key in chunks:
                lo, hi = maps.box(key)
                region = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
                maps.write(key, {"surface_phase": phase[region].astype("f4")})
        finally:
            maps.close()
    atomic_json(
        root / "TILES.json",
        {
            "schema": "winding-scroll-plan-v1",
            "grid": grid,
            "surface_model": "winding-surface",
            "tiles": tiles,
            "overlap_nodes": 16,
            "coarse": {"path": str(prior), "checkpoint_sha256": sha},
        },
    )
    return truth, drift


def dense_fit(drift):
    """Independent augmented least squares over the two tiles' shared observations."""
    import numpy as np

    z, y, x = np.indices(SHAPE)

    def basis(center):
        return np.stack(
            [np.ones(SHAPE), (z - 4) / 4, (y - 4) / 4, (x - center) / 39.5], axis=-1
        )

    left, right = basis(39.5), basis(87.5)
    shared = (x >= 48) & (x < 80)
    fit = shared & (x % 4 == 0) & (y % 4 == 0) & (z % 4 == 0)
    fit[0, 0, 48] = False
    design = np.column_stack((left[fit], -right[fit]))
    ridge = np.diag(np.sqrt(fit.sum() * (1e-9 + np.array([0, 0.1, 0.1, 0.1] * 2))))
    solution = np.linalg.lstsq(
        np.vstack((design, ridge)), np.r_[2 * drift[fit], np.zeros(8)], rcond=None
    )[0]
    a = drift - left @ solution[:4]
    b = -drift - right @ solution[4:]
    mix = np.clip((x - 47.5) / 32, 0, 1)
    seam = np.abs(a[shared] - b[shared])
    return solution, (1 - mix) * a + mix * b, seam


def payload_hashes(directory, chunks):
    """Ignore generation names, archive timestamps and compression."""
    result = {}
    for key, entry in chunks.items():
        with ZipFile(directory / entry["path"]) as archive:
            require(
                sorted(archive.namelist())
                == ["delta.npy", "observed.npy", "offset.npy"],
                "unexpected merge codec",
            )
            result[key] = {
                name: hashlib.sha256(archive.read(name)).hexdigest()
                for name in archive.namelist()
            }
    return result


def metrics(error):
    import numpy as np

    require(
        error.shape == SHAPE and np.isfinite(error).all(), "invalid field difference"
    )
    absolute = np.abs(error)
    return {
        "max": float(absolute.max()),
        "worst_zyx": list(map(int, np.unravel_index(absolute.argmax(), SHAPE))),
        "rms": float(np.sqrt(np.mean(error**2))),
        **{f"p{q}": float(np.percentile(absolute, q)) for q in (50, 95, 99)},
        "out_of_range": int(np.sum(absolute > 3e-7)),
    }


def check_views(values, stored, observed, mask):
    import numpy as np

    for array, dtype in (
        (values, np.float64),
        (observed, np.float64),
        (stored, bool),
        (mask, bool),
    ):
        require(
            array.shape == SHAPE and array.dtype == dtype, "wrong field shape or dtype"
        )
    desired = np.ones(SHAPE, bool)
    desired[1, 1, 59] = False
    require(stored.all() and np.array_equal(mask, desired), "merged support changed")
    require(
        np.array_equal(observed[desired], values[desired]), "observed values changed"
    )


def check_seams(report, field_worst, count, p95):
    key = "|".join(IDS)
    require(set(report["pairs"]) == {key}, "unexpected seam pairs")
    pair = report["pairs"][key]
    require(
        pair["nodes"] == count and pair["over_half_winding"] == 0, "wrong seam coverage"
    )
    worst = pair["p95_abs_dW"]
    require(p95 - 1e-7 <= worst <= p95 + 0.0010001, "wrong seam p95")
    require(
        report["worst_p95_abs_dW"] == field_worst == worst, "inconsistent worst seam"
    )


def run(root, reference=None):
    hashes = identity(reference)
    import numpy as np
    from winding_field import scroll
    from winding_field.field import open_field

    plan, merged = root / "plan", root / "merged"
    truth, drift = fixture(plan)
    result = scroll.merge(
        argparse.Namespace(
            plan=plan, output=merged, workers=1, allow_missing=False, join="overlap"
        )
    )
    require(result["status"] == "MERGED", "merge failed")
    meta = json.loads((merged / "FIELD.json").read_bytes())
    require(
        not meta["global_converged"] and not meta["physical_acceptance"],
        "invalid merge claim",
    )
    join = meta["join"]
    sync = join["sign_sync"]
    require(
        sync["signs"] == {IDS[0]: 1, IDS[1]: -1}
        and sync["frustrated_pairs"] == 0
        and sync["components"] == 1
        and sync["component_details"][0]["anchor"] == "coarse",
        "wrong component polarity or prior",
    )
    require(
        join["pairs"] == 1 and join["rms_after"]["worst"] < join["rms_before"]["worst"],
        "join did not improve the overlap",
    )
    manifest = json.loads((merged / "field/CHECKPOINT.json").read_bytes())
    tiles = manifest["identity"]["join"]["tiles"]
    affine = [tiles[k]["affine"] for k in IDS]
    coefficients = np.array(
        [[item["constant"], *item["tilt"]] for item in affine]
    ).ravel()
    expected, bias, seam = dense_fit(drift)
    np.testing.assert_allclose(coefficients, expected, rtol=0, atol=1e-7)
    with open_field(merged, "stored") as source:
        values, stored = source.read([0] * 3, SHAPE)
    with open_field(merged) as source:
        observed, mask = source.read([0] * 3, SHAPE)
    check_views(values, stored, observed, mask)
    fit = metrics(values - (truth + bias))
    require(fit["out_of_range"] == 0, "blend differs from dense oracle")
    seams = json.loads((merged / "SEAMS.json").read_bytes())
    p95 = np.quantile(seam, 0.95, method="inverted_cdf")
    check_seams(seams, meta["worst_seam_p95_abs_dW"], seam.size, p95)
    levels = json.loads((merged / "LEVELS.json").read_bytes())
    require(
        len(levels["levels"]) > 0 and math.isfinite(levels["phase_offset"]),
        "missing levels",
    )
    return values, {
        "modules": hashes,
        "geometry": meta["geometry"],
        "payloads": payload_hashes(merged / "field", manifest["chunks"]),
        "stored_nodes": int(stored.sum()),
        "signs": sync["signs"],
        "coefficients": coefficients.tolist(),
        "seams": seams,
        "levels": levels["levels"],
        "phase_offset": levels["phase_offset"],
        "observed_nodes": int(mask.sum()),
        "fit_error_turns": fit,
    }


def compare(before, after):
    for key in (
        "signs",
        "seams",
        "observed_nodes",
        "stored_nodes",
        "geometry",
        "payloads",
    ):
        require(before[key] == after[key], f"changed {key}")
    for key in ("coefficients", "levels", "phase_offset"):
        for a, b in zip(
            (before[key],) if key == "phase_offset" else before[key],
            (after[key],) if key == "phase_offset" else after[key],
            strict=True,
        ):
            require(
                math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-7,
                f"changed {key}",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cli", required=True, type=Path)
    parser.add_argument("--reference-python", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        output = subprocess.check_output(
            [
                args.reference_python,
                "-I",
                "-B",
                __file__,
                "_reference",
                args.reference_cli.resolve(strict=True),
                root,
            ]
        )
        before = json.loads(output)
        values, after = run(root / "candidate")
        import numpy as np

        prior = np.load(root / "reference.npy", allow_pickle=False)
        compare(before, after)
        require(np.array_equal(values, prior), "changed decoded field")
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "reference": before,
                    "candidate": after,
                    "error_turns": metrics(values - prior),
                    "support": {
                        "union": after["observed_nodes"],
                        "lost": 0,
                        "gained": 0,
                    },
                },
                allow_nan=False,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_reference"]:
        import numpy as np

        path = Path(sys.argv[3])
        field, receipt = run(path / "reference", Path(sys.argv[2]))
        with (path / "reference.npy").open("xb") as output:
            np.save(output, field, allow_pickle=False)
        print(json.dumps(receipt, allow_nan=False))
    else:
        main()
