"""Read-only comparison on the same OBJ triangles, prior to atlas partition."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from prepare import DIR, check, mesh, read, sha, write


def exposure(xyz: np.ndarray, t: np.ndarray, d: dict) -> tuple[np.ndarray, dict]:
    # Native radius is three times median edge length, repeated per incident face.
    x = xyz[t]
    r = 3 * np.median(np.linalg.norm(x[:, [1, 2, 0]] - x, axis=2))
    curve = np.frombuffer(
        (DIR / "fit.spz").read_bytes(), offset=13, dtype="<f4"
    ).reshape(-1, 3)
    origin = read(DIR / "low/config.json")["ct_grid"]["origin_xyz"]
    v = curve.astype("d") * 8.64 + origin
    delta = np.diff(v, axis=0)
    n = np.ceil(np.linalg.norm(delta, axis=1) / (0.5 * r)).astype(int)
    idx = np.repeat(np.arange(len(n)), n)
    steps = (np.arange(len(idx)) - np.repeat(n.cumsum() - n, n) + 0.5) / n[idx]
    sample = v[idx] + steps[:, None] * delta[idx]
    tree = cKDTree(sample)
    dist = tree.query(x.mean(1))[0]
    near = dist <= r
    held = d["face"][d["segment"] >= 11]
    check(not near[held].any(), "hold-out directly weighted")
    return near, {
        "radius_um": float(r),
        "candidate_centroids": int(near.sum()),
        "min_distance_held_to_sample_um": float(dist[held].min()),
        "direct_candidates_in_held_faces": int(near[held].sum()),
    }


def distortion(
    xyz: np.ndarray, uv: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = xyz[t]
    a = x[:, 1] - x[:, 0]
    b = x[:, 2] - x[:, 0]
    size = np.linalg.norm(a, axis=1)
    double = np.linalg.norm(np.cross(a, b), axis=1)
    check((double > 0).all(), "degenerate 3D")
    basis = np.zeros((len(t), 2, 2))
    basis[:, 0, 0] = size
    basis[:, 0, 1] = np.einsum("ij,ij->i", a, b) / size
    basis[:, 1, 1] = double / size
    y = uv[t]
    jac = (y[:, 1:] - y[:, :1]).transpose(0, 2, 1) @ np.linalg.inv(basis)
    det = np.linalg.det(jac)
    check((det > 0).all(), "nonpositive UV")
    s = np.linalg.svd(jac, compute_uv=False)
    return double * 0.5, np.max(abs(s - 1), axis=1), det


def weighted(v: np.ndarray, w: np.ndarray) -> dict[str, float]:
    i = np.argsort(v)
    q = np.cumsum(w[i])
    return {
        "mean": float(np.average(v, weights=w)),
        "p95": float(v[i[np.searchsorted(q, q[-1] * 0.95)]]),
        "rms": float(np.sqrt(np.average(v * v, weights=w))),
        "maximum": float(v.max()),
    }


def angle_data(uv: np.ndarray, t: np.ndarray, d: dict) -> dict:
    xy = d["bary"] @ uv[t[d["face"]]]
    gap = np.max(np.linalg.norm(xy[1:, 0] - xy[:-1, 1], axis=1))
    check(gap < 1e-6, "UV jump")
    a = xy[:, 1] - xy[:, 0]
    theta = np.arctan2(a[:, 1], a[:, 0])
    w = np.linalg.norm(d["pieces"][:, 1] - d["pieces"][:, 0], axis=1)
    masks = {"fit": d["segment"] < 10, "held": d["segment"] >= 11}
    s = masks["fit"]
    center = np.angle(np.sum(w[s] * np.exp(2j * theta[s]))) / 2
    out = {"max_gap_um": float(gap), "fit_rotation_deg": float(-np.rad2deg(center))}
    for key, m in masks.items():

        def score(r: float, m: np.ndarray = m) -> dict[str, float]:
            return weighted(abs((np.rad2deg(theta[m] - r) + 90) % 180 - 90), w[m])

        out[key] = {
            "raw_deg": score(0),
            "after_fit_rotation_deg": score(center),
            "uv_to_xyz_length_ratio": float(
                np.linalg.norm(a[m], axis=1).sum() / w[m].sum()
            ),
        }
    return out


def evaluate(root: Path) -> None:
    joint = root / "jointAB/b_0168_0008_0005/turn_-091"
    data = read(DIR / "input.json")
    origin = read(joint / "config.json")
    trace = dict(np.load(DIR / "trace.npz"))
    check(
        data["mesh"]
        == sha(joint / "sheet/mesh.obj")
        == sha(DIR / "plain/sheet/mesh.obj"),
        "control mismatch",
    )
    xyz, baseline, t = mesh(DIR / "plain/sheet/mesh.obj")
    check(
        np.allclose(
            trace["bary"] @ xyz[t[trace["face"]]], trace["pieces"], rtol=0, atol=1e-7
        ),
        "trace",
    )
    near, summary = exposure(xyz, t, trace)
    out = {"exposure": summary, "arms": {}}
    for name, weight in (("plain", None), ("zero", 0.0), ("low", 0.025)):
        path = DIR / name
        cfg = read(path / "config.json")
        m = read(path / "sheet/SHEET-EXTRACT.json")
        report = m["fibre_align"]
        events = [
            json.loads(x)
            for x in (path / "sheet.events.jsonl").read_text().splitlines()
        ]
        check(
            events[-1]["event"] == "run.end"
            and events[-1]["exit_code"] == 0
            and events[0]["binary_sha256"] == data["cli"],
            "execution",
        )
        check(m["config_sha256"] == sha(path / "config.json"), "configuration")
        pins = {Path(k).name: v for k, v in m["inputs"].items()}
        truth = {"W.npy": data["field"], "ct.npy": data["ct"]}
        check(report["converged"] and report["flipped_faces"] == 0, "solver")
        check(m["status"] == "COMPLETE" and not m["partial_mesh"], "completion")
        if weight is not None:
            check(
                cfg.pop("fibre_family") == "H"
                and Path(cfg.pop("fibres")).name == "fit.spz",
                "family",
            )
            truth["fit.spz"] = data["trajectory"]
            check(cfg["fibre_align"].pop("align_weight") == weight, "weight")
            check(
                report["used_curves"] == report["eligible_curves"] == 1
                and report["v_faces"] == 0
                and 0 < report["h_faces"] <= int(near.sum())
                and np.isclose(
                    report["alignment_weight_sum"],
                    weight * report["h_faces"],
                    atol=1e-9,
                    rtol=0,
                ),
                "activation",
            )
        check(pins == truth, "input hashes")
        cfg.update(ct=origin["ct"], field=origin["field"])
        check(cfg == origin, "other parameters changed")
        xyz1, uv, f = mesh(path / "sheet/mesh.obj")
        check(np.array_equal(xyz1, xyz) and np.array_equal(t, f), "OBJ mismatch")
        area, error, det = distortion(xyz, uv, f)
        all_faces = weighted(error, area)
        check(
            np.isclose(all_faces["maximum"], report["stretch_max"], atol=1e-8, rtol=0),
            "SVD",
        )
        check(len(f) == m["faces"] and len(xyz1) == m["vertices"], "counts")
        usage = read(DIR / "replica" / name / "usage.json")
        check(
            usage["returncode"] == 0
            and all(sha(path / "sheet" / k) == h for k, h in usage["sha256"].items()),
            "replication",
        )
        out["arms"][name] = {
            "sha256": sha(path / "sheet/mesh.obj"),
            "seconds_native": events[-1]["seconds"],
            "replica": usage,
            "xyz_faces_identical": True,
            "vertices": len(xyz),
            "faces": len(f),
            "area_3d_mm2": float(area.sum() / 1e6),
            "area_uv_mm2": float((area * det).sum() / 1e6),
            "rms_and_quantiles_3d_area": all_faces,
            "near": weighted(error[near], area[near]),
            "inversion_count": int((det <= 0).sum()),
            "raw_pixels": m["covered_pixels"],
            "turn_metric_passed": m["turn_metric"]["passed"],
            "physical_acceptance": m["physical_acceptance"],
            "native": report,
            "angle": angle_data(uv, t, trace),
            "uv_delta_to_plain_max_um": float(
                np.linalg.norm(uv - baseline, axis=1).max()
            ),
        }
    check(
        out["arms"]["low"]["native"]["h_faces"]
        == out["arms"]["zero"]["native"]["h_faces"],
        "unpaired faces",
    )
    write(DIR / "results.json", out)
    for name, r in out["arms"].items():
        print(
            name,
            "RMS",
            r["rms_and_quantiles_3d_area"]["rms"],
            "near",
            r["near"]["rms"],
            "angle",
            r["angle"],
        )


if __name__ == "__main__":
    evaluate(Path(os.environ["R"]))
