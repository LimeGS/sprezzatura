"""Scientific checks independent of job completion markers. Fail closed on partial output."""

import csv

import numpy as np
from PIL import Image

from atlas27 import cases
from local27 import (
    BASE,
    PILOT,
    R,
    block,
    digest,
    parent,
    read,
    require,
    save,
    tag,
    tasks,
)

FILES = [
    "sheet/mesh.obj",
    "sheet/xyz.npy",
    "sheet/normals.npy",
    "sheet/mask.npy",
    "owned.npy",
    "ct0.npy",
    "atlas.npz",
]


def verify_replay(root, c, g, n):
    key = tag(c, g, n)
    src = parent(c, g)
    d = read(src / "done.json")
    job = root / key
    rec = read(job / "check.json")
    pin = read(R / "run/pilot/b_0169_0009_0005/AB/settings.json")
    require(rec["cli"] == pin["cli"], "wrong binary")
    old = d["levels"][str(-n)]
    state = old["status"]
    output = rec["result"]
    require(
        rec["key"] == key
        and rec["matched"]
        and rec["src"] == digest(src / "done.json")
        and rec["field"] == d["field_sha256"]
        and rec["ct"] == d["ct_sha256"],
        "input identity",
    )
    require(
        output["status"] == state and output.get("converged") == old.get("converged"),
        "state",
    )
    expected = set() if state == "empty_surface" else set(FILES)
    if state == "halo_only":
        require(
            output["audit"]["triangles"] == 0
            and not (job / "atlas.npz").exists()
            and f"turn_-0{n}/atlas.npz" not in d["output_sha256"],
            "unexpected halo",
        )
        expected.remove("atlas.npz")
    require(set(rec["sha256"]) == expected, "file set")
    name = f"turn_-0{n}"
    a, b = read(src / name / "config.json"), read(job / "config.json")
    inputs = {b["field"]: rec["field"], b["ct"]: rec["ct"]}
    for p in (a, b):
        p.pop("field")
        p.pop("ct")
    require(a == b, "configuration")
    for f in expected:
        require(
            rec["sha256"][f]
            == d["output_sha256"][name + "/" + f]
            == digest(job / f)
            == digest(src / name / f),
            f,
        )
    if state == "empty_surface":
        message = (job / "run.log").read_text(errors="replace")[-1200:]
        require(
            "empty surface" in message or "zero faces" in message,
            "missing empty evidence",
        )
        require(
            not (job / "sheet/mesh.obj").exists() and output["returncode"] != 0,
            "empty level",
        )
    else:
        report = read(BASE / "results" / key / "report.json")
        require(
            report["source_sha256"] == rec["sha256"]["sheet/mesh.obj"]
            and report["ct_sha256"] == rec["ct"],
            "atlas input",
        )
        meta = read(job / "sheet/SHEET-EXTRACT.json")
        require(
            output["converged"]
            and meta["status"] == "COMPLETE"
            and meta["inputs"] == inputs
            and meta["config_sha256"] == digest(job / "config.json")
            and meta["fibre_align"]["converged"]
            and not meta["partial_mesh"]
            and meta["fibre_align"]["flipped_faces"] == 0
            and meta["pitch_um"] == 8.64,
            "native",
        )
        require(output["audit"]["triangles"] == old["audit"]["triangles"], "E21")
    return {
        "key": key,
        "margin": int(d["core_start_zyx"][0] - d["input_lo_zyx"][0]),
        "state": state,
        "wall_s": rec["wall_s"],
        "child_rss_bytes": rec["child_rss"],
        "python_rss_bytes": rec["worker_rss"],
        "hashes": len(expected),
        "iterations": None
        if state == "empty_surface"
        else meta["fibre_align"]["iterations"],
        "receipt": digest(job / "check.json"),
    }


def verify_atlas(job):
    key, src, ref, _n = job
    root = BASE / "results" / key
    d = read(root / "report.json")
    require(
        d["receipt_sha256"] == digest(ref / "done.json")
        and d["source_sha256"] == digest(src / "sheet/mesh.obj"),
        "source",
    )
    expected = {
        "atlas.obj",
        "atlas.mtl",
        "material.png",
        "CT0.png",
        "antes.png",
        "map.npz",
    }
    if key == "b_0169_0009_0005-CD-90":
        expected.add("witness.json")
    require(set(d["outputs"]) == expected, "incomplete atlas")
    for file, h in d["outputs"].items():
        require(digest(root / file) == h, file)
    require(
        d["pairs_after"] == d["nonpositive"] == 0
        and d["max_ct_error"] < 1e-6
        and d["max_stretch_change"] < 1e-6,
        "audit",
    )
    z = np.load(root / "map.npz")
    labels = z["labels"]
    conflicts = z["source_conflicts"]
    require(
        len(labels) == d["faces"]
        and len(conflicts) == d["pairs"]
        and (labels[conflicts[:, 0]] != labels[conflicts[:, 1]]).all(),
        "chart partition",
    )
    require(len(z["cut_vertices_faces"]) == d["cut_edges"], "cut count")
    before = np.asarray(Image.open(root / "antes.png"))[:, :, 1] > 0
    after = np.asarray(Image.open(root / "CT0.png"))
    material = np.asarray(Image.open(root / "material.png"))
    require(
        np.array_equal(after[::-1], material)
        and np.count_nonzero(after[:, :, 1]) == d["after"]["occupied"] == d["samples"],
        "image coverage",
    )
    mask = np.load(src / "sheet/mask.npy").astype(bool)
    require(
        before.sum() == d["before"]["occupied"] and not (mask & ~before).any(),
        "mask loss",
    )
    return {
        "key": key,
        "faces": d["faces"],
        "vertices": d["vertices"],
        "CT_samples": d["samples"],
        "without_pixel": d["unsampled_faces"],
        "pairs_before": d["pairs"],
        "pairs_after": d["pairs_after"],
        "charts": d["charts"],
        "cuts": d["cut_edges"],
        "cut_um": d["cut_um"],
        "cli_pixels": int(mask.sum()),
        "before": int(before.sum()),
        "cli_extra": int((before & ~mask).sum()),
        "recovered": d["after"]["occupied"] - d["before"]["occupied"],
        "rms": d["rms_after"],
        "p95_bending_deg": d["p95_bending_deg"],
        "wall_s": d["wall_s"],
        "rss_bytes": d["rss"],
    }


def table(name, rows):
    with (BASE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantitative():
    rows = []
    for c in sorted(PILOT):
        d = read(BASE / "physical" / (block(c) + ".json"))
        for n in (90, 91):
            q = d[str(n)]
            if "edge" not in q:
                continue
            r = q["edge"]
            row = {
                "coord": block(c),
                "level": -n,
                "centroids": r["total"],
                "common": r["matched"],
                "valid": r["valid"],
            }
            for i, g in enumerate(("AB", "CD")):
                for k in (
                    "self_core",
                    "self_all",
                    "core_um2",
                    "within2",
                    "lost_um2",
                    "p95_vox",
                ):
                    row[g[0] + "_" + k] = q[g][k]
                row[g[0] + "_edge_p95_vox"] = r["p95"][i]
                row[g[0] + "_edge_mae_vox"] = r["mae"][i]
            rows.append(row)
    require(len(rows) == 16, "edge scope")
    table("CT.csv", rows)
    return rows


def validate_ensemble():
    for f in list((BASE / "ensemble").glob("*/report.json")) + list(
        (BASE / "intrinsic").glob("*/report.json")
    ):
        rec = read(f)
        for file, h in rec["outputs"].items():
            require(digest(f.parent / file) == h, file)
    for key in ("AB90", "AB91", "CD90", "CD91"):
        src = BASE / "ensemble" / key
        r = read(src / "report.json")
        require(
            r["stitch_sha256"]
            == digest(BASE / "costuras" / ("stitch-" + key + ".npz")),
            "stitch",
        )
        require(r["uv_collisions"] == r["max_gap_xyz_vox"] == 0, "assembled")
        if key.startswith("AB"):
            a = read(BASE / "intrinsic" / key / "report.json")
            require(
                a["source_sha256"] == r["outputs"]["mesh.npz"]
                and a["after"]["over1"] == 0,
                "diagnostic",
            )
    x = read(BASE / "ensemble/AB90-repair/report.json")
    require(
        x["repair_sha256"] == digest(BASE / "reparacion/margin-0.002.npz"), "repair"
    )
    require(
        digest(BASE / "ensemble/AB90/CT0.png")
        == digest(BASE / "ensemble/AB90-repair/CT0.png"),
        "repair CT0",
    )


def audit():
    entries = [verify_atlas(job) for job in cases()]
    require(len(entries) == 41, "atlas count")
    table("atlas.csv", entries)
    pilot = [d for d in entries if d["key"].startswith("b_")]
    total = {
        k: sum(x[k] for x in pilot)
        for k in (
            "faces",
            "CT_samples",
            "without_pixel",
            "pairs_before",
            "pairs_after",
            "cli_extra",
            "recovered",
            "cuts",
            "cut_um",
            "charts",
            "wall_s",
        )
    }
    total["count"] = len(pilot)
    require(len(pilot) == 34 and sum(x["pairs_before"] for x in pilot) > 0, "pilot")
    edges = quantitative()
    total["profiles"] = sum(x["valid"] for x in edges)
    total["worse_edge_p95"] = sum(
        x["C_edge_p95_vox"] > x["A_edge_p95_vox"] for x in edges
    )
    validate_ensemble()
    save(BASE / "verified-geometry.json", total)
    print(total, flush=True)


def native():
    records = [verify_replay(BASE / "replay", *t) for t in tasks()]
    require(len(records) == 36, "native scope")
    table("replay.csv", records)
    print("native", len(records), sum(r["hashes"] for r in records), flush=True)


def parse(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--native", action="store_true")
    only.add_argument("--geometry", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    flags = parse()
    if not flags.native:
        audit()
    if not flags.geometry:
        native()
