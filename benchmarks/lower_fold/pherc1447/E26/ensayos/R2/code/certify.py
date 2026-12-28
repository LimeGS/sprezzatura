"""Fail closed. Verify the receipts, scientific outputs, repeated inputs and all exit codes."""

import csv
from pathlib import Path

import campaign as c
from campaign import block, digest, read, require, save

root = Path(__file__).resolve().parents[1]


def validate():
    out = root / "merged"
    pilot = root / "run/pilot"
    status = {}
    compare = {}
    data = read(out / "metrics.json")
    edges = read(out / "edges.json")
    before = root.parent / "merged"
    previous = read(before / "metrics.json")
    samples = []
    for coord in sorted(c.PILOT):
        b = block(coord)
        log = root / "log" / ("-".join(map(str, coord)) + ".exit")
        if not log.exists():
            continue
        status[b] = int(log.read_text())
        if status[b]:
            continue
        require(read(pilot / b / "paired.json")["blocks"] == 1, b)
        both = []
        for group in ("AB", "CD"):
            folder = pilot / b / group
            path = folder / b
            require(
                read(folder / "settings.json")["code"]["fullrun.py"]
                == digest(root / "run/retry-kit/tools/fullrun.py"),
                "runner",
            )
            require(
                digest(path / "done.json") == read(folder / (b + ".sha256.json")),
                "receipt",
            )
            d = c.verify(path, coord, c.LEVELS, digest(folder / "settings.json"))
            both.append(d)
            older = (
                before / "pilot" / b / group / b
                if b in previous
                else root.parent / "retry/pilot" / b / group / b
            )
            if not (older / "done.json").exists():
                older = root.parent / "diag/pilot" / b / group / b
            old = read(older / "done.json")
            require(
                all(
                    old.get(k) == d.get(k)
                    for k in (
                        "field_sources",
                        "ct_sources",
                        "field_sha256",
                        "ct_sha256",
                        "range",
                        "input_lo_zyx",
                        "input_hi_zyx",
                    )
                ),
                b,
            )
            checks = {}
            for k in d["output_sha256"]:
                if k.endswith(
                    (
                        "xyz.npy",
                        "owned.npy",
                        "mask.npy",
                        "normals.npy",
                        "ct0.npy",
                        "mesh.obj",
                        "atlas.npz",
                    )
                ):
                    checks[k] = (
                        digest(older / k) == d["output_sha256"][k]
                        if (older / k).is_file()
                        else False
                    )
            if b in previous:
                require(all(checks.values()), (b, group, checks))
            compare[b + group] = {
                "previously_paired": b in previous,
                "identical": checks,
            }
            for n in (90, 91):
                turn = path / f"turn_-0{n}"
                level = d["levels"][str(-n)]
                row = {
                    "block": b,
                    "group": group,
                    "level": -n,
                    "status": level["status"],
                }
                if (turn / "config.json").exists():
                    config = read(turn / "config.json")
                    require(
                        config["fibre_align"] == {"iterations": 3600}
                        and config["pitch_um"] == 8.64,
                        "different solver",
                    )
                if (turn / "sheet/SHEET-EXTRACT.json").exists():
                    for label, src in [
                        ("old", older / f"turn_-0{n}"),
                        ("repeat", turn),
                    ]:
                        m = read(src / "sheet/SHEET-EXTRACT.json")["fibre_align"]
                        row.update(
                            {
                                label + "_" + key: m[key]
                                for key in (
                                    "iterations",
                                    "initial_energy",
                                    "final_energy",
                                    "grad_norm",
                                    "stop_reason",
                                    "flipped_faces",
                                    "converged",
                                )
                            }
                        )
                    require(
                        row["old_initial_energy"] == row["repeat_initial_energy"],
                        "different initial state",
                    )
                samples.append(row)
        require(
            all(
                both[0].get(k) == both[1].get(k)
                for k in ("field_sources", "ct_sources", "ct_sha256", "range")
            ),
            b,
        )
        if b in data and b in previous:
            for k, v in previous[b].items():
                if k in ("AB_crossings", "CD_crossings", "91", "90"):
                    require(data[b][k] == v, b)
                if k in ("AB90", "AB91", "CD90", "CD91"):
                    for field in (
                        "arms",
                        "stretch",
                        "ct_check",
                        "self_crossings",
                        "p95_dihedral_deg",
                    ):
                        require(data[b][k].get(field) == v.get(field), (b, k, field))
            for n in ("90", "91"):
                key = b + "/-" + n
                require(edges[key] == read(before / "edges.json")[key], key)
    save(root / "reproducibility.json", compare)
    with (root / "solver.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in samples for k in r))
        )
        w.writeheader()
        w.writerows(samples)
    print(status, flush=True)
    names = {block(x) for x in c.PILOT}
    complete = (
        set(status) == set(data) == names
        and not any(status.values())
        and len(edges) == 18
        and len(samples) == 36
        and (out / "references.json").exists()
        and len(read(out / "references.json")) == 16
        and (out / "pooled.json").exists()
    )
    if complete:
        import math

        require(
            set(edges) == {b + "/-" + n for b in names for n in ("90", "91")},
            "ray coverage",
        )
        for key, r in edges.items():
            b, n = key.split("/-")
            expected = all(data[b][g + n]["status"] == "atlas" for g in ("AB", "CD"))
            require((r.get("valid", 0) > 0) == expected, key)
            if expected:
                require(
                    0 < r["valid"] <= r["matched"] <= r["total"]
                    and all(
                        math.isfinite(x) and x >= 0 for x in r["p95_vox"] + r["mae_vox"]
                    ),
                    key,
                )
        refs = read(out / "references.json")
        require(
            set(refs)
            == {
                f"{g}-{a}-{n}"
                for g in ("AB", "CD")
                for a in ("raw", "E23", "smooth", "joint")
                for n in ("90", "91")
            },
            "reference scope",
        )
        for k, v in refs.items():
            require(
                v["anchors"] > 0
                and 0 <= v["lost"] <= v["anchors"]
                and math.isfinite(v["p95_vox"])
                and v["p95_vox"] >= 0
                and v["anchors"] == refs["AB" + k[2:]]["anchors"],
                k,
            )
        pooled = read(out / "pooled.json")
        require(set(pooled) == {"90", "91"}, "pooled levels")
        for n, items in pooled.items():
            require(len(items) == 2, n)
            for i, v in enumerate(items):
                area = sum(
                    d[n][i]["area_um2"]
                    for b, d in data.items()
                    if b.startswith("b_016") and n in d
                )
                require(
                    math.isclose(area, v["area_um2"], rel_tol=1e-8)
                    and math.isclose(
                        1 - v["lost_um2"] / area, v["within_2vox"], abs_tol=1e-8
                    )
                    and 0 <= v["within_2vox"] <= 1,
                    n,
                )
    save(
        root / "verification.json",
        {
            "complete": complete,
            "status": status,
            "approved": False,
            "continuous_turn": False,
        },
    )
    require(complete, "partial results")


if __name__ == "__main__":
    validate()
