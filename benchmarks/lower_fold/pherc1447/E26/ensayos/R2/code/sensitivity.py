"""Store all failed outcomes. Keep the altered halo outside the primary trial."""

import tempfile
from pathlib import Path

import numpy as np

from campaign import block, digest, read, require, save
from edge import CT, FIELD, CTStore, Field, npy_hash, rays
from edge import mesh as ray_mesh
from metrics import compile_kernel, mesh, retention
from overlap import root
from stages import evaluate

b = block((168, 9, 5))
coord = (168, 9, 5)


def main():
    from e24_apply import paired

    result = {}
    field = Field(FIELD, root / "run/cache")
    ct = CTStore(CT, root / "run/cache", sparse=True)
    core = {}
    with tempfile.TemporaryDirectory() as td:
        lib = compile_kernel(Path(td))
        for h in (12, 14):
            row = result[str(h)] = {}
            dirs = [
                root / "run/pilot" / b / g / b if h == 12 else root / ("h14" + g) / b
                for g in ("AB", "CD")
            ]
            d, e = [read(path / "done.json") for path in dirs]
            require(
                all(
                    d[k] == e[k]
                    for k in (
                        "ct_sha256",
                        "field_sources",
                        "ct_sources",
                        "core_start_zyx",
                        "core_stop_zyx",
                        "input_lo_zyx",
                        "input_hi_zyx",
                    )
                ),
                "inputs",
            )
            lo = np.array(d["input_lo_zyx"])
            co = np.array(d["ct_lo_zyx"])
            start = np.array(d["core_start_zyx"])
            end = np.array(d["core_stop_zyx"])
            require(
                np.all(start - lo == h)
                and np.all(np.array(d["input_hi_zyx"]) - end == h + 1),
                "halo",
            )
            w = field.read(lo, d["input_hi_zyx"])
            vol = ct.read(co, d["ct_hi_zyx"])
            turn = read(dirs[0] / "turn_-090/config.json")["turn"]
            update, _info = paired(w, lo, vol, co[::-1] * 8.64, turn, 1.016)
            require(
                npy_hash(w) == d["field_sha256"]
                and npy_hash(vol) == d["ct_sha256"]
                and npy_hash(update) == e["field_sha256"],
                "input provenance",
            )
            for tag, arr in [("field", w), ("updated", update)]:
                part = arr[tuple(map(slice, start - lo, end - lo + 1))]
                if h == 12:
                    core[tag] = part.copy()
                row[tag + "_different_core_nodes"] = int((part != core[tag]).sum())
            row["core_nodes"] = part.size
            for folder, data, g in zip(dirs, (d, e), ("AB", "CD"), strict=True):
                require(
                    all(
                        digest(folder / k) == v
                        for k, v in data["output_sha256"].items()
                    ),
                    "corrupt",
                )
                details = row[g] = {}
                for n in (90, 91):
                    folder_n = folder / f"turn_-0{n}"
                    cfg = read(folder_n / "config.json")
                    require(
                        cfg["fibre_align"] == {"iterations": 3600}
                        and cfg["pitch_um"] == 8.64,
                        "settings",
                    )
                    details[str(n)] = read(folder_n / "sheet/SHEET-EXTRACT.json")[
                        "fibre_align"
                    ]
                    details[str(n)]["audit"] = data["levels"][str(-n)]["audit"]
                if all(details[str(n)]["converged"] for n in (90, 91)):
                    details["crossings"] = evaluate(lib, folder)
            row["comparable"] = all(
                row[g][str(n)]["converged"] for g in ("AB", "CD") for n in (90, 91)
            )
            if row["comparable"]:
                for n in (90, 91):
                    raw, candidate = [mesh(path, n)[:2] for path in dirs]
                    edge = rays(
                        w,
                        vol,
                        np.rint(field.origin / 8.64) + lo[::-1] * 2,
                        co[::-1],
                        *[ray_mesh(path / f"turn_-0{n}") for path in dirs],
                    )
                    row[str(n)] = {
                        "retention": [
                            retention(raw, candidate),
                            retention(candidate, raw),
                        ],
                        "edge": edge,
                    }
            save(root / "sensitivity.json", result)
            print(h, row["comparable"], flush=True)


if __name__ == "__main__":
    main()
