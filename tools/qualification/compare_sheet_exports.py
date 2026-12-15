"""Check exact UV, CT and TIFXYZ replay of stopped native sheet exports."""

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def regular(path):
    if not path.is_file() or path.resolve() != path or not path.stat().st_size:
        raise ValueError(f"missing, empty or linked product: {path.name}")
    return path


def sha(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate JSON key")
    return result


def read(path):
    return json.loads(regular(path).read_bytes(), object_pairs_hook=unique)


def journal(folder):
    """Hash the actual committed files without opening a writer or loading arrays."""
    products = {}
    database = regular(folder / "work.sqlite")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        for name, expected, size in db.execute("SELECT name,sha,bytes FROM files"):
            if (
                any(v in ("", ".", "..") for v in name.split("/"))
                or "\\" in name
                or name in products
            ):
                raise ValueError("unsafe or duplicate journal path")
            path = regular(folder / name)
            if path.stat().st_size != size or sha(path) != expected:
                raise ValueError(f"changed product: {name}")
            products[name] = {"bytes": size, "sha256": expected}
    return products


def component_files(component, products):
    prefix = component["path"]
    tif = component["tifxyz"]
    if not (
        re.fullmatch(r"component-[0-9]{12}", prefix)
        and tif["status"] == "WRITTEN"
        and tif["partial_geometry"] is False
        and tif["surface_cells"] > 0
        and tif["path"] == prefix + "/tifxyz"
    ):
        raise ValueError("incomplete TIFXYZ export")
    manifest = tif["manifest"]["files"]
    if set(manifest) != {"meta.json", "x.tif", "y.tif", "z.tif"} or any(
        products.get(f"{prefix}/tifxyz/{name}") != entry or not entry
        for name, entry in manifest.items()
    ):
        raise ValueError("TIFXYZ manifest differs from journal")
    grid = component["grid"]
    height, width = grid["shape_yx"]
    side = grid["tile_pixels"]
    if not all(type(n) is int and n > 0 for n in (height, width, side)):
        raise ValueError("invalid render grid")
    for y in range(0, height, side):
        for x in range(0, width, side):
            if f"{prefix}/tiles/{y:09d}-{x:09d}.npz" not in products:
                raise ValueError("missing CT, XYZ or mask tile")


def level_result(folder, sheets, export):
    identity = read(folder / "IDENTITY.json")
    settings = identity["settings"]
    solver = settings["parameterizer"]
    if not (
        identity["implementation_sha256"] == export["implementation_sha256"]
        and re.fullmatch(r"[0-9a-f]{64}", identity["mesh"])
        and identity["ct"]
        and identity["pitch_um"] == sheets["pitch_um"] > 0
        and settings["flattening_scope"] == "sheet"
        and settings["export_tifxyz"] is True
        and settings.get("ct_texture", True) is True
        and solver["solver"] == "cuda-slim"
        and solver["backend"] == "cuda-resident"
        and solver["recipe"] == "cuda-resident-fp64-v1"
        and solver["precision"] == "float64"
        and solver["gpu"]
        and re.fullmatch(r"[0-9a-f]{64}", solver["source_sha256"])
        and solver["cudss"]
    ):
        raise ValueError("wrong native sheet or CUDA identity")
    level = read(folder / "LEVEL.json")
    embedded = sheets["levels"][folder.name]
    pieces = level["sheet_flatten"]["pieces"]
    if not (
        all(embedded[k] == v for k, v in level.items())
        and level["status"] == "COMPLETE"
        and level["usable_render"] is True
        and level["requested_tifxyz_complete"] is True
        and level["target_met"] is True
        and level["source_mesh_complete"] is True
        and level["mapped_faces"] == level["source_faces"] > 0
        and 1 - 1e-12 <= level["coverage_fraction"] <= 1
        and level["sheet_flatten"]["fallback"] == []
        and pieces
        and all(
            p["aside_faces"] == 0 and type(p["faces"]) is int and p["faces"] > 0
            for p in pieces
        )
        and sum(p["faces"] for p in pieces) == level["mapped_faces"]
        and level["components"]
        and len({c["path"] for c in level["components"]}) == len(level["components"])
        and any(c["counts"]["observed_ct"] > 0 for c in level["components"])
    ):
        raise ValueError("incomplete sheet, fallback or inconsistent level")
    products = journal(folder)
    if (
        products["LEVEL.json"]["sha256"] != sheets["level_receipts"][folder.name]
        or "CT-SNAPSHOT.sqlite" not in products
        or not any(
            name.startswith("charts/") and name.endswith(".npz") for name in products
        )
    ):
        raise ValueError("incomplete journal or level digest mismatch")
    for component in level["components"]:
        component_files(component, products)
        prefix = component["path"]
        required = ["overview.png"]
        if not settings.get("render_tiled", False):
            required.extend(("sheet.png", "mask.png"))
        if any(f"{prefix}/{name}" not in products for name in required):
            raise ValueError("missing committed render product")
    # Exclude wall times, changing journal pages and CT cache bookkeeping.
    exact = {
        name: entry
        for name, entry in products.items()
        if name.endswith((".npz", ".png", ".tif", "/meta.json"))
    }
    return {
        "identity_sha256": sha(folder / "IDENTITY.json"),
        "components_sha256": digest(level["components"]),
        "faces": level["mapped_faces"],
        "level": embedded["level_value"],
        "observed_ct": sum(c["counts"]["observed_ct"] for c in level["components"]),
        "files": len(exact),
        "products_sha256": digest(exact),
    }


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def inspect(root):
    root = root.absolute()
    sheets, export = read(root / "SHEETS.json"), read(root / "EXPORT.json")
    names = sheets["levels"]
    if not (
        sheets["schema"] == export["schema"] == "export-sheets-native-v1"
        and sheets["route"] == export["route"] == "native-sheet"
        and sheets["status"] == "SHEETS_READY"
        and sheets["identity_sha256"] == sha(root / "EXPORT.json")
        and names
        and re.fullmatch(r"[0-9a-f]{64}", export["implementation_sha256"])
        and {p.parent.name for p in root.glob("level-*/LEVEL.json")} == set(names)
        and set(names) == set(sheets["level_receipts"])
        and all(re.fullmatch(r"level-[0-9]{4,}", name) for name in names)
    ):
        raise ValueError("expected a completed native bundle export")
    levels = {key: level_result(root / key, sheets, export) for key in names}
    return {"export_sha256": sheets["identity_sha256"], "levels": levels}


def compare(reference, candidate, expected):
    if (reference / "SHEETS.json").samefile(candidate / "SHEETS.json"):
        raise ValueError("reference and candidate must be separate exports")
    prior = inspect(reference)
    if digest(prior) != expected:
        raise ValueError("frozen reference changed")
    current = inspect(candidate)
    if current != prior:
        raise ValueError("native replay changed identity, coverage, UV, CT or TIFXYZ")
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--reference-sha256")
    args = parser.parse_args()
    if (args.candidate is None) != (args.reference_sha256 is None):
        parser.error("--candidate and --reference-sha256 must be supplied together")
    try:
        if args.candidate:
            evidence = compare(args.reference, args.candidate, args.reference_sha256)
        else:
            evidence = inspect(args.reference)
        result = dict(
            scope="native-sheet-exact-replay",
            reference_sha256=digest(evidence),
            status="PASS" if args.candidate else "NOT_RUN",
            physical_review="UNVALIDATED",
            **evidence,
        )
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        sqlite3.Error,
    ) as error:
        result = {"status": "FAIL", "reason": str(error)}
    print(json.dumps(result, allow_nan=False))
    sys.exit(int(result["status"] == "FAIL"))
