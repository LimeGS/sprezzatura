"""Make offline wheel hash pins and package the explicit private Studio B test resources."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assemble(out):
    index = json.loads((out / "packages.json").read_text())
    groups = {"science": ["sdk"], "control": ["sdk", "studio"]}
    if "core" in index:
        groups["reference"] = ["core", "sdk"]
    pins = {}
    for name in ("core", "studio", "sdk") if "core" in index else ("studio", "sdk"):
        (wheel,) = (out / name).glob("*.whl")
        digest = sha(wheel)
        if index[name]["artifacts"][wheel.name]["sha256"] != digest:
            raise ValueError(f"{name} wheel hash mismatch")
        pins[name] = f"./{name}/{wheel.name} --hash=sha256:{digest}\n"
    for group, keys in groups.items():
        with (out / (group + ".txt")).open("x") as f:
            f.writelines(pins[k] for k in keys)
    # Separate test resources. The API must never fall back to the B contract.
    src = ROOT / "studio"
    folder = out / "studio-reference-B"
    folder.mkdir()
    records = {}
    for item in (
        "alembic.ini",
        "cli-contract.snapshot.json",
        "runtime-capabilities.json",
        "workflow-inventory.json",
        "coverage-matrix.csv",
        "uv.lock",
        "pyproject.toml",
    ):
        records[item] = sha(src / item)
        shutil.copyfile(src / item, folder / item)
    for rel in sorted((src / "migrations").rglob("*")):
        if rel.is_file() and "__pycache__" not in rel.parts:
            name = str(rel.relative_to(src))
            records[name] = sha(rel)
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rel, folder / name)
    (folder / "SHA256SUMS").write_text(
        "".join(f"{value}  {name}\n" for name, value in records.items())
    )
    print(
        json.dumps(
            {
                "check": "wheel integrity",
                "studio_runtime": "UNQUALIFIED",
                "reference_files": len(records),
            }
        )
    )


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))
