"""Reproduce the static migration inventory without importing any component."""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import re
import runpy
import subprocess
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = {
    "core": ("components/core", "winding-field"),
    "studio": ("studio", "winding-field-studio"),
}
IMPORT_NAMES = {
    "libigl": "igl",
    "pyyaml": "yaml",
    "pillow": "PIL",
    "scikit-image": "skimage",
    "pyjwt": "jwt",
    "python-multipart": "multipart",
    "cupy-cuda12x": "cupy",
}
REPLACEMENTS = {
    "radix-ui": "individual Radix components / keyboard and focus E2E",
    "class-variance-authority": "typed variants / visual regression",
    "clsx": "typed class composition / CSS conflict tests",
    "zarr": "Studio v2 reader only / chunk and metadata parity",
    "uvicorn": "base server / SSE, MCP and load tests",
    "openapi-spec-validator": "generated-client and schema parity",
    "pyyaml": "optional YAML / strict JSON and legacy recipes",
    "tifffile": "lazy codec / array-only import and TIFXYZ roundtrip",
    "avf-spline-generator": "optional tracing / frozen AFV parity",
    "numba": "native loops / curve and clipping parity",
    "torch": "native solver only / decoded field parity",
    "psycopg": "PostgreSQL profile / migration and restore",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def python_index(data: bytes):
    tree = ast.parse(data)
    imports, calls, public, tests = [], [], [], []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            prefix = (
                "." * node.level + (node.module or "")
                if isinstance(node, ast.ImportFrom)
                else ""
            )
            for name in node.names:
                imports.append(
                    [
                        node.lineno,
                        prefix or name.name,
                        name.name if prefix else "",
                        "module" if node in tree.body else "nested",
                    ]
                )
        elif isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if func in {
                "__import__",
                "import_module",
                "importlib.import_module",
                "ctypes.CDLL",
                "ctypes.PyDLL",
                "os.system",
                "shutil.which",
                "entry_points",
                "importlib.metadata.entry_points",
            } or func.startswith("subprocess."):
                calls.append(
                    [
                        node.lineno,
                        func,
                        ast.unparse(node.args[0])[:180] if node.args else "",
                    ]
                )
            elif func.endswith(".add_parser") and node.args:
                calls.append([node.lineno, "add_parser", ast.unparse(node.args[0])])
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node in tree.body and not node.name.startswith("_"):
                public.append([node.lineno, node.name, type(node).__name__])
            if node.name.startswith("test_"):
                tests.append([node.lineno, node.name])
    return {
        "imports": sorted(imports),
        "calls": sorted(calls),
        "public": sorted(public),
        "tests": sorted(tests),
    }


def web_index(text: str):
    return {
        "imports": sorted(
            set(
                re.findall(r"""(?:\bfrom\s*|\bimport\s*\(?\s*)["']([^"']+)["']""", text)
            )
        ),
        "exports": re.findall(
            r"(?m)^export\s+(?:default\s+)?(?:async\s+)?(?:function|const|interface|type|class)\s+(\w+)",
            text,
        ),
        "tests": re.findall(r"""\btest(?:\.\w+)?\(["'`]([^"'\n`]+)""", text),
    }


def scan(root: Path):
    paths = (
        subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=root)
        .decode()
        .split("\0")
    )
    if "pyproject.toml" not in paths:
        raise ValueError(f"Missing tracked project manifest under {root}")
    archived = {}
    if root == ROOT / "components/core":
        sources = runpy.run_path(str(ROOT / "tools/repo/sources.py"))
        archived = {
            name: sources["git"](ROOT, "cat-file", "blob", oid)
            for name, (_, oid) in sources["core_python"]().items()
        }
        paths.extend(archived)
    inv = {
        k: {}
        for k in (
            "python",
            "web",
            "lean",
            "assets",
            "manifests",
            "provenance",
            "automation",
        )
    }
    usages = defaultdict(set)
    for name in sorted(filter(None, paths)):
        path = root / name
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink {path}")
        data = archived[name] if name in archived else path.read_bytes()
        if path.suffix == ".py":
            entry = inv["python"][name] = python_index(data)
            for _, module, _, kind in entry["imports"]:
                usages[module.partition(".")[0]].add((name, kind))
        elif path.suffix in {".ts", ".tsx", ".js", ".jsx", ".mjs"}:
            entry = inv["web"][name] = web_index(data.decode())
            for module in entry["imports"]:
                parts = module.split("/")
                usages["/".join(parts[: 2 if module.startswith("@") else 1])].add(
                    (name, "web")
                )
        elif path.suffix == ".lean":
            inv["lean"][name] = re.findall(
                r"(?m)^(?:theorem|lemma|def|structure|inductive)\s+(\S+)", data.decode()
            )
        if name.startswith("provenance/") and path.suffix == ".json":
            inv["provenance"][name] = json.loads(data)
        if (
            path.suffix
            in {".ipynb", ".cu", ".cpp", ".h", ".woff2", ".png", ".jpg", ".svg"}
            or "/_vendor/" in name
            or "/_native/" in name
        ):
            inv["assets"][name] = {"bytes": len(data), "sha256": digest(data)}
        if (
            path.name
            in {
                "pyproject.toml",
                "uv.lock",
                "package.json",
                "package-lock.json",
                "MANIFEST.in",
                "lean-toolchain",
                "lake-manifest.json",
                "docker-compose.yml",
                "compose.yaml",
                "ubuntu-packages.txt",
            }
            or "Dockerfile" in name
            or name.startswith(("provenance/", "docker/", ".github/workflows/"))
        ):
            inv["manifests"][name] = digest(data)
        if (
            name.startswith(".github/workflows/")
            or "Dockerfile" in name
            or path.name == "Makefile"
        ):
            inv["automation"][name] = [
                s.strip()
                for s in data.decode().splitlines()
                if re.search(
                    r"\b(?:uses:|run:|FROM|install|pytest|ruff|mypy|npm|lake)\s", s
                )
            ]
    return inv, usages


def dependencies(root: Path, owner: str, inv: dict, usages: dict):
    project = tomllib.loads((root / "pyproject.toml").read_text())
    meta = project["project"]
    inv["distribution"] = {
        k: meta.get(k)
        for k in (
            "name",
            "version",
            "scripts",
            "requires-python",
            "optional-dependencies",
        )
    }
    inv["drift"] = []
    rows = []

    def add(source, profile, kind, name, spec, license="unknown", size="unknown"):
        key = name.lower().replace("_", "-")
        index = IMPORT_NAMES.get(
            key, name if kind.startswith("npm") else key.replace("-", "_")
        )
        hits = sorted(usages.get(index, []))
        rows.append(
            {
                "owner": owner,
                "source": source,
                "profile": profile,
                "kind": kind,
                "package": name,
                "requirement": spec,
                "license": license,
                "bytes": size,
                "consumer_count": len({p for p, _ in hits}),
                "example_consumer": hits[0][0] if hits else "",
                "import_sites": "|".join(sorted({k for _, k in hits})),
                "alternative_and_gate": REPLACEMENTS.get(
                    key, "retain / clean profile test and product parity"
                ),
                "decision": "NOT_RUN",
            }
        )

    def requirement(source, profile, kind, spec):
        match = re.match(r"[\w.-]+", spec)
        if not match:
            raise ValueError(f"Unsupported requirement in {source}: {spec}")
        add(source, profile, kind, match[0], spec)

    for profile, requirements in {
        "runtime": meta["dependencies"],
        "build": project["build-system"]["requires"],
        **meta["optional-dependencies"],
    }.items():
        for req in requirements:
            requirement("pyproject.toml", profile, "python-direct", req)

    if owner == "studio":
        lock = tomllib.loads((root / "uv.lock").read_text())
        packages = lock["package"]
        (pinned,) = [p for p in packages if p["name"] == meta["name"]]
        if pinned["version"] != meta["version"]:
            inv["drift"].append(
                f"uv.lock {pinned['version']} != manifest {meta['version']}"
            )
        inv["uv_packages"] = [
            {
                k: v
                for k, v in pkg.items()
                if k
                in {
                    "name",
                    "version",
                    "dependencies",
                    "optional-dependencies",
                    "resolution-markers",
                }
            }
            for pkg in packages
        ]
        for pkg in packages:
            if pkg != pinned:
                add(
                    "uv.lock", "all-markers", "python-lock", pkg["name"], pkg["version"]
                )
        web = root / "apps/web"
        package = json.loads((web / "package.json").read_bytes())
        modules = json.loads((web / "package-lock.json").read_bytes())["packages"]
        inv["npm_scripts"] = package["scripts"]
        inv["npm_packages"] = modules
        for field in ("name", "version", "dependencies", "devDependencies"):
            if modules[""].get(field) != package.get(field):
                inv["drift"].append("npm root mismatch: " + field)
        for scope in ("dependencies", "devDependencies"):
            for name, version in package[scope].items():
                add(
                    "apps/web/package.json",
                    scope,
                    "npm-direct",
                    name,
                    version,
                    modules["node_modules/" + name].get("license", "unknown"),
                )
        for path, pkg in modules.items():
            if path:
                add(
                    "apps/web/package-lock.json",
                    "dev" if pkg.get("dev") else "production",
                    "npm-lock",
                    path.rsplit("node_modules/", 1)[1],
                    pkg["version"],
                    pkg.get("license", "unknown"),
                )
    if owner == "cli":
        for source in inv["manifests"]:
            if source.startswith("docker/") and source.endswith((".txt", ".in")):
                for line in (root / source).read_text().splitlines():
                    if line and not line.startswith(("#", " ", "\t")):
                        requirement(
                            source,
                            Path(source).stem,
                            "python-container",
                            line.rstrip(" \\"),
                        )
        source = "tools/ubuntu-packages.txt"
        for line in (root / source).read_text().splitlines():
            if line and not line.startswith("#"):
                add(source, "ubuntu", "system", line, "unversioned")
        for source, item in inv["provenance"].items():
            if item.get("revision"):
                add(
                    source,
                    "provenance",
                    "upstream",
                    Path(source).stem,
                    item["revision"],
                    item.get("license", "unknown"),
                )
            if item.get("model_revision"):
                add(
                    source,
                    "inference",
                    "model",
                    item.get("model") or item.get("model_file") or item["checkpoint"],
                    item["model_revision"],
                    "unknown",
                    item.get("model_bytes", "unknown"),
                )
        for name, asset in inv["assets"].items():
            if "/_native/" in name or "/_vendor/" in name:
                add(
                    name,
                    "runtime",
                    "bundled",
                    Path(name).name,
                    asset["sha256"],
                    "see THIRD_PARTY.md",
                    asset["bytes"],
                )
    if owner == "core":
        name = "lean-verification/lean-toolchain"
        add(
            name, "verification", "toolchain", "lean", (root / name).read_text().strip()
        )
    return rows


def render(sources: Path | None):
    inventory = {}
    rows = []
    for component, (prefix, repo) in LAYOUT.items():
        root = sources / repo if sources is not None else ROOT / prefix
        inventory[component], usages = scan(root)
        rows.extend(dependencies(root, component, inventory[component], usages))
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: tuple(map(str, r.values()))))
    data = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    return (
        data,
        table.getvalue().encode(),
        {
            name: {
                "python_files": len(inv["python"]),
                "test_definitions": sum(
                    len(item["tests"]) for item in inv["python"].values()
                ),
                "drift": inv["drift"],
            }
            for name, inv in inventory.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        help="parent of read-only source checkouts instead of monorepo",
    )
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    data, csv_data, summary = render(args.sources)
    destination = ROOT / "records/inventory"
    archive = destination / "catalog.json.gz"
    table = destination / "dependencies.csv"
    if args.check:
        matched = (
            archive.is_file()
            and table.is_file()
            and gzip.decompress(archive.read_bytes()) == data
            and table.read_bytes() == csv_data
        )
    else:
        destination.mkdir(parents=True, exist_ok=True)
        with (
            archive.open("wb") as output,
            gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as zipped,
        ):
            zipped.write(data)
        table.write_bytes(csv_data)
        matched = True
    print(
        json.dumps(
            {
                "scope": "static inventory only",
                "status": "PASS" if matched else "FAIL",
                "catalog_sha256": digest(data),
                "dependencies_sha256": digest(csv_data),
                "components": summary,
            },
            sort_keys=True,
        )
    )
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
