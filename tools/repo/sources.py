"""Audit the immutable cut or a locally materialized migration snapshot."""

import argparse
import csv
import hashlib
import io
import json
import os
import py_compile
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = json.loads((ROOT / "provenance/sources.lock.json").read_text())
ACTIVE = json.loads((ROOT / "provenance/active.lock.json").read_text())
IMPORT = json.loads((ROOT / "provenance/import.json").read_text())
ARCHIVE = "7f490220a1b0afb495482d8ac4fd537898c063e7"
CORE_ARCHIVE = "2a158bd47a8ef9ac188b89c1467e47cd8d433306"
MAP = ROOT / "records/inventory/files.csv"


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args])


def check(ok, what):
    if not ok:
        raise ValueError(what)


def rows(records):
    for record in records.split(b"\0"):
        if not record:
            continue
        meta, path = record.split(b"\t", 1)
        mode, kind, oid, size = meta.decode("ascii").split()
        check(
            kind == "blob" and mode in ("100644", "100755"),
            f"unsupported entry {path!r}",
        )
        name = os.fsdecode(path)
        check(
            not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe path"
        )
        yield name, mode, kind, oid, int(size)


def inspect(base, materialized, ref, count):
    raw = git(base, "ls-tree", "-r", "-l", "-z", ref)
    entries = list(rows(raw))
    check(len(entries) == count, f"count {ref}")
    if materialized:
        for name, mode, _, oid, size in entries:
            path = materialized / name
            check(
                path.is_file() and not path.is_symlink(), f"missing regular file {path}"
            )
            check(
                bool(path.stat().st_mode & 0o111) == (mode == "100755"), f"mode {path}"
            )
            data = path.read_bytes()
            check(
                not data.startswith(b"version https://git-lfs.github.com/spec/"),
                f"LFS pointer {path}",
            )
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            check(len(data) == size and blob == oid, f"content {path}")
    return entries


def core_tree(root=ROOT, revision="HEAD"):
    """Require the exact integrated Core tree, with Python files archived."""
    pin = json.loads((root / "provenance/import.json").read_bytes())["active_trees"][
        "core"
    ]
    try:
        archived = (
            git(root, "rev-parse", CORE_ARCHIVE + ":components/core").decode().strip()
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError("missing Core archive; use a full Git clone") from exc
    check(archived == pin, "archived Core tree drift")
    original = git(root, "ls-tree", "-r", "-z", pin).split(b"\0")
    retained = [entry for entry in original if not entry.endswith(b".py")]
    live = git(root, "ls-tree", "-r", "-z", revision + ":components/core").split(b"\0")
    check(live == retained, "retained Core tree drift")
    return pin


def core_python(root=ROOT):
    """Include the numerical modules, upstream tests, benchmarks and Lean bridges."""
    return {
        name: (mode, oid)
        for name, mode, _, oid, _ in rows(
            git(root, "ls-tree", "-r", "-l", "-z", core_tree(root))
        )
        if name.endswith(".py")
    }


def core_blobs(files, root=ROOT):
    """Read pinned source bytes in one process, checking each response in order."""
    data = subprocess.check_output(
        ["git", "-C", root, "cat-file", "--batch"],
        input="".join(oid + "\n" for _, oid in files.values()).encode(),
    )
    stream = io.BytesIO(data)
    for name, (_, oid) in files.items():
        header = stream.readline().split()
        check(
            len(header) == 3 and header[:2] == [oid.encode(), b"blob"],
            f"missing blob {name}",
        )
        content = stream.read(int(header[2]))
        check(stream.read(1) == b"\n", f"truncated blob {name}")
        yield name, content
    check(not stream.read(1), "unexpected Core data")


def core_modules(root=ROOT):
    """Read the flat modules directly from the pinned Git objects."""
    tree = core_tree(root) + ":src"
    files = {}
    for name, mode, _, oid, _ in rows(git(root, "ls-tree", "-r", "-l", "-z", tree)):
        check(mode == "100644" and "/" not in name and name.endswith(".py"), name)
        files[name] = mode, oid
    return dict(core_blobs(files, root))


def verify_core_cache(cache):
    # Isolated (-I) reference tests write bytecode even with PYTHONDONTWRITEBYTECODE.
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / "expected.pyc"
        for path in cache.iterdir():
            name = path.name.partition(".")[0]
            source = cache.parent / (name + ".py")
            check(
                path.name == f"{name}.{sys.implementation.cache_tag}.pyc"
                and not path.is_symlink()
                and path.is_file()
                and source.is_file(),
                f"unexpected Core cache entry {path}",
            )
            py_compile.compile(
                str(source),
                cfile=str(fresh),
                doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
            )
            check(
                path.read_bytes() == fresh.read_bytes(), f"unverified bytecode {path}"
            )


def verify_core_src(destination, root=ROOT):
    check(not destination.parent.is_symlink(), "symlinked Core parent")
    if destination == root / "components/core/src":
        check(not (root / "components").is_symlink(), "symlinked components")
    check(not destination.is_symlink(), "symlinked Core source directory")
    if not destination.exists():
        return False
    existing = set()
    for path in destination.iterdir():
        check(not path.is_symlink(), f"symlink in Core sources: {path}")
        if path.name in {"__pycache__", "winding_field.egg-info"} and path.is_dir():
            continue
        existing.add(path.name)
    if existing:
        inspect(root, destination, core_tree(root) + ":src", len(existing))
    cache = destination / "__pycache__"
    if cache.is_dir():
        verify_core_cache(cache)
    return bool(existing)


def export_core_src(destination, root=ROOT):
    """Prepare an optional reference for upstream tests. Never replace user files."""
    if verify_core_src(destination, root):
        return
    modules = core_modules(root)
    destination.mkdir(exist_ok=True)
    for name, data in modules.items():
        with (destination / name).open("xb") as stream:
            stream.write(data)
    check(verify_core_src(destination, root), "missing Core sources")


def verify_core_reference(core, root=ROOT):
    """Accept an absent reference, or all pinned Python inputs with their modes."""
    have_src = verify_core_src(core / "src", root)
    found = {}
    caches = []
    for path in core.glob("*"):
        check(
            path.suffix not in (".py", ".pyc", ".so"), f"unexpected Core code: {path}"
        )
    for directory in ("benchmarks", "examples", "lean-verification", "tests", "tools"):
        folder = core / directory
        check(not folder.is_symlink(), f"symlink in Core: {folder}")
        if not folder.exists():
            continue
        pending = [folder]
        while pending:
            for path in pending.pop().iterdir():
                check(not path.is_symlink(), f"symlink in Core: {path}")
                if path.is_dir():
                    if path.name == "__pycache__":
                        caches.append(path)
                    else:
                        pending.append(path)
                elif path.suffix == ".py":
                    check(path.is_file(), f"invalid Core input: {path}")
                    found[path.relative_to(core).as_posix()] = path
                else:
                    check(
                        path.suffix not in (".pyc", ".so"),
                        f"unexpected Core code: {path}",
                    )
    if not have_src and not found:
        for cache in caches:
            check(
                not any(cache.iterdir()),
                f"remove stale Core cache before restoring: {cache}",
            )
        return False
    expected = core_python(root)
    for name, (mode, _) in expected.items():
        if have_src and name.startswith("src/"):
            check((core / name).stat().st_mode == int(mode, 8), f"mode {name}")
    for name, path in found.items():
        check(name in expected, f"unexpected Core input: {name}")
        mode, oid = expected[name]
        check(path.stat().st_mode == int(mode, 8), f"mode {name}")
        data = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        check(blob == oid, f"content {name}")
    check(
        have_src and found.keys() == {k for k in expected if not k.startswith("src/")},
        "partial Core reference",
    )
    for cache in caches:
        verify_core_cache(cache)
    return have_src


def export_core_reference(core, root=ROOT):
    if verify_core_reference(core, root):
        return
    files = core_python(root)
    for parent in {Path(name).parent for name in files}:
        folder = core / parent
        check(
            not folder.exists() or folder.is_dir(),
            f"obstructed Core directory: {folder}",
        )
    for name in files:
        check(not os.path.lexists(core / name), f"obstructed Core input: {name}")
    created = {}
    try:
        for name, data in core_blobs(files, root):
            path = core / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                created[path] = os.fstat(stream.fileno())
                stream.write(data)
                os.fchmod(stream.fileno(), int(files[name][0], 8) & 0o777)
        check(verify_core_reference(core, root), "missing Core reference")
    except BaseException:
        for path, original in created.items():
            if os.path.lexists(path) and os.path.samestat(path.lstat(), original):
                path.unlink()
        raise


def inventory(external=None):
    table = io.StringIO(newline="")
    out = csv.writer(table, lineterminator="\n")
    out.writerow(
        [
            "repository",
            "commit",
            "path",
            "mode",
            "type",
            "oid",
            "bytes",
            "owner",
            "destination",
            "action",
            "rationale",
            "test",
            "status",
        ]
    )
    counts = {}
    for key, src in LOCK["sources"].items():
        prefix = src["prefix"]
        if external:
            base = external / src["repository"].split("/")[1]
            ref = src["commit"]
            check(
                git(base, "remote", "get-url", "origin").decode().strip()
                == f"https://github.com/{src['repository']}.git",
                f"remote {key}",
            )
            if prefix:
                check(
                    git(base, "rev-parse", "HEAD").decode().strip() == ref,
                    f"source revision {key}",
                )
                check(not git(base, "status", "--porcelain"), f"dirty {base}")
            tree = git(base, "rev-parse", "--verify", ref + "^{tree}").decode().strip()
            disk = base if prefix else None
        elif prefix:
            base = ROOT
            # The original and GitHub import commits have identical trees but
            # different history. Pin the entire immutable tree in both clones.
            snapshot = IMPORT["snapshot_tree"]
            ref = snapshot + ":" + prefix
            active = ARCHIVE + ":" + prefix
            check(
                git(base, "rev-parse", active).decode().strip()
                == IMPORT["active_trees"][key],
                f"active tree drift {key}",
            )
            inspect(base, None, active, IMPORT["active_file_counts"][key])
            if key == "cli":
                check(
                    not (ROOT / prefix).exists()
                    and not git(ROOT, "ls-files", "--", prefix),
                    "retired CLI present",
                )
            elif key == "core":
                core_tree()
                retained = "HEAD:" + prefix
                count = git(ROOT, "ls-tree", "-r", "-z", retained).count(b"\0")
                inspect(ROOT, ROOT / prefix, retained, count)
                verify_core_reference(ROOT / prefix)
            else:
                live = "HEAD:" + prefix
                tree = git(base, "rev-parse", live).decode().strip()
                pin = json.loads((ROOT / "provenance/studio.json").read_text())["tree"]
                check(tree == pin, f"active tree drift {key}")
                count = int(
                    git(base, "ls-tree", "-r", "--name-only", live).count(b"\n")
                )
                inspect(base, ROOT / prefix, live, count)
            actual_delta = (
                git(
                    base,
                    "diff",
                    "--name-only",
                    "-z",
                    snapshot,
                    ARCHIVE,
                    "--",
                    prefix,
                )
                .decode()
                .split("\0")[:-1]
            )
            check(
                actual_delta == IMPORT["adaptations"].get(key, []),
                f"unreviewed delta {key}",
            )
            tree = git(base, "rev-parse", "--verify", ref).decode().strip()
            disk = None
            check(
                not git(ROOT, "status", "--porcelain", "--", prefix), f"dirty {prefix}"
            )
        else:
            continue
        check(tree == src["tree"], f"tree {key}")
        entries = inspect(base, disk, ref, src["files"])
        counts[key] = len(entries)
        version = tomllib.loads(
            git(
                base, "show", ref + ("/" if not external else ":") + "pyproject.toml"
            ).decode()
        )["project"]["version"]
        check(version == src["version"], f"version {key}")
        if key in ("cli", "studio_cli"):
            pin = json.loads(
                git(
                    base,
                    "show",
                    ref + ("/" if not external else ":") + "provenance/core.json",
                )
            )
            check(
                pin["revision"]
                == LOCK["sources"]["cli_core" if key == "cli" else "studio_core"][
                    "commit"
                ],
                f"core pin {key}",
            )
        if prefix:
            for name, *meta in entries:
                out.writerow(
                    [
                        src["repository"],
                        src["commit"],
                        name,
                        *meta,
                        key,
                        prefix + "/" + name,
                        "snapshot",
                        "retain upstream bytes and mode",
                        "sources-check",
                        "MAPPED",
                    ]
                )
    return table.getvalue(), counts


def cpu_cli_tree(tree):
    """Omit the archived launcher and executable before exporting either reference."""
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ | {"GIT_INDEX_FILE": str(Path(tmp) / "index")}

        def index(*args):
            return subprocess.check_output(
                ["git", "-C", ROOT, *args], env=env, text=True
            ).strip()

        index("read-tree", tree)
        files = index("ls-files", "-z", "--", "src/winding_field/_native/vc3d").split(
            "\0"
        )[:-1]
        check(len(files) == 2, "unexpected archived executable inventory")
        index("update-index", "--force-remove", "--", *files)
        return index("write-tree")


def current_trees():
    """Audit full upstream IDs and export only the inputs for CPU comparison."""
    current = ACTIVE["sources"]
    frozen = LOCK["sources"]
    for name in ("studio", "studio_cli", "studio_core"):
        check(current[name] == frozen[name], f"unexpected B1 change {name}")
    for name in ("core", "cli", "cli_core"):
        for field in ("repository", "prefix"):
            check(current[name][field] == frozen[name][field], f"source drift {name}")
    snapshot = IMPORT["snapshot_tree"]
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ | {"GIT_INDEX_FILE": str(Path(tmp) / "index")}

        def index(*args):
            return subprocess.check_output(
                ["git", "-C", ROOT, *args], env=env, text=True
            ).strip()

        delta = ACTIVE["delta"]
        paths = [entry["path"] for entry in delta]
        check(
            len(set(paths)) == len(paths)
            and all(
                path.startswith(("components/cli/", "components/core/"))
                and ".." not in Path(path).parts
                for path in paths
            ),
            "invalid active source paths",
        )
        # The upstream docs and Colab launcher conflict with the resident
        # CUDA policy. Keep only their original IDs and the author map IDs.
        hash_only = set(ACTIVE["upstream_hash_only"])
        check(
            hash_only
            == {
                "components/cli/.mailmap",
                "components/cli/README.md",
                "components/cli/docs/DOCKER.md",
                "components/cli/notebooks/scroll_winding_surface_to_spiral.ipynb",
                "components/cli/tests/test_colab_spiral.py",
                "components/core/.mailmap",
                "components/core/CHANGELOG.md",
            }
            and hash_only <= set(paths),
            "unexpected reference exclusion",
        )
        index("read-tree", snapshot)
        original = {
            name: (mode, oid)
            for name, mode, _, oid, _ in rows(
                git(ROOT, "ls-tree", "-r", "-l", "-z", snapshot, "--", *paths)
            )
        }
        for entry in delta:
            expected = (entry["mode"], entry["before"]) if entry["before"] else None
            check(
                original.get(entry["path"]) == expected,
                f"historical mismatch {entry['path']}",
            )
        # Build a complete, independently exportable science tree. Do not
        # insert candidate notebooks, tests or documentation into A1.
        index(
            "restore",
            "--source=" + ARCHIVE,
            "--staged",
            "--",
            *sorted(set(paths) - hash_only),
        )
        # Reconstruct the upstream release inputs from A. Never include the
        # candidate's optional dependencies or build comments in the A1 export.
        for manifest, substitutions in (
            ("components/core/pyproject.toml", (("core", "version"),)),
            (
                "components/cli/pyproject.toml",
                (("cli", "version"), ("cli_core", "commit")),
            ),
            ("components/cli/docker/cli.in", (("cli_core", "commit"),)),
        ):
            raw = git(ROOT, "show", snapshot + ":" + manifest)
            for name, key in substitutions:
                old = frozen[name][key].encode()
                check(raw.count(old) == 1, f"unexpected upstream template {manifest}")
                raw = raw.replace(old, current[name][key].encode())
            obj = (
                subprocess.check_output(
                    ["git", "-C", ROOT, "hash-object", "-w", "--stdin"], input=raw
                )
                .decode()
                .strip()
            )
            index("update-index", "--cacheinfo", "100644", obj, manifest)
        index("update-index", "--force-remove", "--", *sorted(hash_only))
        probe = {}
        for name in ("cli", "core"):
            prefix = current[name]["prefix"] + "/"
            tree = index("write-tree", "--prefix=" + prefix)
            count = current[name]["files"] - sum(
                p.startswith(prefix) for p in hash_only
            )
            if name == "cli":
                tree = cpu_cli_tree(tree)
                count -= 2
            inspect(ROOT, None, tree, count)
            probe[name] = {"tree": tree, "files": count}
            version = tomllib.loads(
                git(ROOT, "show", tree + ":pyproject.toml").decode()
            )["project"]["version"]
            check(version == current[name]["version"], f"upstream version {name}")
        pin = json.loads(
            git(ROOT, "show", probe["cli"]["tree"] + ":provenance/core.json")
        )
        check(
            pin["revision"] == current["cli_core"]["commit"]
            and pin["version"] == current["cli_core"]["version"],
            "A1 CLI core revision",
        )

        # Compute the exact upstream tree IDs including metadata. These
        # temporary trees may refer to blobs omitted from the monorepo.
        # Never write incomplete objects into the checkout's object database.
        objects = Path(tmp) / "objects"
        objects.mkdir()
        store = index("rev-parse", "--path-format=absolute", "--git-path", "objects")
        env.update(
            GIT_OBJECT_DIRECTORY=str(objects), GIT_ALTERNATE_OBJECT_DIRECTORIES=store
        )
        for entry in delta:
            path = entry["path"]
            if path in hash_only:
                index(
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    entry["mode"],
                    entry["after"],
                    path,
                )
            else:
                check(
                    index("ls-files", "-s", "--", path).split()[:2]
                    == [entry["mode"], entry["after"]],
                    f"upstream file drift {path}",
                )
        found = {}
        for name in ("core", "cli", "studio", "cli_core"):
            prefix = current[name]["prefix"]
            if name == "cli_core":
                index("update-index", "--force-remove", "components/core/.mailmap")
                prefix = "components/core"
            tree = index("write-tree", "--missing-ok", "--prefix=" + prefix + "/")
            check(tree == current[name]["tree"], f"upstream tree drift {name}")
            check(
                len(index("ls-files", "-z", "--", prefix).split("\0")) - 1
                == current[name]["files"],
                f"upstream count {name}",
            )
            found[name] = tree
        return {"upstream": found, "probe": probe}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    core = parser.add_mutually_exclusive_group()
    core.add_argument("--prepare-core", action="store_true")
    core.add_argument("--check-core", action="store_true")
    parser.add_argument(
        "--sources", type=Path, help="parent of the three clean original checkouts"
    )
    parser.add_argument(
        "--create-map",
        action="store_true",
        help="one-time creation from original Git objects",
    )
    args = parser.parse_args()
    if args.prepare_core or args.check_core:
        check(
            not args.sources and not args.create_map, "choose a single source operation"
        )
        directory = ROOT / "components/core"
        if args.prepare_core:
            export_core_reference(directory)
        else:
            check(verify_core_reference(directory), "missing Core reference")
        return
    if args.create_map and not args.sources:
        parser.error("--create-map requires --sources")
    content, counts = inventory(args.sources)
    if args.create_map:
        with MAP.open("x", newline="") as f:
            f.write(content)
    check(MAP.read_bytes() == content.encode(), "migration map mismatch")
    print(
        json.dumps(
            {
                "status": "PASS",
                "scope": "origins" if args.sources else "snapshot",
                "files": counts,
                "historical_sources": None if args.sources else current_trees(),
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
