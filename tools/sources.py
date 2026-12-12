"""Audit the immutable cut or a locally materialized migration snapshot."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "provenance/sources.lock.json").read_text())
IMPORT = json.loads((ROOT / "provenance/import.json").read_text())
MAP = ROOT / "docs/migration/files.csv"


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
            active = "HEAD:" + prefix
            check(
                git(base, "rev-parse", active).decode().strip()
                == IMPORT["active_trees"][key],
                f"active tree drift {key}",
            )
            inspect(base, ROOT / prefix, active, IMPORT["active_file_counts"][key])
            actual_delta = (
                git(
                    base,
                    "diff",
                    "--name-only",
                    "-z",
                    snapshot,
                    "HEAD",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, help="parent of the three clean original checkouts"
    )
    parser.add_argument(
        "--create-map",
        action="store_true",
        help="one-time creation from original Git objects",
    )
    args = parser.parse_args()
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
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
