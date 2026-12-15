"""Stage a locked Radix experiment without modifying Studio or its frozen imports."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

MODULES = {
    "Tabs": "tabs",
    "Dialog": "dialog",
    "Slot": "slot",
    "Toggle": "toggle",
    "ToggleGroup": "toggle-group",
    "RadioGroup": "radio-group",
    "Collapsible": "collapsible",
}
IMPORT = re.compile(
    r'^import \{ (\w+)(?: as (\w+))? \} from "radix-ui";$', re.MULTILINE
)


def graph(packages):
    return {
        "locked": len(packages) - 1,
        "production": sum(bool(k) and not v.get("dev") for k, v in packages.items()),
    }


def stage(source, output):
    if output.is_relative_to(source):
        raise ValueError("output cannot be under Studio")
    output.mkdir()
    web = output / "apps/web"
    shutil.copytree(
        source / "apps/web",
        web,
        ignore=shutil.ignore_patterns(
            "node_modules", "dist", ".env*", "test-results", "playwright-report"
        ),
    )
    scans = Path("services/api/studio_api/public_scans.json")
    (output / scans).parent.mkdir(parents=True)
    shutil.copyfile(source / scans, output / scans)
    package = web / "package.json"
    lock = web / "package-lock.json"
    data = json.loads(package.read_text())
    before = json.loads(lock.read_text())["packages"]
    deps = data["dependencies"]
    del deps["radix-ui"]
    pinned = before["node_modules/radix-ui"]["dependencies"]
    used = set()

    def change(match):
        name, alias = match.groups()
        used.add(name)
        module = "@radix-ui/react-" + MODULES[name]
        deps[module] = pinned[module]
        return f'import * as {alias or name} from "{module}";'

    touched = []
    for path in sorted((web / "src").rglob("*")):
        if path.suffix not in {".ts", ".tsx", ".js", ".jsx"}:
            continue
        original = path.read_text()
        modified = IMPORT.sub(change, original)
        if re.search(r"""["']radix-ui["']""", modified):
            raise ValueError(f"unhandled import in {path}")
        if modified != original:
            path.write_text(modified)
            touched.append(str(path.relative_to(web)))
    if used != MODULES.keys():
        raise ValueError("review the changed Radix consumer set")
    data["dependencies"] = dict(sorted(deps.items()))
    package.write_text(json.dumps(data, indent=2) + "\n")
    subprocess.run(
        [
            "npm",
            "install",
            "--package-lock-only",
            "--offline",
            "--ignore-scripts",
            "--no-fund",
            "--no-audit",
        ],
        cwd=web,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    after = json.loads(lock.read_text())["packages"]
    if "node_modules/radix-ui" in after:
        raise ValueError("aggregate retained")
    for name, entry in after.items():
        if name and any(
            entry.get(k) != before[name].get(k)
            for k in ("version", "resolved", "integrity")
        ):
            raise ValueError(f"unexpected dependency drift: {name}")
    return {
        "before": graph(before),
        "after": graph(after),
        "files": touched,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "promotion": "NOT_RUN",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--studio", type=Path, default=Path(__file__).resolve().parents[2] / "studio"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(stage(args.studio.resolve(), args.output.resolve()), sort_keys=True)
    )
