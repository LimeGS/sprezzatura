"""Rerun paired pilot geometries with a higher iteration cap in an isolated directory."""

import fcntl
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import campaign as c


def main(original, out, coord):
    c.require(coord in c.PILOT and original != out, "isolated pilot retry")
    out.mkdir(parents=True, exist_ok=True)
    c.args = SimpleNamespace(out=out, workers=1)
    c.lock = (out / (c.block(coord) + ".lock")).open("a")
    fcntl.flock(c.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    kit = out / "retry-kit"
    with (out / "setup.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not (out / "cache").exists():
            (out / "cache").symlink_to(original / "cache", target_is_directory=True)
        if not kit.exists():
            shutil.copytree(c.KIT / "tools", kit / "tools")
            path = kit / "tools/fullrun.py"
            data = path.read_text()
            old = '"flattening": "turn-slim",'
            c.require(data.count(old) == 1, "runner version")
            path.write_text(
                data.replace(
                    old, old + '\n        "fibre_align": {"iterations": 1200},'
                )
            )
    c.KIT = kit
    c.plan = c.offline(kit / "tools")
    c.pair(coord)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]).resolve(),
        Path(sys.argv[2]).resolve(),
        tuple(map(int, sys.argv[3:])),
    )
