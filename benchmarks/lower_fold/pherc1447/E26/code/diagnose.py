"""Independent CD arm for failed AB cases. Preserve failures and never create paired.json."""

import fcntl
import sys
from pathlib import Path
from types import SimpleNamespace

import campaign as c


def run(base, source, out, coord):
    name = c.block(coord)
    original = source / "pilot" / name / "AB"
    c.require(
        read_failed(original), "use normal paired workflow for successful controls"
    )
    c.require(out != source, "isolate diagnostic run")
    out.mkdir(parents=True, exist_ok=True)
    c.args = SimpleNamespace(out=out, workers=1)
    c.lock = (out / (name + ".lock")).open("a")
    fcntl.flock(c.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (out / "setup.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not (out / "cache").exists():
            (out / "cache").symlink_to(base / "cache", target_is_directory=True)
    plan = c.offline(c.KIT / "tools")
    dest = out / "pilot" / name
    dest.mkdir(parents=True, exist_ok=True)
    c.save(dest / "EXCLUDED.json", {"reason": "AB nonconvergence", "eligible": False})
    c.execute(dest / "CD", "CD", coord, 1, plan)


def read_failed(path):
    return c.read(path / "summary.json")["unconverged"]


if __name__ == "__main__":
    run(*(Path(k).resolve() for k in sys.argv[1:4]), tuple(map(int, sys.argv[4:])))
