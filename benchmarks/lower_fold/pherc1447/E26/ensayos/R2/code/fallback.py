"""Independent CD for failed control. Separate paired halo sensitivity, never pool with R2."""

import sys
from types import SimpleNamespace

import campaign as c
from isolate import f, root, run

coord = (168, 9, 5)
name = c.block(coord)
mode = sys.argv[1]
if mode == "CD":
    out = root / "run"
    c.require(
        c.read(out / "pilot" / name / "AB/summary.json")["unconverged"], "control"
    )
    c.args = SimpleNamespace(out=out, workers=1)
    c.KIT = out / "retry-kit"
    c.lock = (out / "diagnostic.lock").open("a")
    import fcntl

    fcntl.flock(c.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    c.execute(out / "pilot" / name / "CD", "CD", coord, 1, c.offline(c.KIT / "tools"))
else:
    c.require(mode in ("h14AB", "h14CD"), "scope")
    old = f.bounds

    def padded(field, key, halo):
        return old(field, key, 14)

    f.bounds = padded
    run(mode, coord)
