"""Optional CPU or GPU smoke test limited to block 100. Never certify the full pilot."""

import fcntl
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import campaign as c
import edge
import metrics


def main(out):
    coords = {(100, 5, 4)}
    out.mkdir(parents=True, exist_ok=True)
    c.args = SimpleNamespace(out=out, workers=1)
    c.lock = (out / "campaign.lock").open("a")
    fcntl.flock(c.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    c.plan = c.offline(c.KIT / "tools")
    c.pair((100, 5, 4))
    with tempfile.TemporaryDirectory() as tmp:
        c.save(
            out / "control.json",
            metrics.measure(out, sorted(coords), metrics.compile_kernel(Path(tmp))),
        )
    edge.PILOT = coords
    edge.run(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
