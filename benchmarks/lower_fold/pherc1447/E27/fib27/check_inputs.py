"""Recreate the exact curve and native inputs in a fresh isolated directory."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from prepare import DIR, check, read, sha

if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=DIR) as td:
        out = Path(td)
        shutil.copy(DIR / "prepare.py", out)
        subprocess.run([sys.executable, str(out / "prepare.py")], check=True)
        for name in (
            "input.json",
            "trace.npz",
            "fit.spz",
            "inputs/W.npy",
            "inputs/ct.npy",
        ):
            check(sha(out / name) == sha(DIR / name), name)
        for arm in ("plain", "zero", "low"):
            cfg = read(out / arm / "config.json")
            origin = read(DIR / arm / "config.json")
            for key in ("ct", "field", "fibres"):
                if key in cfg:
                    check(
                        Path(cfg[key]).relative_to(out)
                        == Path(origin[key]).relative_to(
                            Path(origin["ct"]).parent.parent
                        ),
                        key,
                    )
                    cfg[key] = origin[key]
            check(cfg == origin, arm)
        print(
            "Pinned inputs, trajectory and normalized configurations verified against",
            os.environ["R"],
        )
