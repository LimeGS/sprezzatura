"""Execute all native arms with per-process resource reporting on macOS."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from prepare import DIR, check, read, sha, write


def run(verify: bool) -> None:
    cli = Path(os.environ["SPZ_CLI"])
    data = read(DIR / "input.json")
    check(sha(cli) == data["cli"], "binary")
    target = DIR / "replica" if verify else DIR
    if verify:
        target.mkdir()
    for name in ("plain", "zero", "low"):
        cfg = DIR / name / "config.json"
        out = target / name
        if verify:
            out.mkdir()
        with (out / "run.log").open("xb") as log:
            start = time.monotonic()
            cmd = [
                str(cli),
                "extract-sheet",
                "--config",
                str(cfg),
                "--output",
                str(out / "sheet"),
            ]
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as p:
                _, status, r = os.wait4(p.pid, 0)
                p.returncode = os.waitstatus_to_exitcode(status)
            report = {
                "returncode": p.returncode,
                "wall_s": time.monotonic() - start,
                "user_s": r.ru_utime,
                "system_s": r.ru_stime,
                "peak_rss_bytes": r.ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
            }
        write(out / "usage.json", report)
        check(p.returncode == 0, "solver failed")
        if verify:
            files = (
                "mesh.obj",
                "xyz.npy",
                "mask.npy",
                "normals.npy",
                "SHEET-EXTRACT.json",
            )
            report["sha256"] = {k: sha(out / "sheet" / k) for k in files}
            write(out / "usage.json", report)
            for k, h in report["sha256"].items():
                check(h == sha(DIR / name / "sheet" / k), "repeat differs " + k)
        print(name, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replica", action="store_true")
    run(parser.parse_args().replica)
