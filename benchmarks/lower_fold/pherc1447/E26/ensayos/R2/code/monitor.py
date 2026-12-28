"""Process verified pairs eagerly. Compute cross-block checks once both inputs are available."""

import tempfile
import time
from pathlib import Path

import campaign as c
import collect_pilot
import edge
import metrics
import report
import summarize
from metrics import intersect, mesh

root = Path(__file__).resolve().parents[1]
out = root / "merged"
out.mkdir(exist_ok=True)
if not (out / "cache").exists():
    (out / "cache").symlink_to("../run/cache")


def neighbors(rows, lib, coords):
    for coord in sorted(coords):
        b = c.block(coord)
        for i in range(3):
            other = tuple(z + (j == i) for j, z in enumerate(coord))
            if other not in coords:
                continue
            name = c.block(other)
            for group in ("AB", "CD"):
                a, d = [out / "pilot" / k / group / k for k in (b, name)]
                plane = c.read(a / "done.json")["core_stop_zyx"][i] * 2 + [0, 480, 0][i]
                for n in (90, 91):
                    key = group + str(n)
                    row = rows[b][key]
                    if name in row:
                        continue
                    if row["status"] != "atlas":
                        row[name] = {
                            "missing_current": True,
                            "neighbor": rows[name][key]["status"],
                        }
                        continue
                    p, t = mesh(a, n)[:2]
                    for m in [181 - n, n]:
                        status = rows[name][group + str(m)]["status"]
                        if status != "atlas":
                            if m == n:
                                row[name] = {"missing_neighbor": True, "status": status}
                            continue
                        q, f = mesh(d, m)[:2]
                        hits = len(intersect(lib, p, t, q, f)[0])
                        if m == n:
                            row[name] = {
                                "seam": metrics.seam(p, q, 2 - i, plane),
                                "same_level_crossings": hits,
                            }
                        else:
                            row[name + "_other_turn"] = hits
        c.save(out / "pilot" / b / "geometry.json", rows[b])


def main():
    rows = {}
    edges = {}
    with tempfile.TemporaryDirectory() as td:
        lib = metrics.compile_kernel(Path(td))
        while True:
            exits = [root / "log" / ("-".join(map(str, x)) + ".exit") for x in c.PILOT]
            done = all(log.is_file() for log in exits)
            coords = [
                x
                for x in sorted(c.PILOT)
                if (root / "run/pilot" / c.block(x) / "paired.json").exists()
            ]
            for x in coords:
                b = c.block(x)
                if b in rows:
                    continue
                collect_pilot.select(out, [root / "run"])
                cache = out / "pilot" / b / "bound-audit.json"
                key = [
                    c.digest(out / "pilot" / b / g / b / "done.json")
                    for g in ("AB", "CD")
                ]
                key += [
                    c.digest(c.ROOT / name)
                    for name in ("metrics.py", "edge.py", "stretch.py", "monitor.py")
                ]
                if not cache.exists():
                    print("start", b, flush=True)
                    row = metrics.measure(out, [x], lib)[b]
                    edge.PILOT = {x}
                    edge.run(out)
                    c.save(cache, [key, row, c.read(out / "edges.json")])
                bound, row, e = c.read(cache)
                c.require(bound == key, "stale audit")
                rows[b] = row
                edges.update(e)
                print("ready", b, flush=True)
            if rows:
                neighbors(rows, lib, coords)
                c.save(out / "metrics.json", rows)
                c.save(out / "edges.json", edges)
                report.build(out)
                summarize.summarize(out)
            if done:
                break
            time.sleep(18)
        c.require(
            all(int(log.read_text()) == 0 for log in exits)
            and set(rows) == {c.block(x) for x in c.PILOT},
            "incomplete pilot",
        )
        if len(rows) == 9:
            c.save(out / "references.json", metrics.references(out))
        from certify import validate

        validate()
        print("finished", len(rows), flush=True)


if __name__ == "__main__":
    main()
