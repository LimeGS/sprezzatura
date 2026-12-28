"""Read-only selection of paired, verified blocks across independent runs."""

import argparse
import os
import tempfile
from pathlib import Path

import campaign as c
import edge
import metrics
import report
import summarize


def select(out, sources):
    out.mkdir(parents=True, exist_ok=True)
    selected = {}
    for coord in sorted(c.PILOT):
        name = c.block(coord)
        folder = out / "pilot" / name
        for source in sources:
            pair = source / "pilot" / name
            if not (pair / "paired.json").is_file():
                continue
            c.require(c.read(pair / "paired.json")["blocks"] == 1, name)
            receipts = []
            settings = []
            for group in ("AB", "CD"):
                g = pair / group
                cfg = c.read(g / "settings.json")
                c.require(
                    cfg["only"] == list(coord) and cfg["paired_E24"] == (group == "CD"),
                    g,
                )
                c.require(
                    c.digest(g / name / "done.json")
                    == c.read(g / (name + ".sha256.json")),
                    g,
                )
                receipts.append(
                    c.verify(g / name, coord, c.LEVELS, c.digest(g / "settings.json"))
                )
                settings.append(
                    {
                        k: v
                        for k, v in cfg.items()
                        if k not in ("common_smoothing", "paired_E24")
                    }
                )
            c.require(settings[0] == settings[1], name)
            c.require(
                all(
                    receipts[0].get(k) == receipts[1].get(k)
                    for k in ("field_sources", "ct_sources", "ct_sha256", "range")
                ),
                name,
            )
            folder.mkdir(parents=True, exist_ok=True)
            for key in ("AB", "CD", "paired.json"):
                dst = folder / key
                if dst.exists():
                    c.require(dst.resolve() == (pair / key).resolve(), dst)
                else:
                    dst.symlink_to(os.path.relpath(pair / key, folder))
            selected[name] = {
                "source": os.path.relpath(source, out),
                "runner": settings[0]["code"]["fullrun.py"],
            }
            break
    c.save(out / "selection.json", selected)
    return selected


def analyze(out, sources):
    selected = select(out, sources)
    c.require(len(selected) == len(c.PILOT), "missing validated pairs")
    with tempfile.TemporaryDirectory() as td:
        c.save(
            out / "metrics.json",
            metrics.measure(out, sorted(c.PILOT), metrics.compile_kernel(Path(td))),
        )
    c.save(out / "references.json", metrics.references(out))
    if not (out / "cache").exists():
        (out / "cache").symlink_to(os.path.relpath(sources[0] / "cache", out))
    edge.run(out)
    report.build(out)
    summarize.summarize(out)
    c.save(
        out / "review.json",
        {
            "approved": False,
            "scope": "pilot",
            "continuous_turn": False,
            "runner_variants": len({v["runner"] for v in selected.values()}),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    analyze(args.out, args.sources)
