"""Offline precision calibration, constrained search and independent verification."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

if __package__:
    from . import quant_bench, quant_dataset
    from . import quant_geometry as geo
    from . import quant_search as search
else:
    import quant_bench
    import quant_dataset
    import quant_geometry as geo
    import quant_search as search


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def encoded(data):
    return json.dumps(
        data, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def fingerprint(data):
    return hashlib.sha256(encoded(data)).hexdigest()


def save(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encoded(data) + b"\n")
    os.replace(f.name, path)


def read(path):
    return json.loads(Path(path).read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def aggregate(rows):
    check(rows, "empty evaluation split")
    penalties = [float(r["penalty"]) for r in rows]
    check(all(math.isfinite(x) and x >= 0 for x in penalties), "invalid penalty")
    return {
        "passed": all(r["passed"] for r in rows),
        "penalty": max(penalties),
        "windows": rows,
    }


class Study:
    def __init__(self, args):
        self.args = a = args
        self.root = a.output
        self.root.mkdir(parents=True, exist_ok=True)
        if a.stage == "validate":
            check(
                (self.root / "candidate.json").is_file(), "optimize before validation"
            )
        self.manifest = quant_dataset.load_manifest(a.dataset)
        self.side = s = self.manifest["side"]
        check(0 <= a.border < s // 2, "invalid border")
        check(
            a.model != "qual" or (a.border >= 8 and a.border % 2 == 0 and s % 64 == 0),
            "Qual requires a multiple of 64 and even border >= 8",
        )
        check(
            not a.accelerate or a.device.startswith("cuda:"),
            "accelerated mode requires CUDA",
        )
        check(a.budget > 0, "positive search budget required")
        self.worker = a.worker or a.binary.with_name("sprezzatura-nn")
        limits = dict(geo.DEFAULT_LIMITS[a.model])
        for pair in a.limit:
            name, value = pair.split("=", 1)
            check(name in limits, f"unknown {a.model} limit {name}")
            limits[name] = float(value)
        check(
            all(math.isfinite(x) and x >= 0 for x in limits.values()), "invalid limit"
        )
        self.info = {
            "model": a.model,
            "side": s,
            "device": a.device,
            "border": a.border,
            "checkpoint_sha256": digest(a.checkpoint),
            "binary_sha256": digest(a.binary),
            "worker_sha256": digest(self.worker) if a.model == "qual" else None,
            "dataset_sha256": digest(a.dataset),
            "accelerate": a.accelerate,
            "limits": limits,
            "code": {
                Path(f).name: digest(f)
                for f in (
                    __file__,
                    quant_bench.__file__,
                    geo.__file__,
                    search.__file__,
                    quant_dataset.__file__,
                )
            },
        }
        self.info["settings"] = {
            k: v for k, v in os.environ.items() if k.startswith("SPREZZATURA_NN_")
        }
        identity = self.root / "study.json"
        if identity.exists():
            check(
                read(identity) == self.info,
                "study inputs changed, choose a fresh output directory",
            )
        else:
            check(not any(self.root.iterdir()), "unexpected files in output directory")
            save(identity, self.info)
        self.base = [
            a.binary.resolve(),
            a.device,
            a.model,
            a.checkpoint.resolve(),
            str(s),
        ]
        self.maps = 2 if a.model == "qual" else 5
        self.inputs = {}
        self.refs = {}
        self.cal = None

    def windows(self, split):
        return [r for r in self.manifest["windows"] if r["split"] == split]

    def stage(self, split):
        if split not in self.inputs:
            records = self.windows(split)
            check(records, f"missing {split} windows")
            path = self.root / (split + ".raw")
            with path.open("wb") as dst:
                for row in records:
                    data = Path(row["path"]).read_bytes()
                    check(
                        len(data) == self.side**3
                        and hashlib.sha256(data).hexdigest() == row["sha256"],
                        "CT changed during staging",
                    )
                    dst.write(data)
            self.inputs[split] = path
        return self.inputs[split]

    def forward(self, split, mode, output, extra=None):
        cmd = self.base + [mode] + ([extra] if extra else [])
        count = len(self.windows(split))
        source = self.stage(split)
        t0 = time.perf_counter()
        with source.open("rb") as src, output.open("wb") as dst:
            proc = subprocess.run(
                cmd,
                stdin=src,
                stdout=dst,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
        if proc.returncode:
            raise RuntimeError(proc.stderr[-4000:])
        shape = (count, self.maps, self.side, self.side, self.side)
        check(
            output.stat().st_size == math.prod(shape) * 4, "invalid native map length"
        )
        times = [
            float(t) for t in re.findall(r"forward_ms\s+([0-9.eE+-]+)", proc.stderr)
        ]
        check(
            len(times) == count and all(0 < t < math.inf for t in times),
            "missing window timing",
        )
        counts = [int(t) for t in re.findall(r"accelerated_total (\d+)", proc.stderr)]
        check(len(counts) == count, "missing dispatch counters")
        timing = {
            "accelerated_calls": counts[-1],
            "process_s": time.perf_counter() - t0,
            "forward_ms": times,
            "log": proc.stderr[-2048:],
        }
        return np.memmap(output, mode="r", dtype="=f4", shape=shape), timing

    def calibrate(self):
        path = self.root / "calibration.json"
        if not path.exists():
            temp = self.root / "observations.tmp"
            maps, timing = self.forward(
                "calibration", "calibrate", self.root / "calibration.bin", temp
            )
            check(
                all(np.isfinite(cube).all() for cube in maps),
                "nonfinite calibration maps",
            )
            cal = read(temp)
            check(
                cal["layers"] and cal["windows"] == len(maps),
                "calibration coverage mismatch",
            )
            cal["study_sha256"] = fingerprint(self.info)
            save(self.root / "calibration-timing.json", timing)
            del maps
            (self.root / "calibration.bin").unlink()
            save(path, cal)
            temp.unlink()
        self.cal = read(path)
        check(
            self.cal["study_sha256"] == fingerprint(self.info), "unrelated calibration"
        )
        for key in ("model", "side", "device", "checkpoint_sha256"):
            check(self.cal[key] == self.info[key], "calibration metadata mismatch")
        return self.cal

    def profile(self, layers):
        return dict(
            self.info,
            schema="sprezzatura-precision-v1",
            status="candidate",
            layers=layers,
            backend=self.cal["backend"],
            calibration_sha256=fingerprint(self.cal),
        )

    def evaluate(self, layers, split="search"):
        profile = self.profile(layers)
        key = fingerprint(profile)
        directory = self.root / (split + "-scores")
        directory.mkdir(exist_ok=True)
        dest = directory / (key + ".json")
        if dest.exists():
            cached = read(dest)
            check(
                cached["profile_sha256"] == key
                and [r["sha256"] for r in cached["windows"]]
                == [r["sha256"] for r in self.windows(split)],
                "corrupt score cache",
            )
            if cached.get("unsupported"):
                return cached
            return dict(cached, **aggregate(cached["windows"]))
        if split not in self.refs:
            ref, timing = self.forward(split, "bf16", self.root / (split + "-bf16.bin"))
            self.refs[split] = ref
            save(self.root / (split + "-baseline.json"), timing)
        ref = self.refs[split]
        with tempfile.TemporaryDirectory(dir=self.root) as d:
            path = Path(d) / "candidate.json"
            save(path, profile)
            pred, timing = self.forward(split, "profile", Path(d) / "maps.bin", path)
            rows = []
            for item, x, y in zip(self.windows(split), ref, pred, strict=True):
                row = geo.evaluate(
                    self.args.model,
                    x,
                    y,
                    self.args.border,
                    self.worker,
                    self.args.device,
                    self.info["limits"],
                )
                rows.append(dict(row, sha256=item["sha256"]))
            del pred
        result = dict(aggregate(rows), timing=timing, profile_sha256=key)
        if self.args.accelerate and layers and not timing["accelerated_calls"]:
            result.update(
                passed=False, penalty=max(2.0, result["penalty"]), unsupported=True
            )
        if self.args.accelerate and timing["forward_ms"]:
            result["latency_ms"] = statistics.median(timing["forward_ms"])
        save(dest, result)
        print(
            f"{split}: {len(layers)} layers, pass={result['passed']}, penalty={result['penalty']:.5g}",
            file=sys.stderr,
            flush=True,
        )
        return result

    def sensitivity(self):
        a = self.args
        history = search.sensitivity(
            self.cal,
            self.evaluate,
            budget=a.sensitivity_budget,
            formats=a.formats,
            native_only=a.accelerate,
        )
        save(self.root / "sensitivity.json", history)
        return history

    def optimize(self, history=None):
        a = self.args

        def score_candidate(config):
            raw = self.evaluate(config)
            if not a.adaptive:
                return raw
            policy = geo.fit_policy(raw["windows"])
            evaluation = dict(raw, passed=acceptable(raw, policy, a.max_retry))
            if baseline_ms is not None:
                retries = policy["calibration"]["fallback_fraction"]
                evaluation["latency_ms"] = raw["latency_ms"] + retries * baseline_ms
            return evaluation

        baseline_ms = None
        if a.accelerate:
            baseline_ms = self.evaluate({})["latency_ms"]
        layers, trials = search.optimize(
            self.cal,
            score_candidate,
            objective=a.objective,
            baseline_ms=baseline_ms,
            native_only=a.accelerate,
            budget=a.budget,
            formats=a.formats,
            sensitivity_history=history,
        )
        save(self.root / "search.json", trials)
        # Keep the best rejected trial for diagnosis. Never promote it as a passing profile.
        feasible = bool(layers)
        if not feasible:
            rejected = [t for t in trials if t.get("layers")]
            check(rejected, "no quantized candidate was evaluated")
            trial = min(rejected, key=lambda t: t["result"]["penalty"])
            layers = search.expand(self.cal, trial["layers"])
        score = self.evaluate(layers)
        policy = geo.fit_policy(score["windows"]) if a.adaptive else None
        chosen = dict(
            self.profile(layers),
            objective=a.objective,
            adaptive=policy,
            max_retry=a.max_retry,
            search_passed=bool(feasible and acceptable(score, policy, a.max_retry)),
            search_score=score["profile_sha256"],
        )
        lock = self.root / "holdout.json"
        check(
            not lock.exists() or read(lock) == fingerprint(chosen),
            "holdout locked to another candidate",
        )
        save(self.root / "candidate.json", chosen)
        return chosen

    def validate(self):
        chosen = read(self.root / "candidate.json")
        for key, value in self.profile(chosen["layers"]).items():
            check(chosen[key] == value, f"changed candidate {key}")
        search_score = self.evaluate(chosen["layers"])
        check(
            search_score["profile_sha256"] == chosen["search_score"],
            "candidate changed since search",
        )
        policy = chosen.get("adaptive")
        if policy is not None:
            check(
                policy == geo.fit_policy(search_score["windows"]),
                "policy changed after search",
            )
        dest = self.root / "validation.json"
        lock = self.root / "holdout.json"
        if lock.exists():
            check(
                read(lock) == fingerprint(chosen),
                "holdout already used by another candidate",
            )
        else:
            save(lock, fingerprint(chosen))
        score = self.evaluate(chosen["layers"], "validation")
        audit = geo.audit_policy(policy, score["windows"]) if policy else None
        ok = (
            chosen["search_passed"]
            and acceptable(search_score, policy, chosen["max_retry"])
            and acceptable(score, policy, chosen["max_retry"])
        )
        status = "validated" if ok else "rejected"
        report = dict(
            score,
            raw_passed=score["passed"],
            accepted=ok,
            adaptive_audit=audit,
            status=status,
            candidate_sha256=fingerprint(chosen),
        )
        save(dest, report)
        save(
            self.root / "profile.json",
            dict(chosen, status=status, validation_sha256=fingerprint(report)),
        )
        return report


def acceptable(score, policy, max_retry):
    if score.get("unsupported"):
        return False
    if not policy:
        return score["passed"]
    audit = geo.audit_policy(policy, score["windows"])
    return (
        audit["false_negatives"] == 0
        and audit["accepted_count"] > 0
        and audit["fallback_fraction"] <= max_retry
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("calibrate", "sensitivity", "optimize", "validate", "run")
    )
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument(
        "--worker",
        type=Path,
        help="sprezzatura-nn beside the quant executable by default",
    )
    p.add_argument("--model", required=True, choices=("qual", "winding"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--objective",
        choices=("quality", "memory", "balanced", "throughput", "experimental"),
        default="balanced",
    )
    p.add_argument("--budget", type=int, default=32)
    p.add_argument(
        "--sensitivity-budget", type=int, help="default probes every eligible layer"
    )
    p.add_argument("--formats", default="fp8,nvfp4")
    p.add_argument("--border", type=int, default=8)
    p.add_argument("--limit", action="append", default=[], metavar="METRIC=VALUE")
    p.add_argument(
        "--accelerate",
        action="store_true",
        help="enable CUDA dispatch and measured latency ranking",
    )
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--max-retry", type=float, default=0.25)
    a = p.parse_args()
    check(0 <= a.max_retry <= 1, "invalid retry fraction")
    # One writer per study. A concurrent trial must never replace a staged input.
    import fcntl

    a.output.mkdir(parents=True, exist_ok=True)
    fd = os.open(a.output, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(a)
    finally:
        os.close(fd)


def execute(a):
    study = Study(a)
    study.calibrate()
    history = None
    if a.stage in ("sensitivity", "run"):
        history = study.sensitivity()
    if a.stage in ("optimize", "run"):
        path = study.root / "sensitivity.json"
        if history is None and path.exists():
            history = read(path)
        study.optimize(history)
    if a.stage in ("validate", "run"):
        report = study.validate()
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "report": str(study.root / "validation.json"),
                }
            )
        )
    else:
        print(study.root)


if __name__ == "__main__":
    main()
