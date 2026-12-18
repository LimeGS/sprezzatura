"""Offline precision calibration, constrained search and independent verification."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

if __package__:
    from . import quant_dataset, quant_replay
else:
    import quant_dataset
    import quant_replay


OFFLINE = quant_replay.OFFLINE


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


def check_surface_input(log: str, expected: str) -> None:
    """Old native benchmarks always used scaled CT and omitted the marker."""
    markers = [line for line in log.splitlines() if line.startswith("surface_input")]
    if not markers and expected == "scaled":
        return
    if expected not in ("scaled", "raw") or markers != [f"surface_input {expected}"]:
        raise ValueError("native benchmark surface input mismatch")


def offline(command, *args, **request):
    result = subprocess.run(
        [OFFLINE, command, *args],
        input=encoded(request) if request else b"",
        capture_output=True,
        check=False,
    )
    check(result.returncode == 0, result.stderr.decode(errors="replace"))
    return json.loads(result.stdout)


def search(calibration, evaluate, **options):
    """Supply full study evaluations to the native search in proposal order."""
    request = {"calibration": calibration}
    request.update({k: v for k, v in options.items() if v is not None})
    with subprocess.Popen(
        [OFFLINE, "search"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        try:
            while True:
                process.stdin.write(encoded(request) + b"\n")
                process.stdin.flush()
                line = process.stdout.readline()
                check(line, "offline search terminated before returning a history")
                response = json.loads(line)
                if "evaluate" not in response:
                    check(process.wait() == 0, "offline search failed")
                    return response
                request = evaluate(response["evaluate"])
        except BaseException:
            process.kill()
            raise


def forward_median(timing):
    times = timing["forward_ms"]
    # The first window can include initialization of convolution and GEMM plans.
    return statistics.median(times[1:] or times)


def aggregate(rows):
    check(rows, "empty evaluation split")
    penalties = [float(r["penalty"]) for r in rows]
    check(all(math.isfinite(x) and x >= 0 for x in penalties), "invalid penalty")
    return {
        "passed": all(r["passed"] for r in rows),
        "penalty": max(penalties),
        "windows": rows,
    }


def protected_maps(reference, prediction, border, phase):
    """Match the stream intervention before gradients and phase rounding."""
    if not border and not phase:
        return prediction
    result = reference.copy() if border else prediction.copy()
    if border:
        core = (slice(None),) + (slice(border, -border),) * 3
        result[core] = prediction[core]
    if phase:
        result[1] = reference[1]
    return result


def combine_reconstruction(row, reconstruction):
    row["reconstruction"] = reconstruction
    row["passed"] = row["passed"] and reconstruction["passed"]
    row["penalty"] = max(row["penalty"], reconstruction["penalty"])
    row["violations"].extend(
        "reconstruction: " + v for v in reconstruction["violations"]
    )


class Study:
    def __init__(self, args):
        self.args = a = args
        check(
            a.model == "winding" or a.surface_input == "scaled",
            "raw surface input is only available for Winding",
        )
        # Every arm, including the BF16 teacher, uses the same explicit scale.
        self.env = os.environ.copy()
        self.env.pop("SPREZZATURA_NN_SURFACE_INPUT", None)
        self.surface = {}
        if a.model == "winding":
            self.env["SPREZZATURA_NN_SURFACE_INPUT"] = a.surface_input
            self.surface["surface_input"] = a.surface_input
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
        limits = offline("defaults", a.model)
        for pair in a.limit:
            name, value = pair.split("=", 1)
            check(name in limits, f"unknown {a.model} limit {name}")
            limits[name] = float(value)
        check(
            all(math.isfinite(x) and x >= 0 for x in limits.values()), "invalid limit"
        )
        self.dual = bool(a.reference_border or a.protect_phase)
        check(
            not a.adaptive or a.overlap_power == 1,
            "adaptive retries require the original overlap weights",
        )
        check(0 <= a.reference_border < s // 2, "invalid reference border")
        check(
            not self.dual or a.objective in ("quality", "experimental"),
            "two full forwards require the quality or experimental objective",
        )
        check(
            a.model == "winding"
            or not (
                self.dual or a.distill or a.reconstruction_plan or a.overlap_power != 1
            ),
            "only Winding supports these map corrections",
        )
        check(
            bool(a.coordinator) == bool(a.reconstruction_plan),
            "supply both coordinator and reconstruction plan",
        )
        self.plans = read(a.reconstruction_plan) if a.reconstruction_plan else {}
        if a.reconstruction_plan:
            allowed = {
                r["sha256"]
                for r in self.manifest["windows"]
                if r["split"] in ("search", "validation")
            }
            check(
                isinstance(self.plans, dict)
                and self.plans
                and self.plans.keys() <= allowed,
                "reconstruction plans must identify search or validation crops by digest",
            )
        self.adapters = {}
        self.info = {
            **self.surface,
            "fp32_qdq": a.device == "cpu" and not a.legacy_qdq,
            "distill": a.distill,
            "reference_border": a.reference_border,
            "protect_phase": a.protect_phase,
            "overlap_power": a.overlap_power,
            "coordinator_sha256": digest(a.coordinator) if a.coordinator else None,
            "plans_sha256": fingerprint(self.plans),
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
                    OFFLINE,
                    quant_dataset.__file__,
                    quant_replay.__file__,
                )
            },
        }
        self.info["settings"] = {
            k: v for k, v in self.env.items() if k.startswith("SPREZZATURA_NN_")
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

    def check_surface_input(self, metadata, source):
        # Before scale selection the native benchmark always ran scaled.
        if self.args.model == "winding":
            check(
                metadata.get("surface_input", "scaled") == self.args.surface_input,
                f"{source} surface input mismatch",
            )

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
                    if self.warmup(split):
                        dst.write(data)
            self.inputs[split] = path
        return self.inputs[split]

    def warmup(self, split):
        # A single-window packed comparison needs a second, warm pass on
        # both arms. Larger splits already omit the cold time from the median.
        return (
            self.args.accelerate
            and split != "calibration"
            and len(self.windows(split)) == 1
        )

    def forward(self, split, mode, output, extra=None):
        cmd = self.base + [mode] + ([extra] if extra else [])
        count = len(self.windows(split))
        warmup = int(self.warmup(split))
        source = self.stage(split)
        t0 = time.perf_counter()
        with (
            (
                tempfile.TemporaryFile(dir=self.root) if warmup else output.open("wb")
            ) as dst,
            source.open("rb") as src,
        ):
            proc = subprocess.run(
                cmd,
                env=self.env,
                stdin=src,
                stdout=dst,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-4000:])
            if self.args.model == "winding":
                check_surface_input(proc.stderr, self.args.surface_input)
            if warmup:
                dst.seek(self.maps * self.side**3 * 4)
                with output.open("wb") as out:
                    shutil.copyfileobj(dst, out)
        shape = (count, self.maps, self.side, self.side, self.side)
        check(
            output.stat().st_size == math.prod(shape) * 4, "invalid native map length"
        )
        times = [
            float(t) for t in re.findall(r"forward_ms\s+([0-9.eE+-]+)", proc.stderr)
        ]
        check(
            len(times) == count + warmup and all(0 < t < math.inf for t in times),
            "missing window timing",
        )
        counts = [int(t) for t in re.findall(r"accelerated_total (\d+)", proc.stderr)]
        check(len(counts) == count + warmup, "missing dispatch counters")
        timing = {
            **self.surface,
            "accelerated_calls": counts[-1] - (counts[0] if warmup else 0),
            "extra_warmup": bool(warmup),
            "process_s": time.perf_counter() - t0,
            "forward_ms": times[warmup:],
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
            self.check_surface_input(cal, "calibration")
            cal.update(self.surface)
            check(
                cal["layers"] and cal["windows"] == len(maps),
                "calibration coverage mismatch",
            )
            cal["study_sha256"] = fingerprint(self.info)
            save(self.root / "calibration-timing.json", timing)
            del maps
            if self.args.distill:
                cal["teacher_sha256"] = digest(self.root / "calibration.bin")
            else:
                (self.root / "calibration.bin").unlink()
            save(path, cal)
            temp.unlink()
        self.cal = read(path)
        self.check_surface_input(self.cal, "calibration")
        check(
            self.cal["study_sha256"] == fingerprint(self.info), "unrelated calibration"
        )
        for key in ("model", "side", "device", "checkpoint_sha256"):
            check(self.cal[key] == self.info[key], "calibration metadata mismatch")
        if self.args.distill:
            check(
                digest(self.root / "calibration.bin") == self.cal["teacher_sha256"],
                "changed teacher",
            )
        return self.cal

    def profile(self, layers):
        base = dict(
            self.info,
            schema=quant_replay.profile_schema(self.args.surface_input),
            status="candidate",
            layers=layers,
            backend=self.cal["backend"],
            calibration_sha256=fingerprint(self.cal),
        )

        if self.args.distill and any(
            v["weights"] != "bf16" or v["activations"] != "bf16"
            for v in layers.values()
        ):
            key = fingerprint(base)
            if key not in self.adapters:
                with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                    path = Path(tmp) / "base.json"
                    save(path, self.raw_profile(base))
                    student, _ = self.forward(
                        "calibration", "profile", Path(tmp) / "student.bin", path
                    )
                    self.adapters[key] = offline(
                        "distill", path, self.root / "calibration.bin", student.filename
                    )
                    del student
            base["output_adapter"] = self.adapters[key]
        return base

    @staticmethod
    def raw_profile(profile):
        # The offline driver already has the exact paired reference. Apply
        # protection here, and let the native stream pay for its own second pass.
        return dict(profile, reference_border=0, protect_phase=False)

    def reference(self, split):
        if split not in self.refs:
            path = self.root / (split + "-bf16.bin")
            metadata = self.root / (split + "-baseline.json")
            if metadata.exists() and path.exists():
                timing = read(metadata)
                self.check_surface_input(timing, "cached BF16 reference")
                check(digest(path) == timing["sha256"], "changed BF16 reference")
                shape = (
                    len(self.windows(split)),
                    self.maps,
                    self.side,
                    self.side,
                    self.side,
                )
                self.refs[split] = np.memmap(path, mode="r", dtype="=f4", shape=shape)
                return self.refs[split]
            check(
                not any((self.root / (split + "-scores")).glob("*.json")),
                "missing BF16 reference for cached scores",
            )
            ref, timing = self.forward(split, "bf16", path)
            timing["sha256"] = digest(path)
            self.refs[split] = ref
            save(self.root / (split + "-baseline.json"), timing)
        return self.refs[split]

    def reference_ms(self, split):
        self.reference(split)
        timing = read(self.root / (split + "-baseline.json"))
        times = timing["forward_ms"]
        check(
            len(times) == len(self.windows(split))
            and all(0 < t < math.inf for t in times),
            "invalid BF16 timings",
        )
        return forward_median(timing)

    def evaluate(self, layers, split="search"):
        profile = self.profile(layers)
        key = fingerprint(profile)
        directory = self.root / (split + "-scores")
        directory.mkdir(exist_ok=True)
        dest = directory / (key + ".json")
        ref = self.reference(split)
        baseline_sha256 = digest(self.root / (split + "-baseline.json"))
        if dest.exists():
            cached = read(dest)
            self.check_surface_input(cached, "cached score")
            check(
                cached["profile_sha256"] == key
                and cached.get("baseline_sha256") == baseline_sha256
                and [r["sha256"] for r in cached["windows"]]
                == [r["sha256"] for r in self.windows(split)],
                "corrupt score cache",
            )
            if cached.get("unsupported"):
                return cached
            return dict(cached, **aggregate(cached["windows"]))
        with tempfile.TemporaryDirectory(dir=self.root) as d:
            path = Path(d) / "candidate.json"
            save(path, self.raw_profile(profile))
            pred, timing = self.forward(split, "profile", Path(d) / "maps.bin", path)
            if self.dual:
                # Reuse the same corrected maps for geometry and reconstruction.
                del pred
                pred = np.memmap(
                    Path(d) / "maps.bin", mode="r+", dtype="=f4", shape=ref.shape
                )
                for x, y in zip(ref, pred, strict=True):
                    y[:] = protected_maps(
                        x, y, self.args.reference_border, self.args.protect_phase
                    )
                pred.flush()
            rows = offline(
                "evaluate",
                model=self.args.model,
                side=self.side,
                border=self.args.border,
                worker=str(self.worker),
                device=self.args.device,
                reference=str(ref.filename),
                candidate=str(pred.filename),
                limits=self.info["limits"],
            )
            for index, (item, x, y, row) in enumerate(
                zip(self.windows(split), ref, pred, rows, strict=True)
            ):
                if item["sha256"] in self.plans:
                    plan = dict(
                        self.plans[item["sha256"]],
                        overlap_power=self.args.overlap_power,
                    )
                    check(
                        digest(item["path"]) == item["sha256"],
                        "reconstruction CT changed",
                    )
                    result = quant_replay.score_maps(
                        self.args.coordinator,
                        plan,
                        Path(item["path"]),
                        x,
                        y,
                        Path(d) / str(index),
                    )
                    combine_reconstruction(row, result)
                row["sha256"] = item["sha256"]
            del pred
        timing["reference_pass_required"] = self.dual
        result = dict(
            aggregate(rows),
            **self.surface,
            timing=timing,
            profile_sha256=key,
            baseline_sha256=baseline_sha256,
        )
        if self.args.accelerate and timing["accelerated_calls"] != len(layers) * len(
            rows
        ):
            result.update(
                passed=False, penalty=max(2.0, result["penalty"]), unsupported=True
            )
        if self.args.accelerate and timing["forward_ms"]:
            result["latency_ms"] = forward_median(timing)
        save(dest, result)
        print(
            f"{split}: {len(layers)} layers, pass={result['passed']}, penalty={result['penalty']:.5g}",
            file=sys.stderr,
            flush=True,
        )
        return result

    def sensitivity(self):
        a = self.args
        history = search(
            self.cal,
            self.evaluate,
            sensitivity=True,
            budget=a.sensitivity_budget,
            objective=a.objective,
            formats=a.formats,
            native_only=a.accelerate,
        )["history"]
        save(self.root / "sensitivity.json", history)
        return history

    def optimize(self, history=None):
        a = self.args
        for probe in history or ():
            self.check_surface_input(probe["result"], "sensitivity history")

        def score_candidate(config):
            raw = self.evaluate(config)
            if self.dual and baseline_ms is not None:
                raw = dict(raw, latency_ms=raw["latency_ms"] + baseline_ms)
            if not a.adaptive:
                return raw
            policy = offline("fit-policy", rows=raw["windows"])
            evaluation = dict(raw, passed=acceptable(raw, policy, a.max_retry))
            retries = policy["calibration"]["fallback_fraction"]
            evaluation["retry_fraction"] = retries
            if baseline_ms is not None and not self.dual:
                evaluation["latency_ms"] = raw["latency_ms"] + retries * baseline_ms
            return evaluation

        reference_ms = (
            self.reference_ms("search")
            if a.accelerate or a.objective == "speed-quality"
            else None
        )
        baseline_ms = reference_ms if a.accelerate else None
        outcome = search(
            self.cal,
            score_candidate,
            objective=a.objective,
            baseline_ms=baseline_ms,
            reference_ms=reference_ms,
            native_only=a.accelerate,
            budget=a.budget,
            formats=a.formats,
            sensitivity_history=history,
        )
        layers = outcome["layers"]
        save(self.root / "search.json", outcome["history"])
        if a.objective == "speed-quality":
            save(
                self.root / "frontier.json",
                dict(outcome["frontier"], **self.surface),
            )
        # Keep the best rejected trial for diagnosis. Never promote it as a passing profile.
        feasible = bool(layers)
        if not feasible:
            check(
                "rejected" in outcome, "no supported quantized candidate was evaluated"
            )
            layers = outcome["rejected"]
        control = outcome["control"]
        if control and a.device == "cpu":
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                path = Path(tmp) / "control.json"
                save(path, self.raw_profile(self.profile(control)))
                test, _ = self.forward(
                    "search", "profile", Path(tmp) / "test.bin", path
                )
                if "search" not in self.refs:
                    self.reference("search")
                exact = all(
                    np.array_equal(x.view("u4"), y.view("u4"))
                    for x, y in zip(test, self.refs["search"], strict=True)
                )
                save(
                    self.root / "search-control.json",
                    {**self.surface, "bitwise_equal": exact, "layers": sorted(control)},
                )
                check(exact or a.legacy_qdq, "SmoothQuant identity control failed")
                del test
        score = self.evaluate(layers)
        policy = offline("fit-policy", rows=score["windows"]) if a.adaptive else None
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
        save(self.root / "selection.json", {"candidate_sha256": fingerprint(chosen)})
        save(self.root / "candidate.json", chosen)
        return chosen

    def validate(self):
        chosen = read(self.root / "candidate.json")
        check(
            read(self.root / "selection.json")["candidate_sha256"]
            == fingerprint(chosen),
            "changed candidate since optimization",
        )
        base = self.profile(chosen["layers"])
        check(
            chosen.keys()
            == base.keys()
            | {"objective", "adaptive", "max_retry", "search_passed", "search_score"},
            "unexpected candidate keys",
        )
        for key, value in base.items():
            check(chosen[key] == value, f"changed candidate {key}")
        search_score = self.evaluate(chosen["layers"])
        check(
            search_score["profile_sha256"] == chosen["search_score"],
            "candidate changed since search",
        )
        policy = chosen.get("adaptive")
        if policy is not None:
            check(
                policy == offline("fit-policy", rows=search_score["windows"]),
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
        audit = (
            offline("audit", policy=policy, rows=score["windows"]) if policy else None
        )
        ok = (
            chosen["search_passed"]
            and acceptable(search_score, policy, chosen["max_retry"])
            and acceptable(score, policy, chosen["max_retry"])
        )
        speed = {}
        if chosen["objective"] == "speed-quality":
            baseline = self.reference_ms("validation")
            retry = audit["fallback_fraction"] if audit else 0
            speed = offline(
                "model",
                inventory=self.cal["layers"],
                layers=chosen["layers"],
                reference_ms=baseline,
                retry=retry,
            )
            if self.args.accelerate and not score.get("unsupported"):
                speed["estimated_retry_fraction"] = retry
                speed["measured_speedup"] = baseline / (
                    score["latency_ms"] + retry * baseline
                )
                ok = ok and speed["measured_speedup"] > 1
            else:
                ok = ok and speed["modeled_speedup"] > 1
        status = "validated" if ok else "rejected"
        report = dict(
            score,
            raw_passed=score["passed"],
            speed=speed,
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
    audit = offline("audit", policy=policy, rows=score["windows"])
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
    p.add_argument(
        "--surface-input",
        choices=("scaled", "raw"),
        default="scaled",
        help="Winding V2 CT scale for BF16, calibration and all candidates (default: scaled)",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--objective",
        choices=(
            "quality",
            "memory",
            "balanced",
            "throughput",
            "experimental",
            "speed-quality",
        ),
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
    p.add_argument(
        "--legacy-qdq", action="store_true", help="Reproduce BF16 upload after CPU Q/DQ"
    )
    p.add_argument(
        "--reference-border",
        type=int,
        default=0,
        help="Winding reference rim, requires a second forward",
    )
    p.add_argument(
        "--protect-phase",
        action="store_true",
        help="Use BF16 phase, requires a second forward",
    )
    p.add_argument("--overlap-power", type=int, choices=(1, 2), default=1)
    p.add_argument(
        "--distill",
        action="store_true",
        help="Fit an int8 low-rank adapter on Winding calibration only",
    )
    p.add_argument("--coordinator", type=Path)
    p.add_argument(
        "--reconstruction-plan",
        type=Path,
        help="JSON mapping crop SHA256 to native Winding recipe and tile_sign",
    )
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
