"""Propose native operand pairs using synchronized BF16 layer measurements."""

import math

TARGETS = (1.25, 1.5, 1.8)


def saved_ms(info: dict, fmt: str) -> float:
    """Ideal compute savings, accounting for the current packed GEMM tile."""
    shape = info["shape"]
    m, channels = shape[:2]
    k = math.prod(shape[1:])
    if len(shape) not in (2, 5) or m % 8 or m * k != info["params"]:
        return 0.0
    if fmt == "fp8" and k % 16:
        return 0.0
    if fmt == "nvfp4" and (k % 32 or k != channels):
        return 0.0
    rows, remainder = divmod(info["macs"], info["params"])
    if remainder or not rows:
        raise ValueError("invalid output row count")
    tile = min(8192, math.ceil(rows / 128) * 128)
    padded = math.ceil(rows / tile) * tile
    ratio = {"fp8": 2, "nvfp4": 4}[fmt]
    return info["cost_ms"] * max(0.0, 1 - padded / (ratio * rows))


def options(inventory: dict, formats: list[str]) -> list[tuple[str, str, float]]:
    choices = []
    for name, info in inventory.items():
        if not 0 < info.get("cost_ms", 0) < math.inf:
            raise ValueError(f"missing or invalid BF16 timing for {name}")
        for fmt in formats:
            gain = saved_ms(info, fmt)
            if gain > 0:
                choices.append((name, fmt, gain))
    return sorted(choices, key=lambda x: (-x[2], x[0], x[1]))


def model(inventory: dict, layers: dict, reference_ms: float, retry: float) -> dict:
    # Per-layer synchronization can inflate the summed times. Bound the
    # fraction by one while retaining all unprofiled work in the denominator.
    total = max(reference_ms, sum(i["cost_ms"] for i in inventory.values()))
    gain = sum(saved_ms(inventory[n], cfg["weights"]) for n, cfg in layers.items())
    return {
        "reference_ms": reference_ms,
        "modeled_fraction_saved": gain / total,
        "modeled_speedup": 1 / (1 - gain / total + retry),
    }


def proposals(choices, total, history, probes, smooth):
    """Alternate high-coverage plans, isolated tests, and measured joint moves."""

    def rule(fmt):
        return {"weights": fmt, "activations": fmt}

    # Prefer FP8 for the initial sweep. Also try the faster mixed-format plan.
    plans = []
    for group in ([c for c in choices if c[1] == "fp8"], choices):
        if not group:
            continue
        prefix, gain = {}, 0.0
        targets = iter(TARGETS)
        target = next(targets)
        for name, fmt, benefit in group:
            if name in prefix:
                continue
            prefix[name] = rule(fmt)
            gain += benefit
            if gain / total >= 1 - 1 / target:
                plans.append(dict(prefix))
                while gain / total >= 1 - 1 / target:
                    target = next(targets, math.inf)
        plans.append(prefix)

    def ranked():
        # External scores can suggest proposals but cannot establish acceptance.
        gains = {(n, f): g for n, f, g in choices}
        scores = {}
        for row in [*probes, *history]:
            if len(row["layers"]) != 1:
                continue
            name, cfg = next(iter(row["layers"].items()))
            gain = gains.get((name, cfg["weights"]))
            if not gain or cfg["weights"] != cfg["activations"]:
                continue
            if cfg.keys() - {"weights", "activations", "smoothquant_alpha"}:
                continue
            result = row["result"]
            key = (result["passed"], gain / (0.01 + result["penalty"]))
            if name not in scores or key > scores[name][0]:
                scores[name] = (key, cfg)
        return sorted(scores.items(), key=lambda x: x[1][0], reverse=True)

    # Re-test promising layers together. Preserve BF16 for failed probes.
    passing = {n: c for n, ((ok, _), c) in ranked() if ok}
    if passing:
        name = next(iter(passing))
        yield "recheck", {name: passing[name]}
    for layers in plans:
        yield "coverage", layers
    while len(passing) > 1:
        yield "joint", passing
        passing = dict(list(passing.items())[: len(passing) // 2])
    for index, (name, fmt, _) in enumerate(choices, 1):
        yield "isolated", {name: rule(fmt)}
        if index % 3 == 0 or index == len(choices):
            order = ranked()
            if smooth and order:
                n, (_, cfg) = order[0]
                yield "smooth", {n: dict(cfg, **smooth)}
            order = ranked()
            joint = {n: c for n, ((ok, _), c) in order if ok}
            while joint:
                yield "joint", joint
                joint = dict(list(joint.items())[: len(joint) // 2])
            # Keep expensive untested layers in play after removing failures.
            failed = {n for n, ((ok, _), _) in order if not ok}
            if failed:
                yield "pruned", {n: c for n, c in plans[0].items() if n not in failed}
            if smooth:
                yield "smooth", {name: dict(rule(fmt), **smooth)}


def frontier(trials: list[dict]) -> dict:
    """Report non-dominated trials, including rejected points for diagnosis."""
    points = []
    for i, row in enumerate(trials):
        cost, result = row["cost"], row["result"]
        if result.get("unsupported"):
            continue
        points.append(
            {
                "trial": i,
                "layers": len(row["layers"]),
                "speedup": cost.get("measured_speedup", cost["modeled_speedup"]),
                "penalty": result["penalty"],
                "passed": result["passed"],
            }
        )
    best = []
    for p in sorted(points, key=lambda p: (-p["speedup"], p["penalty"])):
        if not best or p["penalty"] < best[-1]["penalty"]:
            best.append(p)
    source = "modeled"
    if any("measured_speedup" in r["cost"] for r in trials):
        source = "packed"
        if any(r["result"].get("retry_fraction") for r in trials):
            source = "packed_with_estimated_retries"
    return {
        "speed_source": source,
        "frontier": best,
        "lowest_error_at_speed": {
            str(t): min(
                (p for p in points if p["speedup"] >= t),
                key=lambda p: p["penalty"],
                default=None,
            )
            for t in TARGETS
        },
    }
