"""Budgeted post-training search. Callers provide native geometry measurements.

Every budget unit buys one full candidate evaluation. A profile must pass the
joint check before selection, even when all its layers passed individually.
Unlisted layers keep the native reference precision. Nominal bit savings refer
only to the eligible operations. The speed-quality objective uses a separate
full-forward reference and accounts for packed GEMM row padding.
"""

import json
import math
from collections.abc import Callable, Iterable
from typing import Any

if __package__:
    from . import quant_cost
else:
    import quant_cost

LayerMap = dict[str, dict[str, Any]]
Evaluator = Callable[[LayerMap], dict[str, Any]]
BITS = {"bf16": 16, "fp8": 8, "nvfp4": 4.5}  # One scale byte per 16 FP4 values.
MIN_CLIP = 2.0**-126  # Smallest normal float32 accepted by the native profile reader.
ALPHAS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
OBJECTIVES = (
    "balanced",
    "memory",
    "throughput",
    "quality",
    "experimental",
    "reference",
    "speed-quality",
)


def _formats(formats: str | Iterable[str], native_only: bool) -> list[tuple[str, str]]:
    names = formats.split(",") if isinstance(formats, str) else formats
    allowed = {item.strip().lower() for item in names}
    if allowed - BITS.keys() or not allowed.intersection(("fp8", "nvfp4")):
        raise ValueError("select fp8, nvfp4 or both")
    # Prefer testing native pairs before asymmetric emulation.
    pairs = [(f, f) for f in ("fp8", "nvfp4") if f in allowed]
    if native_only:
        return pairs
    if len(pairs) == 2:
        pairs.append(("nvfp4", "fp8"))
    return pairs + [(w, "bf16") for w, a in pairs if w == a]


def _factor_grid(alphas, clips):
    alphas, clips = tuple(alphas), tuple(clips)
    if not all(0 <= a <= 1 for a in alphas) or not all(
        MIN_CLIP <= c <= 1 for c in clips
    ):
        raise ValueError(
            "alpha outside [0,1] or clip outside positive normal float32 range up to 1"
        )
    # Test the unmodified format first. Vary one axis at a time before combining.
    yield {}
    for alpha in sorted(set(alphas), key=lambda x: (abs(x - 0.5), x)):
        yield {"smoothquant_alpha": alpha}
    for clip in sorted(set(clips) - {1}, reverse=True):
        yield {"activation_clip": clip}
        yield {"weight_clip": clip}
        yield {"activation_clip": clip, "weight_clip": clip}
        for alpha in alphas:
            yield {
                "smoothquant_alpha": alpha,
                "activation_clip": clip,
                "weight_clip": clip,
            }


def _fit_clips(layer: dict) -> dict[str, float]:
    """Propose FP8 clipping ratios using the input magnitude histogram.

    Native bin indices are absolute IEEE float bits shifted right by 19.
    Score bin midpoints in E4M3 with saturation. A joint model evaluation
    decides whether to retain the approximation on the search split.
    """
    hist = layer.get("input_histogram", [])
    if not hist:
        return {}
    if len(hist) > 4080 or any(not isinstance(n, int) or n < 0 for n in hist):
        raise ValueError("invalid magnitude histogram")
    peak = max(layer["input_max"])
    if not peak or not sum(hist):
        return {}
    total, cumulative = sum(hist), 0
    proposals = {}
    bins = []
    for i, n in enumerate(hist):
        if not n:
            continue
        exp, mantissa = divmod(i, 16)
        unit = math.ldexp(1.0, max(1, exp) - 131) / peak
        lower = (mantissa + (16 if exp else 0)) * unit
        bins.append((min(1.0, lower + unit / 2) if i else 0.0, n))
        cumulative += n
        for key, fraction in (("p999", 0.999), ("p9999", 0.9999)):
            if key not in proposals and cumulative >= total * fraction:
                # A zero percentile cannot define a positive clipping scale.
                proposals[key] = min(1.0, lower + unit) if i else 1.0

    def error(clip):
        scale = clip / 448
        residual = 0.0
        for x, count in bins:
            u = min(x / scale, 448.0)
            step = math.ldexp(1.0, max(-9, math.frexp(u)[1] - 4)) if u else 1.0
            residual += count * (x - scale * step * round(u / step)) ** 2
        return residual

    proposals["mse"] = min((1 - i / 64 for i in range(33)), key=error)
    return proposals


def _valid(info: dict, config: dict) -> bool:
    channels = info["shape"][1]
    retained = config.get("protected_channels", [])
    if retained and (
        len(retained) >= channels
        or any(type(i) is not int or not 0 <= i < channels for i in retained)
        or len(set(retained)) != len(retained)
    ):
        return False
    if "nvfp4" in (config["weights"], config["activations"]) and channels % 16:
        return False
    return not (config["activations"] == "bf16" and "activation_clip" in config)


def expand(calibration: dict, layers: LayerMap) -> LayerMap:
    """Restore calibrated input magnitudes omitted from a compact history row."""
    full = {}
    for name, config in layers.items():
        item = dict(config)
        if "smoothquant_alpha" in item:
            item["input_max"] = list(calibration["layers"][name]["input_max"])
        full[name] = item
    return full


def smoothing_control(layers: LayerMap) -> LayerMap:
    """Isolate diagonal rescaling on the reference operands for a matched replay."""
    return {
        name: {
            "weights": "bf16",
            "activations": "bf16",
            **{
                k: cfg[k]
                for k in (
                    "smoothquant_alpha",
                    "smoothquant_pow2",
                    "input_max",
                    "protected_channels",
                )
                if k in cfg
            },
        }
        for name, cfg in layers.items()
        if "smoothquant_alpha" in cfg
    }


def _protect(inventory: dict, layers: LayerMap, divisor: int) -> LayerMap:
    """Rank channels by a conservative bound on each input times a filter tap.

    Only calibration data informs the ranking. Search measurements decide
    whether retaining these channels in reference precision helps geometry.
    """
    result = {}
    for name, cfg in layers.items():
        info = inventory[name]
        result[name] = cfg
        if "weight_max" not in info:
            continue
        scores = [
            x * w for x, w in zip(info["input_max"], info["weight_max"], strict=True)
        ]
        active = [i for i, score in enumerate(scores) if score > 0]
        count = min(len(active) - 1, math.ceil(len(scores) / divisor))
        if count > 0:
            indices = sorted(active, key=scores.__getitem__, reverse=True)[:count]
            result[name] = dict(cfg, protected_channels=sorted(indices))
    return result if result != layers else {}


def _check(calibration, budget, objective):
    if objective not in OBJECTIVES:
        raise ValueError("unknown objective")
    if budget is not None and (not isinstance(budget, int) or budget < 0):
        raise ValueError("budget must be a nonnegative integer")
    if calibration["model"] not in ("qual", "winding") or not calibration["layers"]:
        raise ValueError("invalid calibration")
    inventory = calibration["layers"]
    if calibration["model"] == "winding":
        # Keep the phase and orientation heads outside every proposal, even
        # if a future calibration includes additional output projections.
        inventory = {
            n: data
            for n, data in inventory.items()
            if (
                n.startswith("backbone.blocks.")
                and n.endswith((".attn.qkv", ".mlp.fc1", ".mlp.fc2"))
            )
            or (
                objective == "speed-quality"
                and (
                    (n.startswith("backbone.blocks.") and n.endswith(".attn.proj"))
                    or (
                        n.startswith("backbone.down_projection.")
                        and n.endswith((".conv", ".final_proj"))
                    )
                    or (
                        n.startswith("decoder.")
                        and n.endswith((".0", ".first", ".second", ".skip"))
                    )
                )
            )
        }
        if not inventory:
            raise ValueError("no eligible winding backbone layers")
    for name, layer in inventory.items():
        if not all(0 < layer[k] < math.inf for k in ("params", "macs")):
            raise ValueError(f"invalid cost for {name}")
        if (
            not layer["input_max"]
            or len(layer["input_max"]) != layer["shape"][1]
            or not all(0 <= x < math.inf for x in layer["input_max"])
        ):
            raise ValueError(f"invalid input maxima for {name}")
        if "weight_max" in layer and (
            len(layer["weight_max"]) != layer["shape"][1]
            or not all(0 <= x < math.inf for x in layer["weight_max"])
        ):
            raise ValueError(f"invalid weight maxima for {name}")
    return inventory


def _cost(inventory: dict, layers: LayerMap) -> dict:
    bits, work, selected, protected = 0.0, 0.0, 0, 0
    for name, config in layers.items():
        w, a = BITS[config["weights"]], BITS[config["activations"]]
        channels = inventory[name]["shape"][1]
        retained = len(config.get("protected_channels", ()))
        fraction = 1 - retained / channels
        protected += inventory[name]["params"] // channels * retained
        bits += inventory[name]["params"] * fraction * (16 - w)
        selected += inventory[name]["params"]
        # A narrower weight alone cannot accelerate a BF16 multiply.
        work += inventory[name]["macs"] * fraction * (1 - max(w, a) / 16)
    return {
        "selected_params": selected,
        "protected_params": protected,
        "weight_saving_fraction": bits
        / (16 * sum(x["params"] for x in inventory.values())),
        "mac_proxy_saving_fraction": work / sum(x["macs"] for x in inventory.values()),
    }


def _rank(row: dict, objective: str, baseline_ms: float | None) -> tuple:
    result, cost = row["result"], row["cost"]
    memory = cost["weight_saving_fraction"]
    work = cost["mac_proxy_saving_fraction"]
    if objective == "speed-quality":
        work = 1 - 1 / cost["modeled_speedup"]
    if baseline_ms is not None:
        latency = result["latency_ms"]
        if not 0 < latency < math.inf:
            raise ValueError("invalid latency measurement")
        work = 1 - latency / baseline_ms
    if objective == "quality":
        return -result["penalty"], memory, work
    if objective == "memory":
        return memory, -result["penalty"], work
    if objective in ("throughput", "speed-quality"):
        return work, -result["penalty"], memory
    return (memory + work) / 2, -result["penalty"], work


def _trial(calibration, inventory, evaluate, phase, candidate):
    result = evaluate(expand(calibration, candidate))
    if type(result["passed"]) is not bool or not 0 <= result["penalty"] < math.inf:
        raise ValueError("invalid evaluation verdict or penalty")
    return {
        "phase": phase,
        "layers": candidate,
        "cost": _cost(inventory, candidate),
        "result": result,
    }


def _probes(inventory, pairs, grid):
    names = sorted(inventory, key=lambda n: (-inventory[n]["macs"], n))
    fc2 = sorted(
        (
            n
            for n in names
            if n.startswith("backbone.blocks.") and n.endswith(".mlp.fc2")
        ),
        key=lambda n: int(n.split(".")[2]),
        reverse=True,
    )[:2]
    names = fc2 + [n for n in names if n not in fc2]
    for factors in grid:
        for w, a in pairs:
            cfg = dict(weights=w, activations=a, **factors)
            for name in names:
                if _valid(inventory[name], cfg):
                    yield {name: cfg}


def sensitivity(
    calibration: dict,
    evaluate: Evaluator,
    *,
    budget: int | None = None,
    formats=("fp8", "nvfp4"),
    alphas=(),
    clips=(1.0,),
    native_only: bool = False,
    objective: str = "balanced",
) -> list[dict]:
    """Probe layers by expected time saved or the original FC2 and MAC order."""
    inventory = _check(calibration, budget, objective)
    if objective == "speed-quality":
        formats = [w for w, _ in _formats(formats, True)]
        choices = quant_cost.options(inventory, formats)
        return [
            _trial(
                calibration,
                inventory,
                evaluate,
                "sensitivity",
                {n: {"weights": f, "activations": f}},
            )
            for n, f, _ in choices[:budget]
        ]
    grid = list(_factor_grid(alphas, clips))
    rows = []
    for candidate in _probes(inventory, _formats(formats, native_only), grid):
        if budget is not None and len(rows) >= budget:
            break
        rows.append(_trial(calibration, inventory, evaluate, "sensitivity", candidate))
    return rows


def _seeds(model, names):
    if model == "qual":
        for first in (4, 6, 3):
            yield [
                n
                for n in names
                if n.startswith("encoder.stages.") and int(n.split(".")[2]) >= first
            ]
    else:
        fc2 = [
            n
            for n in names
            if n.startswith("backbone.blocks.") and n.endswith(".mlp.fc2")
        ]
        yield sorted(fc2, key=lambda n: int(n.split(".")[2]))[-2:]
        yield [n for n in names if ".mlp." in n]
    yield list(names)


def _priorities(rows, inventory, pairs, objective, native_only):
    # External probes inform ordering only. Recheck their suggestions on this run.
    options = {}
    for row in rows:
        if len(row["layers"]) != 1:
            continue
        name, cfg = next(iter(row["layers"].items()))
        if name not in inventory or (cfg["weights"], cfg["activations"]) not in pairs:
            continue
        if native_only and (
            cfg.get("activation_scale", "tensor") != "tensor"
            or cfg.get("protected_channels")
        ):
            continue
        if not _valid(inventory[name], cfg):
            continue
        result = row["result"]
        cost = _cost(inventory, {name: cfg})
        benefit = cost["weight_saving_fraction"]
        if objective == "throughput":
            benefit = cost["mac_proxy_saving_fraction"]
        elif objective != "memory":
            benefit += cost["mac_proxy_saving_fraction"]
        key = (result["passed"], benefit / (0.01 + result["penalty"]))
        if name not in options or key > options[name][0]:
            options[name] = (key, cfg)
    ranked = sorted(options, key=lambda n: options[n][0], reverse=True)
    return {n: options[n][1] for n in ranked if options[n][0][0]}


def optimize(
    calibration: dict,
    evaluate: Evaluator,
    *,
    objective: str = "balanced",
    budget: int = 32,
    formats=("fp8", "nvfp4"),
    alphas=ALPHAS,
    clips=(1.0, 0.995, 0.975),
    sensitivity_history: list[dict] | None = None,
    baseline_ms: float | None = None,
    reference_ms: float | None = None,
    native_only: bool = False,
) -> tuple[LayerMap, list[dict]]:
    """Select a jointly measured profile or return {} for reference precision.

    Provide baseline_ms only for kernel timing studies with latency_ms in each
    result. For speed-quality, provide reference_ms from a separate BF16
    forward even in emulation mode. Other objectives default to nominal bit costs. Sensitivity rows from a
    previous sweep are hints only. History omits repeated input_max vectors.
    """
    inventory = _check(calibration, budget, objective)
    if budget is None:
        raise ValueError("optimization needs a finite budget")
    if baseline_ms is not None and not 0 < baseline_ms < math.inf:
        raise ValueError("invalid reference latency")
    if objective == "reference" or not budget:
        return {}, []
    pairs = _formats(formats, native_only)
    grid = list(_factor_grid(alphas, clips))
    history, seen = [], set()
    best, best_rank = {}, None

    def test(phase: str, candidate: LayerMap):
        nonlocal best, best_rank
        if not candidate or len(history) >= budget:
            return
        key = json.dumps(candidate, sort_keys=True)
        if key in seen:
            return
        seen.add(key)
        row = _trial(calibration, inventory, evaluate, phase, candidate)
        if objective == "speed-quality":
            result = row["result"]
            row["cost"].update(
                quant_cost.model(
                    inventory, candidate, reference_ms, result.get("retry_fraction", 0)
                )
            )
            if baseline_ms is not None and not result.get("unsupported"):
                latency = result["latency_ms"]
                if not 0 < latency < math.inf:
                    raise ValueError("invalid latency measurement")
                row["cost"]["measured_speedup"] = baseline_ms / latency
        history.append(row)
        if row["result"]["passed"]:
            rank = _rank(row, objective, baseline_ms)
            if (
                objective in ("throughput", "balanced", "speed-quality")
                and rank[0] <= 0
            ):
                return
            if best_rank is None or rank > best_rank:
                best, best_rank = candidate, rank

    if objective == "speed-quality":
        if reference_ms is None or not 0 < reference_ms < math.inf:
            raise ValueError("speed-quality requires a full BF16 forward time")
        choices = quant_cost.options(inventory, [w for w, a in pairs if w == a])
        total = max(reference_ms, sum(i["cost_ms"] for i in inventory.values()))
        smooth = next((g for g in grid if "smoothquant_alpha" in g), {})
        for phase, candidate in quant_cost.proposals(
            choices, total, history, sensitivity_history or [], smooth
        ):
            test(phase, candidate)
            if len(history) >= budget:
                break
        return expand(calibration, best), history

    def plan(names, pair, factors):
        cfg = dict(weights=pair[0], activations=pair[1], **factors)
        return {n: cfg for n in names if _valid(inventory[n], cfg)}

    groups = [g for g in _seeds(calibration["model"], sorted(inventory)) if g]
    preferred = groups[0]
    test("seed", plan(preferred, pairs[0], {}))
    if len(groups) > 1:
        test("seed", plan(groups[1], pairs[0], {}))
    if len(grid) > 1:
        test("calibrated", plan(preferred, pairs[0], grid[1]))
    # Probe small, late subsets before expanding to the full backbone.
    # Test scale rounding independently of channel protection.
    smooth = next((g for g in grid if "smoothquant_alpha" in g), {})
    if calibration["model"] == "winding":
        target = preferred[-1:]
        for name in reversed(preferred[-2:]):
            test("isolated", plan([name], pairs[0], smooth))
    else:
        target = groups[min(1, len(groups) - 1)]
    calibrated = plan(target, pairs[0], smooth)
    if not native_only:
        test("protected", _protect(inventory, calibrated, 64))
    if calibration["model"] == "qual":
        test("isolated", plan(target[-1:], pairs[0], {}))
    if len(groups) > 3:
        test("seed", plan(groups[2], pairs[0], {}))
    elif len(pairs) > 1:
        test("seed", plan(groups[min(1, len(groups) - 1)], pairs[1], {}))

    if smooth:
        test("calibrated", calibrated)
        test("pow2", plan(target, pairs[0], dict(smooth, smoothquant_pow2=True)))
    if not native_only:
        test("protected", _protect(inventory, calibrated, 16))
    if calibration["model"] == "winding":
        test("isolated", plan(target, pairs[0], {}))

    probes = sensitivity_history or []
    if not probes:
        stop = len(history) + (budget - len(history)) // 3
        for candidate in _probes(inventory, pairs, [{}]):
            if len(history) >= stop:
                break
            test("sensitivity", candidate)

    if len(history) < budget and ("fp8", "fp8") in pairs and clips:
        fitted = {n: _fit_clips(info) for n, info in inventory.items()}
        for stage in ("mse", "p999", "p9999"):
            plan_fp8 = plan(preferred, ("fp8", "fp8"), {})
            for name in preferred:
                ratio = fitted[name].get(stage, 1.0)
                if MIN_CLIP <= ratio < 1:
                    plan_fp8[name] = {**plan_fp8[name], "activation_clip": ratio}
            test(stage, plan_fp8)

    ranked = _priorities([*probes, *history], inventory, pairs, objective, native_only)
    # Drop lower utility layers first when their joint error breaches a limit.
    size = len(ranked)
    while size and len(history) < budget:
        subset = dict(list(ranked.items())[:size])
        test("joint", subset)
        test("joint", {**best, **subset})
        size //= 2

    # Alternate group calibration with single-layer moves at the current best.
    names = list(ranked) + sorted(
        inventory.keys() - ranked.keys(), key=lambda n: (-inventory[n]["macs"], n)
    )
    for i in range(max(len(grid), len(names))):
        if len(history) >= budget:
            break
        if i < len(grid):
            factors = grid[i]
            test("calibrated", plan(preferred, pairs[0], factors))
            test("calibrated", plan(groups[-1], pairs[0], factors))
        if i < len(names):
            name = names[i]
            for pair in pairs:
                if len(history) >= budget:
                    break
                move = plan([name], pair, {})
                if move:
                    test("local", {**best, **move})
            if (
                not native_only
                and calibration["model"] == "winding"
                and ("fp8", "fp8") in pairs
            ):
                move = plan([name], ("fp8", "fp8"), {"activation_scale": "token"})
                test("token", {**best, **move})
    return expand(calibration, best), history
