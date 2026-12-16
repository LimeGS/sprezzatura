"""Calibrate an unquantized Fiber9Q and search on a separate set of windows.

The callback must score every search window and overlap. A winning profile
is only a hypothesis for validation. No search result authorizes deployment.
"""

import math
import statistics
import time
from collections.abc import Callable, Iterable, Mapping

import numpy as np
import quant_cost
import quant_search
import torch


def _median_ms(samples, label: str) -> float:
    values = list(samples) if isinstance(samples, Iterable) else [samples]
    if not values or any(
        type(v) not in (float, int) or not 0 < v < math.inf for v in values
    ):
        raise ValueError(f"invalid {label}")
    return float(statistics.median(values))


def _time(operation: Callable, device: torch.device, repeats: int = 1):
    samples = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        result = operation()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return result, _median_ms(samples, "torch timing")


def _outliers(peaks: list, ratio: float) -> list[int]:
    live = [v for v in peaks if v]
    limit = ratio * statistics.median(live) if live else 0.0
    return [i for i, v in enumerate(peaks) if v > limit]


def _observe(info: dict, x: torch.Tensor) -> None:
    # Bound host copies even for a large 3D volume. Use the same histogram
    # index as engine/src/nn/quant/calibration.hpp, independent of layout.
    maxima = info["input_max"]
    block = max(1, 2**21 // math.prod(x.shape[-3:]))
    for sample in x:
        for start in range(0, len(sample), block):
            a = sample[start : start + block].float().abs().contiguous().cpu().numpy()
            peak = a.reshape(len(a), -1).max(axis=1)
            if not np.isfinite(peak).all():
                raise ValueError("nonfinite calibration activation")
            section = slice(start, start + len(a))
            maxima[section] = np.maximum(maxima[section], peak)
            info["sum_sq"] += float(
                np.einsum("i,i", a.ravel(), a.ravel(), dtype=np.float64)
            )
            bins = a.view(np.uint32).ravel() >> 19
            info["hist"] += np.bincount(bins, minlength=4080)


def _layer(module, x, y, requested):
    w = module.weight.detach().float()
    if module.groups != 1 or not torch.isfinite(w).all():
        raise ValueError("expected finite, dense convolution weights")
    m, c = w.shape[:2]
    k = w.numel() // m
    eligible = []
    if m % 8 == 0:
        if k % 16 == 0 and "fp8" in requested:
            eligible.append("fp8")
        if (
            "nvfp4" in requested
            and k == c
            and k % 32 == 0
            and module.stride == (1, 1, 1)
            and module.padding == (0, 0, 0)
        ):
            eligible.append("nvfp4")
    return {
        "eligible": eligible,
        "shape": list(w.shape),
        "params": w.numel(),
        "macs": y.numel() * k,
        "elements": x.numel(),
        "input_max": np.zeros(c),
        "weight_max": w.abs().amax(dim=(0, 2, 3, 4)).tolist(),
        "sum_sq": 0.0,
        "hist": np.zeros(4080, dtype=np.int64),
        "samples": [],
    }


@torch.inference_mode()
def calibrate(
    model: torch.nn.Module,
    batches: Iterable,
    native_ms: Mapping | None = None,
    *,
    outlier_ratio: float = 16.0,
) -> dict:
    """Collect synchronized BF16 layer and full-forward wall times.

    Each window has one vote. For matched native layer measurements supply
    a complete mapping, including protected affines, from id to ms or ms list.
    Native and Torch layer measurements are never summed together.
    """
    if not 1 < outlier_ratio < math.inf:
        raise ValueError("invalid outlier ratio")
    device = next(model.parameters()).device
    eligible = model.eligible()
    layers, times, shape = {}, [], []
    training = model.training
    model.eval()
    try:
        for batch in batches:
            if isinstance(batch, Mapping):
                if batch.get("window", {}).get("split") != "calibration":
                    raise ValueError("expected calibration split")
                batch = batch["ct"]
            x = batch.to(device)
            if times and list(x.shape) != shape:
                raise ValueError("inconsistent calibration shape")
            shape = list(x.shape)
            if x.ndim != 5 or min(shape) <= 0 or not torch.isfinite(x).all():
                raise ValueError("expected nonempty finite NCDHW input")
            visited = set()

            def observe(name, inp, operation, visited=visited):
                if name in visited:
                    raise ValueError(f"duplicate affine id {name}")
                visited.add(name)
                y, ms = _time(operation, device, 1 if times else 3)
                if name not in layers:
                    layers[name] = _layer(
                        model.affines[name], inp, y, eligible.get(name, ())
                    )
                info = layers[name]
                info["samples"].append(ms)
                _observe(info, inp)
                return y

            if not times:
                model(x)  # First-use allocation and kernel setup outside measurements.
            logits, wall = _time(lambda x=x: model(x), device)
            del logits
            output = model(x, observe=observe)
            if not torch.isfinite(output).all():
                raise ValueError("nonfinite calibration output")
            if visited != set(model.affines):
                raise ValueError("missing or unexpected affine observations")
            del output
            times.append(wall)
    finally:
        model.train(training)
    if not times:
        raise ValueError("empty calibration split")
    if native_ms is not None and set(native_ms) != set(layers):
        raise ValueError("native timing keys must cover all affines")
    for name, info in layers.items():
        info["torch_ms"] = _median_ms(info.pop("samples"), "torch timing")
        info["cost_ms"] = (
            _median_ms(native_ms[name], "native timing")
            if native_ms is not None
            else info["torch_ms"]
        )
        info["calls"] = len(times)
        info["input_max"] = info["input_max"].tolist()
        info["input_histogram"] = np.trim_zeros(info.pop("hist"), "b").tolist()
        info["max_abs"] = max(info["input_max"])
        info["rms"] = math.sqrt(info.pop("sum_sq") / (info["elements"] * len(times)))
        info["outliers"] = {
            "activation": _outliers(info["input_max"], outlier_ratio),
            "weight": _outliers(info["weight_max"], outlier_ratio),
        }
        info["clip_proposals"] = quant_search._fit_clips(info)
    return {
        "layers": layers,
        "windows": len(times),
        "shape": shape,
        "outlier_ratio": outlier_ratio,
        "reference_ms": _median_ms(times, "reference timing"),
        "reference_source": f"torch-{device.type}",
        "cost_source": "native" if native_ms is not None else f"torch-{device.type}",
    }


def _balanced(info: dict, rule: dict, ratio: float) -> bool:
    # Split channels cannot use the packed path. Protect the whole layer
    # unless the actual SmoothQuant diagonal brings both operands in range.
    if not any(info["outliers"].values()) and "smoothquant_alpha" not in rule:
        return True
    if "smoothquant_alpha" not in rule:
        return False
    alpha = rule["smoothquant_alpha"]
    acts, weights = [], []
    for a, w in zip(info["input_max"], info["weight_max"], strict=True):
        scale = a**alpha / w ** (1 - alpha) if a and w else 1.0
        scale = min(4096.0, max(1 / 4096, scale))
        if rule.get("smoothquant_pow2"):
            v = math.log2(scale)
            scale = 2 ** math.copysign(math.floor(abs(v) + 0.5), v)
        acts.append(a / scale)
        weights.append(w * scale)
    return not (_outliers(acts, ratio) or _outliers(weights, ratio))


def _packed(info: dict, fmt: str, bandwidth_gbps: float, launch_us: float) -> dict:
    """First-order ranking model. No GPU performance claim.

    Charge full peak reduction, lowered reads, packed writes/reads and the
    BF16 GEMM output round trip. This ignores caching and overlap. The C++
    engine uses one dynamic scale per input and one pack/GEMM/scatter per tile.
    """
    m = info["shape"][0]
    k = info["params"] // m
    rows = info["macs"] // info["params"]
    tile = min(8192, math.ceil(rows / 128) * 128)
    tiles = math.ceil(rows / tile)
    four = fmt == "nvfp4"

    def packed_bytes(n):
        if not four:
            return n * k
        return n * k // 2 + math.ceil(n / 128) * 128 * math.ceil(k / 64) * 4

    traffic = 2 * (
        info["elements"] + rows * k + tiles * (packed_bytes(tile) + 2 * tile * m)
    )
    launches = 2 + int(four) + 3 * tiles - 1
    extra = traffic / (bandwidth_gbps * 1e6) + launches * launch_us * 1e-3
    return {
        "saved_ms": quant_cost.saved_ms(info, fmt) - extra,
        "overhead_ms": extra,
        "weight_bytes": packed_bytes(m) + 4 * m,
        "scratch_bytes": (8 << 20) + packed_bytes(tile) + tile * m * 2 + 4,
        "padded_rows": tile * tiles - rows,
    }


def _variants(info, fmt, alphas, clips, require_smooth, ratio):
    pair = {"weights": fmt, "activations": fmt}
    bases = [] if require_smooth else [pair]
    bases += [dict(pair, smoothquant_alpha=a) for a in alphas]
    bases += [dict(pair, smoothquant_alpha=a, smoothquant_pow2=True) for a in alphas]
    bases = [p for p in bases if _balanced(info, p, ratio)]
    if not bases:
        return []
    # The histogram approximates E4M3, not the NVFP4 block quantizer.
    fitted = info["clip_proposals"].values() if fmt == "fp8" else ()
    activation = [c for c in dict.fromkeys([*fitted, *clips]) if c < 1]
    variants = []
    for base in bases:
        variants.append(base)
        for i in range(max(len(clips), len(activation))):
            if i < len(activation):
                variants.append(dict(base, activation_clip=activation[i]))
            if i < len(clips):
                variants.append(dict(base, weight_clip=clips[i]))
                variants.append(
                    dict(base, weight_clip=clips[i], activation_clip=clips[i])
                )
    # Try one diagonal early even if the unmodified format is also legal.
    if len(bases) > 1:
        variants.remove(bases[1])
        variants.insert(1, bases[1])
    return variants


def _combine(options: list, required: set, costs: dict) -> dict:
    """Choose the best rule per layer with distinct sites for mandatory formats."""
    profile = {}
    for name, cfg in options:
        profile.setdefault(name, cfg)
    for fmt in sorted(required):
        if fmt in {c["weights"] for c in profile.values()}:
            continue
        if len(profile) < len(required):
            return {}
        # If both formats fit many sites, keep the higher saving at expensive sites.
        alternate = min(
            ((n, c) for n, c in options if c["weights"] == fmt),
            key=lambda item: (
                costs[item[0]][profile[item[0]]["weights"]]["saved_ms"]
                - costs[item[0]][fmt]["saved_ms"]
            ),
            default=None,
        )
        if not alternate:
            return {}
        profile[alternate[0]] = alternate[1]
    return profile


def _frontier(rows: list[dict]) -> list[dict]:
    """Non-dominated eligible points. Lower penalty, time and memory are better."""

    def coordinates(row):
        return row["result"]["penalty"], -row["speedup"], row["memory_bytes"]

    frontier = []
    for point in sorted(rows, key=coordinates):
        if not any(
            all(a <= b for a, b in zip(coordinates(p), coordinates(point), strict=True))
            for p in frontier
        ):
            frontier.append(point)
    return sorted(
        frontier,
        key=lambda row: (
            -row["speedup"],
            row["result"]["penalty"],
            row["memory_bytes"],
        ),
    )


def optimize(
    calibration: dict,
    evaluate: Callable[[dict], dict],
    *,
    budget: int = 64,
    formats: tuple[str, ...] = ("fp8", "nvfp4"),
    smooth: bool = True,
    require_all: bool = False,
    require_smooth: bool = False,
    reference_ms: float | None = None,
    timing_source: str = "emulated",
    alphas: tuple[float, ...] = (0.5, 0.3, 0.7),
    clips: tuple[float, ...] = (0.995, 0.98),
    bandwidth_gbps: float = 8000,
    launch_us: float = 2.0,
) -> dict:
    """Search profiles. All proposals use matched native operand pairs.

    Each call to evaluate consumes one unit of budget. Setting timing_source
    to native certifies that the caller measures the BF16 reference and all
    profiles end to end with the same GPU, workload and execution conditions.
    Mark any fallback or missing packed coverage as unsupported in evaluate.
    The default bandwidth and launch assumptions are tunable ranking priors.
    """
    native = timing_source == "native"
    if timing_source not in ("native", "emulated") or native and reference_ms is None:
        raise ValueError("native timing requires a matched full-forward reference")
    if type(budget) is not int or budget < 1:
        raise ValueError("expected positive integer search budget")
    if not formats or set(formats) - {"fp8", "nvfp4"}:
        raise ValueError("expected fp8, nvfp4, or both")
    if require_smooth and (not smooth or not alphas):
        raise ValueError("required smoothing needs alphas")
    if any(not 0 <= a <= 1 for a in alphas) or any(
        not quant_search.MIN_CLIP <= v < 1 for v in clips
    ):
        raise ValueError("invalid alpha or clipping grid")
    if not (0 < bandwidth_gbps < math.inf and 0 <= launch_us < math.inf):
        raise ValueError("invalid cost model")
    inventory = calibration["layers"]
    total = sum(
        _median_ms(info["cost_ms"], "layer timing") for info in inventory.values()
    )
    if reference_ms is None:
        if calibration["cost_source"] == "native":
            reference_ms = total  # Do not mix native layer costs and Torch reference.
        else:
            reference_ms = calibration["reference_ms"]
    reference_ms = _median_ms(reference_ms, "reference timing")
    total = max(total, reference_ms)
    required = set(formats) if require_all else set()
    costs, options = {}, []
    protected = {}
    for name, info in inventory.items():
        costs[name] = {}
        for fmt in info["eligible"]:
            if fmt not in formats:
                continue
            rules = _variants(
                info,
                fmt,
                alphas if smooth else (),
                clips,
                require_smooth,
                calibration["outlier_ratio"],
            )
            if not rules:
                continue
            costs[name][fmt] = _packed(info, fmt, bandwidth_gbps, launch_us)
            options.append((name, rules))
        if not costs[name]:
            protected[name] = (
                "outliers"
                if set(info["eligible"]) & set(formats)
                else "protected or incompatible"
            )
    options.sort(key=lambda p: (-costs[p[0]][p[1][0]["weights"]]["saved_ms"], p[0]))
    history, seen, best = [], set(), {}
    base_bytes = sum(2 * info["params"] for info in inventory.values())

    def probe(kind, layers):
        key = tuple(
            sorted((name, tuple(sorted(cfg.items()))) for name, cfg in layers.items())
        )
        if not layers or key in seen or len(history) >= budget:
            return
        seen.add(key)
        result = evaluate(quant_search.expand(calibration, layers))
        penalty = result.get("penalty")
        if type(penalty) not in (int, float) or not 0 <= penalty < math.inf:
            raise ValueError("invalid geometry penalty")
        if type(result.get("passed")) is not bool:
            raise ValueError("missing geometry decision")
        passed = (
            result["passed"]
            and penalty <= 1.0
            and not result.get("unsupported")
            and not result.get("violations")
        )
        measured = None
        if native and not result.get("unsupported"):
            ms = result.get("latency_ms")
            if type(ms) not in (int, float) or not 0 < ms < math.inf:
                raise ValueError("invalid native latency")
            measured = reference_ms / ms
        gain, memory, scratch = 0.0, base_bytes, 0
        for name, cfg in layers.items():
            estimate = costs[name][cfg["weights"]]
            gain += estimate["saved_ms"]
            memory += estimate["weight_bytes"] - 2 * inventory[name]["params"]
            if "smoothquant_alpha" in cfg:
                memory += 4 * inventory[name]["shape"][1]
            scratch = max(scratch, estimate["scratch_bytes"])
        modeled = 1.0 / (1.0 - gain / total)
        speedup = measured if native else modeled
        row = {
            "trial": len(history),
            "kind": kind,
            "layers": layers,
            "result": result,
            "passed": passed,
            "matches": required.issubset({s["weights"] for s in layers.values()}),
            "modeled_speedup": modeled,
            "measured_speedup": measured,
            "speedup": speedup,
            "memory_bytes": memory + scratch,
        }
        history.append(row)
        if len(layers) == 1 and not result.get("unsupported"):
            name, cfg = next(iter(layers.items()))
            score = (passed, -penalty, speedup)
            identity = name, cfg["weights"]
            if identity not in best or score > best[identity][0]:
                best[identity] = score, cfg

    def recombine():
        ranked = sorted(
            best.items(),
            key=lambda p: (
                not p[1][0][0],
                -costs[p[0][0]][p[0][1]]["saved_ms"] / (0.01 - p[1][0][1]),
            ),
        )
        # Also try pruned prefixes when isolated checks pass but a joint test
        # fails. In diagnostic runs no probe may have passed.
        choices = [(name, cfg) for (name, _), (score, cfg) in ranked if score[0]]
        if not choices:
            choices = [(name, cfg) for (name, _), (_, cfg) in ranked]
        while len(choices) > 1 and len(history) < budget:
            probe("joint", _combine(choices, required, costs))
            choices = choices[: (len(choices) + 1) // 2]

    coverage = _combine([(n, rules[0]) for n, rules in options], required, costs)
    if coverage:
        probe("coverage", coverage)
        # Preserve a small mixed alternative even if every isolated probe
        # fails. Do not spend the entire low-budget mixed run on one format.
        if len(required) == 2:
            pair = {
                name: cfg
                for fmt in sorted(required)
                for name, cfg in [
                    next((n, c) for n, c in coverage.items() if c["weights"] == fmt)
                ]
            }
            for name, cfg in pair.items():
                probe("isolated", {name: cfg})
            probe("joint", pair)
        # Round robin across sites. Reserve early trials for isolated checks
        # and revisit joint plans as calibration factors improve.
        for index in range(max(len(rules) for _, rules in options)):
            for pos, (name, rules) in enumerate(options, 1):
                if len(history) >= budget:
                    break
                if index < len(rules):
                    probe("isolated", {name: rules[index]})
                if pos % 4 == 0:
                    recombine()
            if len(history) >= budget:
                break
            recombine()
            if len(coverage) > 1:
                probe(
                    "joint",
                    _combine(
                        [
                            (n, rules[index])
                            for n, rules in options
                            if index < len(rules)
                        ],
                        required,
                        costs,
                    ),
                )

    supported = [
        r for r in history if r["matches"] and not r["result"].get("unsupported")
    ]
    frontier = _frontier([r for r in supported if r["passed"]])
    diagnostic = min(
        supported, key=lambda r: (r["result"]["penalty"], -r["speedup"]), default=None
    )
    selected = frontier[0] if frontier else None

    def expand(row):
        return quant_search.expand(calibration, row["layers"]) if row else {}

    return {
        "status": "candidate" if selected else "bf16",
        "validated": False,
        "layers": expand(selected),
        "diagnostic_layers": expand(diagnostic),
        "selected_trial": selected["trial"] if selected else None,
        "history": history,
        "frontier": frontier,
        "speed_source": "native" if native else "modeled",
        "reference_ms": reference_ms,
        "cost_source": calibration["cost_source"],
        "costs": costs,
        "assumptions": {
            "bandwidth_gbps": bandwidth_gbps,
            "launch_us": launch_us,
            "memory_bytes": "modeled affine weights + largest packed scratch",
        },
        "protected": protected,
        "sensitivity": [
            {
                "id": name,
                "format": fmt,
                "passed": score[0],
                "penalty": -score[1],
                "best": cfg,
            }
            for (name, fmt), (score, cfg) in best.items()
        ],
        "targets": {
            str(t): min(
                (r["trial"] for r in frontier if r["speedup"] >= t),
                key=lambda i: history[i]["result"]["penalty"],
                default=None,
            )
            for t in quant_cost.TARGETS
        },
    }
