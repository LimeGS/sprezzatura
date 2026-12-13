"""Validate the solve policy and calculate a block budget before dispatch."""

import itertools
import sys


def memory_plan(config, shape, chunk, halo, *, convergence=False, bounded=False, available=None):
    """Host-memory tier for this solve (``field_memory``: auto, disk, field or all).

    Configured cache budgets count as workspace and explicit cache sizes win. Sweep
    checkpoints need the whole field cached, and are not used with field advice or
    automatic convergence (preserve recovery at each block boundary) nor with a
    bounded field (its disk cap admits one block at a time); the caches still apply.
    """
    from field_memory import plan_memory

    tier = config.get("field_memory", "auto")
    if tier not in MEMORY_TIERS:
        raise ValueError("field_memory must be auto, disk, field or all")
    workspace = sum(
        config.get(name, 0) or 0
        for name in ("prepared_cache_bytes", "constraint_cache_bytes", "field_cpu_buffer_bytes")
    )
    plan = plan_memory(
        shape,
        chunk,
        halo,
        tier=tier,
        workspace_bytes=workspace,
        **({} if available is None else {"available": available}),
    )
    explicit = config.get("field_cache_bytes")
    reason = (
        "automatic convergence preserves per-block recovery"
        if convergence
        else "field advice reads the checkpoint at every block boundary"
        if config.get("field_advice")
        else "the bounded disk cap admits one block at a time"
        if bounded
        else "field_cache_bytes is smaller than the field"
        if explicit is not None and explicit < plan["field_bytes"]
        else None
    )
    if plan["checkpoint"] == "sweep" and reason:
        plan.update(checkpoint="block", note="block checkpoints: " + reason)
    return plan


MEMORY_TIERS = ("auto", "disk", "field", "all")


def block_options(config, geometry, shape, chunk, sweeps, *, convergence, bounded):
    preconditioner = config.get("preconditioner", "jacobi")
    kernel = config.get("field_kernel", "eager")
    status_policy = config.get("field_status_policy", "all")
    field_cache_bytes = config.get("field_cache_bytes", 64 << 20)
    observation_budget = config.get("observation_cache_bytes", 0)
    options = dict(
        origin_xyz=geometry["origin_xyz"],
        spacing_xyz=geometry["spacing_xyz"],
        order=list(itertools.product(*(range((n - 1) // chunk + 1) for n in shape))),
        # The core records the overlap in the checkpoint's problem identity.
        halo=config.get("field_halo", 2),
        sweeps=sweeps,
        rtol=config.get("rtol", 1e-6),
        maxiter=config.get("maxiter", 2000),
        dtype=config.get("field_dtype", "float64"),
        device=config.get("device", "cpu"),
        nonconvergence_policy=config.get("nonconvergence_policy", "fail"),
        cache_bytes=field_cache_bytes,
        reserve_bytes=config.get("reserve_bytes", 0),
        prepared_cache_bytes=config.get("prepared_cache_bytes", 0),
    )
    if preconditioner != "jacobi":
        # Only a non-default policy is passed: Jacobi run identities stay unchanged.
        options["preconditioner"] = preconditioner
    if kernel != "eager":
        # The core adds the kernel to the problem identity only when it is not eager.
        options["kernel"] = kernel
    coarse_factor = config.get("field_coarse_factor", 0)
    if type(coarse_factor) is not int or coarse_factor < 0 or coarse_factor == 1:
        raise ValueError("field_coarse_factor must be 0 (off) or at least 2")
    if coarse_factor:
        # Only when enabled: the core adds the coarse space to the problem identity.
        options["coarse_factor"] = coarse_factor
    if config.get("field_colours", 0):
        # Only when enabled: the core adds the colouring to the problem identity.
        options["colours"] = config["field_colours"]
        # Execution choices, not checkpoint identity: the field is the same for any count.
        options["local_workers"] = config.get("field_local_workers", 1)
        if config.get("field_local_devices"):
            options["local_devices"] = config["field_local_devices"]
    if status_policy != "all":
        # Execution choice, not checkpoint identity: STATUS fsyncs only at checkpoints.
        options["status_policy"] = status_policy
    memory = memory_plan(
        config,
        shape,
        chunk,
        options["halo"],
        convergence=convergence is not None,
        bounded=bool(bounded),
    )
    if "field_cache_bytes" not in config:
        field_cache_bytes = max(field_cache_bytes, memory["field_cache_bytes"])
        options["cache_bytes"] = field_cache_bytes
    if "observation_cache_bytes" not in config:
        observation_budget = memory["observation_cache_bytes"]
    memory.update(field_cache_bytes=field_cache_bytes, observation_cache_bytes=observation_budget)
    if options.get("colours") and memory["checkpoint"] != "sweep":
        raise ValueError(
            "field_colours needs the whole field in RAM (sweep checkpoints); this run would use "
            + (memory.get("note") or "block checkpoints")
        )
    if memory["checkpoint"] != "block":
        # Execution choice, not checkpoint identity: may differ on another host or resume.
        options["checkpoint"] = memory["checkpoint"]
    options["memory_report"] = memory
    if memory["warning"]:
        print(f"[field] WARNING: {memory['warning']}", file=sys.stderr, flush=True)
    if bounded:
        options["max_bytes"] = config.get("bounded_bytes", 12 << 30) // 8
    return options, observation_budget
