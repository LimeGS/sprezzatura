"""Validate optional runtime sidecars; measurements never establish scientific completion."""

import math
from datetime import timezone


def measured(value):
    return type(value) in (int, float) and 0 <= value <= 1e30 and math.isfinite(value)


def parse(value, attempt, now):
    if (
        not isinstance(value, dict)
        or value.get("schema") != "runtime-progress-v1"
        or value.get("attempt_id") != attempt.id
    ):
        return None
    identity = attempt.process_identity or {}
    if type(value.get("pid")) is not int or not 0 < value["pid"] < 2**32:
        return None
    # In a container the CLI reports its namespaced pid; the attempt id binds the sidecar instead.
    if not identity.get("container") and identity.get("pid") is not None and value.get("pid") != identity["pid"]:
        return None
    if value.get("status") not in ("running", "exited", "failed", "paused"):
        return None
    for key, limit in (("stage", 80), ("phase", 160)):
        if not isinstance(value.get(key), str) or not 0 < len(value[key]) <= limit:
            return None
    done, total = value.get("completed"), value.get("total")
    if not measured(done) or total is not None and (not measured(total) or done > total):
        return None
    for key in ("activity_at", "phase_started_at"):
        if not measured(value.get(key)) or value[key] > now + 30:
            return None
    if value["phase_started_at"] > value["activity_at"]:
        return None
    created = getattr(attempt, "created_at", None)
    if created is not None:
        created = created.replace(tzinfo=timezone.utc) if created.tzinfo is None else created
        if value["phase_started_at"] < created.timestamp() - 1:
            return None
    advanced = value.get("advanced_at")
    if advanced is not None and (
        not measured(advanced) or not value["phase_started_at"] <= advanced <= value["activity_at"]
    ):
        return None
    unit = value.get("unit")
    if unit is not None and (not isinstance(unit, str) or not 0 < len(unit) <= 40):
        return None
    counters = value.get("counters", {})
    if not isinstance(counters, dict) or len(counters) > 32:
        return None
    counters = {k: v for k, v in counters.items() if isinstance(k, str) and len(k) <= 80 and measured(v)}
    rate = value.get("rate_per_second")
    eta = value.get("eta_seconds")
    running = value["status"] == "running" and getattr(attempt, "state", "RUNNING") in ("CLAIMED", "RUNNING")
    fresh = running and now - value["activity_at"] <= 10 and advanced is not None and now - advanced <= 60
    if not fresh or not measured(rate) or rate == 0:
        rate = None
    if rate is None or total is None or not measured(eta):
        eta = None
    return dict(
        attempt_id=value["attempt_id"],
        stage=value["stage"],
        phase=value["phase"],
        status=value["status"],
        unit=unit,
        completed=done,
        total=total,
        activity_at=value["activity_at"],
        advanced_at=advanced,
        phase_started_at=value["phase_started_at"],
        rate_per_second=rate,
        eta_seconds=eta,
        elapsed_seconds=max(0, (now if running else value["activity_at"]) - value["phase_started_at"]),
        counters=counters,
    )
