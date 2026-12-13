"""Immutable observation snapshots and budgeted solver workspace retention."""

import hashlib
from dataclasses import dataclass

import numpy as np

from constraint_templates import StencilConstraints
from field_solver import PreparedField


@dataclass(frozen=True)
class _NativeCrop:
    """Own the widened ABI buffers. No exterior values or row targets survive a visit."""

    target: np.ndarray
    weights: np.ndarray
    digest: bytes

    @property
    def retained_bytes(self) -> int:
        return self.target.nbytes + self.weights.nbytes

    @staticmethod
    def fingerprint(target: np.ndarray, weights: np.ndarray) -> bytes:
        digest = hashlib.sha256(np.ascontiguousarray(target).data)
        digest.update(np.ascontiguousarray(weights).data)
        return digest.digest()

    @classmethod
    def capture(cls, target: np.ndarray, weights: np.ndarray, digest: bytes) -> "_NativeCrop":
        xyz = np.array(target, dtype=np.float64, order="C", copy=True)
        mass = np.array(weights, dtype=np.float64, order="C", copy=True)
        xyz.setflags(write=False)
        mass.setflags(write=False)
        return cls(xyz, mass, digest)


class _WorkspaceCache:
    """Charge after a successful solve. Never retain a provider or its targets."""

    def __init__(self) -> None:
        self.entries: dict[tuple, PreparedField | _NativeCrop] = {}
        self.denied: set[tuple] = set()
        self.stats = dict(
            budget=0,
            retained_bytes=0,
            entries=0,
            peak_bytes=0,
            peak_entries=0,
            hits=0,
            builds=0,
            skipped_snapshots=0,
            denied_entries=0,
            denied_bytes=0,
            peak_denied_entries=0,
            peak_denied_bytes=0,
        )

    def clear(self) -> None:
        self.entries.clear()
        self.denied.clear()
        self.stats.update(retained_bytes=0, entries=0, denied_entries=0, denied_bytes=0)

    def acquire(self, constraints, lo, hi, target, weights, *, native):
        prepared_cache, denied_keys, prepared_stats = self.entries, self.denied, self.stats
        prepared_cache_bytes = prepared_stats["budget"]
        token = "static" if constraints is None or isinstance(constraints, StencilConstraints) else None
        key_provider = getattr(constraints, "prepared_key", None)
        if prepared_cache_bytes and callable(key_provider):
            token = key_provider(lo, hi)
            if token is not None and (not isinstance(token, str) or len(token) > 256):
                raise ValueError("prepared_key must return a string of at most 256 characters or None")
        prepared_key = (*map(int, (*lo, *hi)), token)
        prepared = prepared_cache.get(prepared_key)
        if native and prepared_cache_bytes and token is not None:
            # A third-party provider can change an observation without
            # changing its token. Never substitute an unchecked snapshot.
            if isinstance(prepared, _NativeCrop):
                if prepared.digest == _NativeCrop.fingerprint(target, weights):
                    prepared_stats["hits"] += 1
                else:
                    prepared_stats["retained_bytes"] -= prepared.retained_bytes + 4096
                    del prepared_cache[prepared_key]
                    prepared_stats["entries"] = len(prepared_cache)
                    prepared = None
            if prepared is None:
                need = 4096 + (target.size + weights.size) * 8
                if need <= prepared_cache_bytes - prepared_stats["retained_bytes"]:
                    prepared = _NativeCrop.capture(target, weights, _NativeCrop.fingerprint(target, weights))
                    prepared_stats["builds"] += 1
                else:
                    prepared_stats["skipped_snapshots"] += 1
            if isinstance(prepared, _NativeCrop):
                target, weights = prepared.target, prepared.weights
        elif prepared is not None:
            prepared_stats["hits"] += 1
        elif not native:
            prepared_stats["builds"] += 1
            if prepared_cache_bytes and token is not None:
                if prepared_key in denied_keys:
                    prepared_stats["skipped_snapshots"] += 1
                else:
                    prepared = PreparedField()

        return prepared_key, prepared, target, weights

    def retain(self, prepared_key, prepared_job) -> None:
        prepared_cache, denied_keys, prepared_stats = self.entries, self.denied, self.stats
        prepared_cache_bytes = prepared_stats["budget"]
        if prepared_job is not None and prepared_key not in prepared_cache:
            retained = prepared_job.retained_bytes + 4096  # Bounds key and cache-container overhead.
            if retained <= prepared_cache_bytes - prepared_stats["retained_bytes"]:
                prepared_cache[prepared_key] = prepared_job
                prepared_stats["retained_bytes"] += retained
                prepared_stats["entries"] = len(prepared_cache)
                prepared_stats["peak_bytes"] = prepared_stats["retained_bytes"]
                prepared_stats["peak_entries"] = len(prepared_cache)
            elif 4096 <= prepared_cache_bytes - prepared_stats["retained_bytes"]:
                denied_keys.add(prepared_key)
                prepared_stats["denied_entries"] = len(denied_keys)
                prepared_stats["denied_bytes"] += 4096
                prepared_stats["retained_bytes"] += 4096
                prepared_stats["peak_denied_entries"] = len(denied_keys)
                prepared_stats["peak_denied_bytes"] = prepared_stats["denied_bytes"]
                prepared_stats["peak_bytes"] = prepared_stats["retained_bytes"]
