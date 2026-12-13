"""Contracts at block phase boundaries are independent of a particular solver backend."""

import importlib
import tomllib
from pathlib import Path

import numpy as np
import pytest

import block_solver
from field_block_prepare import fixed_crop
from field_block_workspace import _WorkspaceCache


def test_manifest_and_native_identity_cover_every_phase(monkeypatch, tmp_path):
    source = Path(__file__).resolve().parents[1]
    names = block_solver.BLOCK_PHASE_MODULES
    assert list(names) == sorted(p.stem for p in (source / "src").glob("field_block_*.py"))
    package = tomllib.loads((source / "pyproject.toml").read_text())
    assert set(names) <= set(package["tool"]["setuptools"]["py-modules"])
    baseline = block_solver._implementation_digest(())
    altered = tmp_path / "phase.py"
    altered.write_text("# altered phase")
    for name in names:
        with monkeypatch.context() as patch:
            module = importlib.import_module(name)
            patch.setattr(module, "__file__", str(altered))
            assert block_solver._implementation_digest(()) != baseline
            patch.setattr(module, "__file__", None)
            with pytest.raises(RuntimeError, match="missing source"):
                block_solver._implementation_digest(())


def test_anchor_precedes_halo_and_outer_faces_remain_free():
    values = np.arange(27.0).reshape(3, 3, 3)
    declared = np.full_like(values, np.nan)
    declared[-1, 0, 0] = -5
    lo = np.array([0, 0, 0])
    fixed = fixed_crop(values, declared, lo, lo + 3, (6, 3, 3), False)
    assert fixed[-1, 0, 0] == -5
    np.testing.assert_array_equal(fixed[-1, 1:], values[-1, 1:])
    assert np.isnan(fixed[:-1]).all()
    assert values[-1, 0, 0] == 18


def test_workspace_never_reuses_changed_mass_or_borrows_provider_buffers():
    cache = _WorkspaceCache()
    xyz = np.zeros((2, 2, 2, 3), dtype=np.float32)
    mass = np.ones((2, 2, 2), dtype=np.float32)
    cost = 4096 + (xyz.size + mass.size) * 8
    cache.stats["budget"] = cost

    def acquire():
        return cache.acquire(None, (0, 0, 0), mass.shape, xyz, mass, native=True)

    key, first, x, w = acquire()
    assert x.dtype == w.dtype == np.float64 and not x.flags.writeable and not w.flags.writeable
    assert cache.stats["retained_bytes"] == 0
    cache.retain(key, first)
    assert acquire()[1] is first
    mass.fill(2.0)
    _, second, _, refreshed = acquire()
    assert second is not first and np.all(refreshed == 2.0) and np.all(w == 1)
    cache.retain(key, second)
    assert cache.stats["retained_bytes"] == cache.stats["peak_bytes"] == cost
    cache.clear()
    assert cache.stats["retained_bytes"] == 0 and cache.stats["peak_bytes"] == cost
