"""Fuse cached V/H tiles before tracing, with the native integer ownership rule.

Weights follow V2-6000, B3-6000, B3-10000. Arithmetic and logarithmic
pools use the same member weights at every voxel. For rank pooling, round
presence and pooled rank to the nearest of 65536 levels in [0, 1]. Use
midranks over owned voxels only and the weighted mean of each member's
inverse empirical CDF. This maps the vote back to a presence scale before
thresholding. The family ratio comes from the arithmetic probability pool.
"""

import math
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fiber9.prepare import atomic

_KEYS = ("v2", "b3_6000", "b3_10000")
_MAX = 65535
_EPS = 1e-7
Weights = tuple[float, float, float]
Method = Literal["prob", "logit", "rank"]


def _axis(n: int, core: int, halo: int) -> list[tuple[slice, slice]]:
    """Return (local, global) slices, matching trace_main.cpp partition."""
    count = (n + core - 1) // core
    if count == 1:
        starts = [-((core - n) // 2)]  # C++ truncates negative division toward 0.
    else:
        starts = [i * (n - core) // (count - 1) for i in range(count)]
    spans = []
    lo = 0
    for i, start in enumerate(starts):
        hi = n if i + 1 == count else (start + core + starts[i + 1]) // 2
        origin = start - halo
        spans.append((slice(lo - origin, hi - origin), slice(lo, hi)))
        lo = hi
    return spans


def _bins(p: torch.Tensor) -> torch.Tensor:
    return p.clamp(0, 1).mul_(_MAX).round_().long()


def _vote(members: list[torch.Tensor], weights: Weights) -> torch.Tensor:
    result = torch.zeros_like(members[0])
    for member, w in zip(members, weights, strict=True):
        if w:
            result.add_(member, alpha=w)
    return result.clamp_max_(1)


def _log_pool(members: list[torch.Tensor], weights: Weights) -> torch.Tensor:
    result = members[0].new_zeros((3, *members[0].shape[1:]))
    for (v, h), w in zip(members, weights, strict=True):
        if w:
            triple = torch.stack((1 - (v + h), v, h))
            result.add_(triple.clamp_min_(_EPS).log_(), alpha=w)
    return result.softmax(dim=0)[1:]


class Mixer:
    """Reuse one immutable cube cache across all mixtures and temperatures."""

    def __init__(
        self,
        stage: Path,
        shape: list[int],
        device: str,
        side: int = 256,
        halo: int = 12,
    ) -> None:
        if (
            len(shape) != 3
            or not all(type(n) is int and n > 0 for n in shape)
            or type(halo) is not int
            or type(side) is not int
            or halo < 0
            or side <= 2 * halo
        ):
            raise ValueError("Invalid ZYX shape, side or halo")
        if not np.little_endian or torch.device(device).type not in ("cpu", "cuda"):
            raise ValueError("Expected a little-endian CPU or CUDA host")
        axes = [_axis(n, side - 2 * halo, halo) for n in shape]
        self.spans = [tuple(zip(*zyx, strict=True)) for zyx in product(*axes)]
        self.shape = (2, *shape)
        self.paths = [(stage / f"{name}.tiles").resolve() for name in _KEYS]
        dims = (len(self.spans), 2, side, side, side)
        size = math.prod(dims)
        self.sources: list[torch.Tensor] = []
        for path in self.paths:
            if path.stat().st_size != 4 * size:
                raise ValueError(f"Unexpected tile cache size for {path.name}")
            # Private mapping on CPU. On CUDA copy each cache once per cube.
            source = torch.from_file(
                str(path), size=size, dtype=torch.float32, device="cpu"
            )
            source = source.view(dims).to(device)
            for tile in source:
                low, high = tile.aminmax()
                if not (
                    (low >= 0) & (high <= 1) & ((tile[0] + tile[1]).amax() <= 1.00001)
                ):
                    raise ValueError(f"Invalid V/H probabilities in {path.name}")
            self.sources.append(source)
        self.ranks: list[torch.Tensor] = []
        self.inverse: list[torch.Tensor] = []

    def _rank_tables(self) -> None:
        ranks, inverse = [], []
        for source in self.sources:
            hist = torch.zeros(_MAX + 1, dtype=torch.int64, device=source.device)
            for tile, (local, _) in zip(source, self.spans, strict=True):
                v, h = tile
                ids = _bins(v[local] + h[local])
                hist.add_(torch.bincount(ids.flatten(), minlength=_MAX + 1))
            # Accumulate exact counts even for volumes larger than 2**24.
            counts = hist.cpu().numpy()
            cumulative = counts.cumsum()
            mid = (cumulative - counts * 0.5) / cumulative[-1]
            q = np.arange(_MAX + 1) / _MAX
            # At q = 0 use the first occupied bin, even when all samples tie.
            index = np.searchsorted(cumulative, np.maximum(1, q * cumulative[-1]))
            ranks.append(
                torch.as_tensor(mid, device=source.device, dtype=torch.float32)
            )
            inverse.append(
                torch.as_tensor(index / _MAX, device=source.device, dtype=torch.float32)
            )
        self.ranks, self.inverse = ranks, inverse

    def _rank_pool(
        self, members: list[torch.Tensor], weights: Weights, inverse: torch.Tensor
    ) -> torch.Tensor:
        rank = torch.zeros_like(members[0][0])
        for (v, h), w, lut in zip(members, weights, self.ranks, strict=True):
            if w:
                rank.add_(lut[_bins(v + h)], alpha=w)
        presence = inverse[_bins(rank)]
        vote = _vote(members, weights)
        # An all-zero vote has no family and contributes no presence.
        vote.div_((vote[0] + vote[1]).clamp_min_(torch.finfo(vote.dtype).tiny))
        return vote.mul_(presence)

    @torch.inference_mode()
    def write(
        self, weights: Weights, method: Method, tiles: Path, volume: Path
    ) -> None:
        """Write all halo tiles in ZYX visit order and one stitched V/H cube."""
        if (
            len(weights) != 3
            or not all(math.isfinite(w) and 0 <= w <= 1 for w in weights)
            or not math.isclose(sum(weights), 1, abs_tol=1e-7)
        ):
            raise ValueError("Expected three nonnegative weights summing to one")
        if method not in ("prob", "logit", "rank"):
            raise ValueError("Unknown fusion method")
        if len({*self.paths, tiles.resolve(), volume.resolve()}) != 5:
            raise ValueError("Input and output paths must be distinct")
        if method == "rank":
            if not self.ranks:
                self._rank_tables()
            inverse = _vote(self.inverse, weights)
        with atomic(tiles) as raw, atomic(volume) as cube, raw.open("wb") as stream:
            dest = np.memmap(cube, "<f4", "w+", shape=self.shape)
            for i, (local, owned) in enumerate(self.spans):
                members = [source[i] for source in self.sources]
                if method == "prob":
                    out = _vote(members, weights)
                elif method == "logit":
                    out = _log_pool(members, weights)
                else:
                    out = self._rank_pool(members, weights, inverse)
                array = out.cpu().numpy()
                array.tofile(stream)
                dest[(slice(None), *owned)] = array[(slice(None), *local)]
                del array, out
            del dest
