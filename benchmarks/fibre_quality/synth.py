"""Synthetic scene with known truth, and tracer outputs with planted errors.

Sheets are warped planes ``z = z0 + warp(x, y) + (k + offset) * spacing``; H fibres run along
X and V fibres along Y on two layers of each sheet. The winding coordinate is exact, so every
planted error has a known count. The planted tracers are:

- ``perfect``: the reference fibres with 0.3 voxel jitter.
- ``fragmented``: the same fibres cut into short pieces.
- ``sheet_jumper``: some fibres leave their sheet for the next one halfway and stay there.
- ``lane_switcher``: some fibres move to the neighbouring fibre of the same sheet.
- ``drifter``: fibres that climb slowly across sheets (a field-style drift, not a jump).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .curves import Curve


@dataclass
class Scene:
    size: int = 200
    spacing: float = 14.0
    lane: float = 10.0
    sheets: int = 6
    warp: float = 6.0
    seed: int = 0

    @property
    def z0(self):
        return self.size / 2 - self.sheets * self.spacing / 2

    def warp_at(self, x, y):
        return self.warp * np.sin(2 * np.pi * x / 170.0) * np.cos(2 * np.pi * y / 230.0)

    def z_of(self, k, layer, x, y):
        return (
            self.z0
            + self.warp_at(x, y)
            + (k + (0.3 if layer == "H" else 0.7)) * self.spacing
        )

    def winding(self, xyz):
        """Exact winding coordinate in wraps: integer part is the sheet index."""
        xyz = np.asarray(xyz, np.float64)
        return (xyz[:, 2] - self.z0 - self.warp_at(xyz[:, 0], xyz[:, 1])) / self.spacing

    def fibre(self, family, k, lane, s0=4.0, s1=None):
        s1 = self.size - 4.0 if s1 is None else s1
        s = np.arange(s0, s1, 0.5)
        across = 6.0 + lane * self.lane + 0.8 * np.sin(s / 23.0 + lane)
        x, y = (s, across) if family == "H" else (across, s)
        z = self.z_of(k, family, x, y)
        return np.stack([x, y, z], axis=1)

    def reference(self) -> list[Curve]:
        out = []
        lanes = int((self.size - 12) / self.lane)
        for k in range(self.sheets):
            for fam in ("H", "V"):
                for lane in range(lanes):
                    out.append(
                        Curve(
                            f"{fam}{k}-{lane}",
                            self.fibre(fam, k, lane),
                            fam,
                            meta={"sheet": k},
                        )
                    )
        return out


def _jitter(rng, xyz, amount=0.3):
    """Smooth lateral noise (correlation length ~5 voxels), so arc length stays realistic."""
    noise = rng.normal(0, amount * 3.2, xyz.shape)
    from scipy.ndimage import uniform_filter1d

    smooth = uniform_filter1d(noise, 21, axis=0, mode="nearest")
    return xyz + smooth


def tracers(scene: Scene, fraction=0.25) -> dict[str, list[Curve]]:
    """Planted tracer outputs and the number of planted sheet jumps in each."""
    rng = np.random.default_rng(scene.seed)
    ref = scene.reference()
    out: dict[str, list[Curve]] = {}
    out["perfect"] = [Curve(c.id, _jitter(rng, c.xyz), c.family) for c in ref]

    pieces = []
    for c in ref:
        cuts = np.r_[0, np.sort(rng.integers(1, len(c.xyz) - 1, 6)), len(c.xyz)]
        for a, b in itertools.pairwise(cuts):
            if b - a > 4:
                pieces.append(Curve(f"{c.id}.{a}", _jitter(rng, c.xyz[a:b]), c.family))
    out["fragmented"] = pieces

    pick = rng.random(len(ref)) < fraction
    jumper, switcher, drifter = [], [], []
    for c, chosen in zip(ref, pick):
        k = c.meta["sheet"]
        xyz = c.xyz.copy()
        if chosen and k + 1 < scene.sheets:
            # Ramp onto the next sheet over 20 voxels at the middle, then stay there.
            m = len(xyz) // 2
            t = np.clip((np.arange(len(xyz)) - m) / 40.0, 0, 1)
            xyz[:, 2] += t * scene.spacing
        jumper.append(Curve(c.id, _jitter(rng, xyz), c.family))

        xyz = c.xyz.copy()
        if chosen:
            m = len(xyz) // 2
            t = np.clip((np.arange(len(xyz)) - m) / 20.0, 0, 1)
            axis = 1 if c.family == "H" else 0
            xyz[:, axis] += t * scene.lane
            xyz[:, 2] = scene.z_of(k, c.family, xyz[:, 0], xyz[:, 1])
        switcher.append(Curve(c.id, _jitter(rng, xyz), c.family))

        xyz = c.xyz.copy()
        if chosen:
            xyz[:, 2] += np.linspace(0, 0.8 * scene.spacing, len(xyz))
        drifter.append(Curve(c.id, _jitter(rng, xyz), c.family))
    out["sheet_jumper"] = jumper
    out["lane_switcher"] = switcher
    out["drifter"] = drifter
    planted = int(
        sum(
            1
            for c, chosen in zip(ref, pick)
            if chosen and c.meta["sheet"] + 1 < scene.sheets
        )
    )
    return out, {"sheet_jumper": planted, "lane_switcher": int(pick.sum())}
