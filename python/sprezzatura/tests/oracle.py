"""Independent NumPy/SciPy references for the installed SDK field bindings."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction

import numpy as np
from scipy import sparse as sp


class Constraints:
    """Minimal row provider accepted by the public SDK binding protocols."""

    def __init__(self, matrix, weights=1.0, targets=0.0, groups=None):
        if hasattr(matrix, "tocoo"):
            self.matrix = sp.csr_matrix(matrix, dtype=np.float64)
        else:
            self.matrix = sp.csr_matrix(np.asarray(matrix, dtype=np.float64))
        self.matrix.sum_duplicates()
        self.matrix.eliminate_zeros()
        n = self.matrix.shape[0]
        self.weights = np.broadcast_to(
            np.asarray(weights, dtype=np.float64), (n,)
        ).copy()
        self.targets = np.broadcast_to(
            np.asarray(targets, dtype=np.float64), (n,)
        ).copy()
        raw = np.full(n, -1, dtype=np.int64) if groups is None else np.asarray(groups)
        if raw.shape != (n,) or raw.dtype.kind not in "iu" or (raw < -1).any():
            raise ValueError("invalid constraint groups")
        raw = raw.astype(np.int64, copy=True)
        use = raw >= 0
        if use.any():
            raw[use] = np.unique(raw[use], return_inverse=True)[1]
        self.groups = raw
        self.group_sum = np.bincount(
            raw[use],
            weights=self.weights[use],
            minlength=int(raw.max() + 1) if use.any() else 0,
        )
        if not np.isfinite(self.group_sum).all():
            raise ValueError("nonfinite constraint group weight")

    def constant_gauge(self, precision=np.float64):
        dtype = np.dtype(precision)
        if dtype == np.dtype(np.float32):
            eps = float(np.finfo(np.float32).eps)
            floor = math.sqrt(float(np.finfo(np.float32).smallest_subnormal))
            fp32 = True
        elif dtype == np.dtype(np.float64):
            eps = float(np.finfo(np.float64).eps)
            floor = math.sqrt(float(np.finfo(np.float64).smallest_subnormal))
            fp32 = False
        else:
            raise ValueError("native gauge precision must be float32 or float64")
        matrix = self.matrix
        data = np.asarray(matrix.data, dtype=np.float64)
        indptr = np.asarray(matrix.indptr, dtype=np.int64)
        weights = np.asarray(self.weights, dtype=np.float64)
        labels = np.asarray(self.groups, dtype=np.int64)
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("invalid gauge weight or group")
        low_fp32, high_fp32 = (
            float(np.finfo(np.float32).tiny),
            float(np.finfo(np.float32).max),
        )
        tiny = float(np.finfo(np.float64).tiny)
        if fp32:
            for value in weights:
                if value and not low_fp32 <= abs(float(value)) <= high_fp32:
                    raise ValueError("gauge weight outside normal FP32 range")
        if not np.isfinite(data).all():
            raise ValueError("invalid gauge coefficient")
        if fp32:
            for value in data:
                if value and not low_fp32 <= abs(float(value)) <= high_fp32:
                    raise ValueError("gauge coefficient outside normal FP32 range")
        rows = matrix.shape[0]
        slices = [data[indptr[i] : indptr[i + 1]] for i in range(rows)]

        def checked(value, message):
            if not math.isfinite(value):
                raise ValueError(message)
            if value and abs(value) < tiny:
                raise ValueError("subnormal arithmetic")
            return value

        def exact_same(a, b):
            parts = []
            for value in (*a, *(-np.asarray(b, dtype=np.float64))):
                x = float(value)
                remaining = []
                for y in parts:
                    if abs(x) < abs(y):
                        x, y = y, x
                    total = x + y
                    if not math.isfinite(total):
                        raise ValueError("constraint gauge exceeds binary64 range")
                    low = y - (total - x)
                    if low:
                        remaining.append(low)
                    x = total
                if x:
                    remaining.append(x)
                parts = remaining
            return not parts

        bounds = {}
        for i in range(rows):
            weight = float(weights[i])
            if not weight:
                continue
            total = 0.0
            magnitude = 0.0
            for value in slices[i]:
                total = checked(total + float(value), "nonfinite arithmetic")
                magnitude = checked(
                    magnitude + abs(float(value)), "nonfinite arithmetic"
                )
            error = float(len(slices[i]) + 2) * eps * magnitude
            label = int(labels[i])
            if label < 0:
                if math.sqrt(weight) * (abs(total) - error) >= floor:
                    return True
                continue
            lower, upper, lower_weight, upper_weight = bounds.get(
                label, (-math.inf, math.inf, 0.0, 0.0)
            )
            if total - error >= lower:
                lower, lower_weight = total - error, weight
            if total + error <= upper:
                upper, upper_weight = total + error, weight
            bounds[label] = lower, upper, lower_weight, upper_weight
        for lower, upper, lower_weight, upper_weight in bounds.values():
            mass = min(lower_weight, upper_weight)
            if math.sqrt(mass) * ((lower - upper) / math.sqrt(2.0)) >= floor:
                return True
        first = {}
        for i in range(rows):
            if not weights[i]:
                continue
            row = slices[i]
            label = int(labels[i])
            reference = []
            if label >= 0:
                if label not in first:
                    first[label] = row
                    continue
                reference = first[label]
            if not exact_same(row, reference):
                raise ValueError(
                    "the absolute constraint gauge is not representable reliably "
                    "in the selected dtype"
                )
        return False

    @property
    def digest(self):
        h = hashlib.sha256()
        for value in (
            np.array(self.matrix.shape, np.int64),
            self.matrix.indptr.astype(np.int64),
            self.matrix.indices.astype(np.int64),
            self.matrix.data,
            self.weights,
            self.targets,
            self.groups,
        ):
            h.update(np.ascontiguousarray(value).tobytes())
        return h.hexdigest()

    def center_weight(self, values):
        result = self.weights * np.asarray(values, dtype=np.float64)
        use = self.groups >= 0
        if use.any():
            total = np.bincount(
                self.groups[use],
                weights=result[use],
                minlength=len(self.group_sum),
            )
            mean = np.divide(
                total,
                self.group_sum,
                out=np.zeros_like(total),
                where=self.group_sum > 0,
            )
            result[use] -= self.weights[use] * mean[self.groups[use]]
        return result

    def residual(self, field, center_weights=None):
        result = (
            np.asarray(self.matrix @ np.asarray(field).ravel()).ravel() - self.targets
        )
        use = self.groups >= 0
        if use.any():
            weights = (
                self.weights
                if center_weights is None
                else np.asarray(center_weights, dtype=np.float64)
            )
            total = np.bincount(
                self.groups[use],
                weights=weights[use],
                minlength=len(self.group_sum),
            )
            moment = np.bincount(
                self.groups[use],
                weights=weights[use] * result[use],
                minlength=len(self.group_sum),
            )
            mean = np.divide(
                moment,
                total,
                out=np.zeros_like(total),
                where=total > 0,
            )
            result[use] -= mean[self.groups[use]]
        return result

    def matvec(self, field):
        return self.matrix.T @ self.center_weight(
            self.matrix @ np.asarray(field).ravel()
        )

    def rhs(self):
        return self.matrix.T @ self.center_weight(self.targets)

    def energy(self, field):
        error = self.residual(field)
        return float(self.weights @ (error * error))

    def restrict(self, local_nodes, previous):
        nodes = np.asarray(local_nodes, dtype=np.int64)
        if (
            nodes.ndim != 1
            or len(np.unique(nodes)) != len(nodes)
            or (nodes < 0).any()
            or (nodes >= self.matrix.shape[1]).any()
        ):
            raise ValueError("invalid local node selection")
        prior = np.asarray(previous, dtype=np.float64).ravel()
        if prior.shape != (self.matrix.shape[1],) or not np.isfinite(prior).all():
            raise ValueError("finite global previous field required")
        outside = prior.copy()
        outside[nodes] = 0
        return Constraints(
            self.matrix[:, nodes],
            self.weights,
            self.targets - self.matrix @ outside,
            self.groups,
        )


def _matrix_rows(constraints):
    if hasattr(constraints, "matrix"):
        matrix = constraints.matrix
    elif callable(getattr(constraints, "restrict", None)):
        shape = tuple(constraints.shape)
        matrix = constraints.restrict((0, 0, 0), shape, lambda _: np.empty(0)).matrix
    else:
        raise TypeError("expected constraint rows with a CSR matrix")
    if hasattr(matrix, "tocsr"):
        return sp.csr_matrix(matrix, dtype=np.float64)
    return sp.csr_matrix(
        (
            np.asarray(matrix.data, dtype=np.float64),
            np.asarray(matrix.indices, dtype=np.int64),
            np.asarray(matrix.indptr, dtype=np.int64),
        ),
        shape=tuple(matrix.shape),
    )


def host(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


def constraints_anchored(constraints):
    if constraints is None:
        return False
    matrix = _matrix_rows(constraints)
    weights = np.asarray(constraints.weights, dtype=np.float64)
    groups = np.asarray(constraints.groups, dtype=np.int64)
    response = np.asarray(matrix @ np.ones(matrix.shape[1])).ravel()
    centered = weights * response
    use = groups >= 0
    if use.any():
        total = np.bincount(
            groups[use],
            weights=weights[use],
            minlength=int(groups.max() + 1),
        )
        moment = np.bincount(
            groups[use],
            weights=centered[use],
            minlength=int(groups.max() + 1),
        )
        mean = np.divide(moment, total, out=np.zeros_like(moment), where=total > 0)
        centered[use] -= weights[use] * mean[groups[use]]
    return bool(np.any(centered != 0))


def constraint_operator(constraints):
    matrix = _matrix_rows(constraints)
    weights = np.asarray(constraints.weights, dtype=np.float64)
    groups = np.asarray(constraints.groups, dtype=np.int64)
    center = np.diag(weights)
    for group in np.unique(groups[groups >= 0]):
        members = np.flatnonzero(groups == group)
        mass = weights[members]
        total = mass.sum()
        if total > 0:
            center[np.ix_(members, members)] -= np.outer(mass, mass) / total
    dense = matrix.toarray()
    return dense.T @ center @ dense


def dense_field_operator(
    target,
    weights,
    spacing,
    *,
    pairs=None,
    lam=3.0,
    reference=None,
    reference_weight=0.0,
    constraints=None,
):
    gradient = np.asarray(host(target), dtype=np.float64)
    weight = np.asarray(host(weights), dtype=np.float64)
    shape = weight.shape
    n = weight.size
    normal = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    ids = np.arange(n).reshape(shape)
    pitches = tuple(float(v) for v in np.asarray(host(spacing)))
    for axis in range(3):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        component = gradient[..., 2 - axis].ravel()
        pitch = pitches[2 - axis]
        for lo, hi in zip(
            ids[tuple(left)].ravel(), ids[tuple(right)].ravel(), strict=True
        ):
            edge = (weight.flat[lo] + weight.flat[hi]) / 2
            step = (component[lo] + component[hi]) * pitch / 2
            normal[lo, lo] += edge
            normal[hi, hi] += edge
            normal[lo, hi] -= edge
            normal[hi, lo] -= edge
            rhs[lo] -= edge * step
            rhs[hi] += edge * step
    if pairs is not None:
        for lo, hi in np.asarray(host(pairs), dtype=np.int64).reshape(-1, 2):
            if lo == hi:
                continue
            normal[lo, lo] += lam
            normal[hi, hi] += lam
            normal[lo, hi] -= lam
            normal[hi, lo] -= lam
    penalty = np.broadcast_to(
        np.asarray(host(reference_weight), dtype=np.float64), shape
    ).ravel()
    if np.any(penalty):
        if reference is None:
            raise ValueError("positive reference_weight requires reference")
        values = np.asarray(host(reference), dtype=np.float64).ravel()
        normal[np.diag_indices(n)] += penalty
        rhs += penalty * values
    if constraints is not None:
        matrix = _matrix_rows(constraints)
        row_weights = np.asarray(constraints.weights, dtype=np.float64)
        targets = np.asarray(constraints.targets, dtype=np.float64)
        groups = np.asarray(constraints.groups, dtype=np.int64)
        center = np.diag(row_weights)
        for group in np.unique(groups[groups >= 0]):
            members = np.flatnonzero(groups == group)
            mass = row_weights[members]
            total = mass.sum()
            if total > 0:
                center[np.ix_(members, members)] -= np.outer(mass, mass) / total
        dense = matrix.toarray()
        normal += dense.T @ center @ dense
        rhs += dense.T @ center @ targets
    return normal, rhs


def dense_field_solution(
    target,
    weights,
    spacing,
    *,
    pairs=None,
    lam=3.0,
    fixed=None,
    reference=None,
    reference_weight=0.0,
    constraints=None,
):
    normal, rhs = dense_field_operator(
        target,
        weights,
        spacing,
        pairs=pairs,
        lam=lam,
        reference=reference,
        reference_weight=reference_weight,
        constraints=constraints,
    )
    shape = np.asarray(host(weights)).shape
    pins = (
        np.full(shape, np.nan)
        if fixed is None
        else np.array(host(fixed), dtype=np.float64, copy=True)
    )
    mask = np.isfinite(pins.ravel())
    result = np.zeros(pins.size, dtype=np.float64)
    result[mask] = pins.ravel()[mask]
    free = ~mask
    if free.any():
        pinned = np.flatnonzero(mask)
        reduced_rhs = rhs[free] - (
            normal[np.ix_(free, pinned)] @ result[pinned] if pinned.size else 0
        )
        result[free] = np.linalg.solve(normal[np.ix_(free, free)], reduced_rhs)
        scale = float(np.linalg.norm(reduced_rhs))
    else:
        scale = 1.0
    if scale == 0 or not math.isfinite(scale):
        scale = 1.0
    return result.reshape(shape), scale, normal, rhs, free


def field_residual(
    target, weights, spacing, constraints, values, fixed_mask, device=None
):
    normal, rhs = dense_field_operator(
        target, weights, spacing, constraints=constraints
    )
    result = rhs - normal @ np.asarray(values, dtype=np.float64).ravel()
    result[np.asarray(fixed_mask, dtype=bool).ravel()] = 0.0
    return result.reshape(np.asarray(values).shape)


def exact_residual_squared(target, weight, spacing, values, prescribed, constraints):
    shape = values.shape
    exact = lambda value: Fraction(float(value))
    x = list(map(exact, values.flat))
    residual = [Fraction(0) for _ in x]
    ids = np.arange(values.size).reshape(shape)
    for axis in range(3):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        component = target[..., 2 - axis].ravel()
        pitch = exact(spacing[2 - axis])
        for i, j in zip(ids[tuple(left)].flat, ids[tuple(right)].flat):
            w = (exact(weight.flat[i]) + exact(weight.flat[j])) / 2
            delta = (exact(component[i]) + exact(component[j])) * pitch / 2
            flux = w * (delta - (x[j] - x[i]))
            residual[i] -= flux
            residual[j] += flux
    if constraints is not None:
        factors = []
        groups = {}
        for nodes, coeff, w, t, group in zip(
            constraints._nodes,
            constraints._coeff,
            constraints._weights,
            constraints._targets,
            constraints._groups,
        ):
            if not w:
                continue
            terms = [(int(i), exact(c)) for i, c in zip(nodes, coeff) if c]
            misfit = exact(t) - sum((c * x[i] for i, c in terms), Fraction(0))
            w = exact(w)
            factors.append((terms, w, misfit, group))
            if group >= 0:
                mass, moment = groups.get(group, (0, 0))
                groups[group] = mass + w, moment + w * misfit
        centers = {group: moment / mass for group, (mass, moment) in groups.items()}
        for terms, w, misfit, group in factors:
            flux = w * (misfit - centers.get(group, 0))
            for i, c in terms:
                residual[i] += c * flux
    return sum(
        (r * r for r, anchor in zip(residual, prescribed.flat) if np.isnan(anchor)),
        Fraction(0),
    )


def sqrt_fraction(value):
    if not value:
        return 0.0
    power = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    scale = Fraction(2) ** power
    try:
        return math.ldexp(math.sqrt(float(value / (scale * scale))), power)
    except OverflowError:
        return None


def _prolongation_1d(n, factor):
    coarse = np.unique(np.append(np.arange(0, n, factor), n - 1))
    positions = np.arange(n)
    k = np.clip(
        np.searchsorted(coarse, positions, side="right") - 1,
        0,
        max(len(coarse) - 2, 0),
    )
    if len(coarse) == 1:
        return sp.csr_matrix(np.ones((n, 1)))
    a, c = coarse[k], coarse[k + 1]
    t = (positions - a) / (c - a)
    rows = np.concatenate([positions, positions])
    cols = np.concatenate([k, k + 1])
    vals = np.concatenate([1 - t, t])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, len(coarse)))


def trilinear_prolongation(shape, factor):
    pz, py, px = (_prolongation_1d(int(n), int(factor)) for n in shape)
    return sp.kron(pz, sp.kron(py, px), format="csr")


def assemble_free_operator(weights, mask, *, constraints=None, threads=None):
    weight = np.asarray(weights, dtype=np.float64)
    normal, _ = dense_field_operator(
        np.zeros((*weight.shape, 3)), weight, (1, 1, 1), constraints=constraints
    )
    fixed = np.asarray(mask, dtype=bool).ravel()
    if fixed.any():
        normal[fixed, :] = 0
        normal[:, fixed] = 0
        normal[fixed, fixed] = 1
    return sp.csr_matrix(normal)
