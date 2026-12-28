import numpy as np
from scipy.optimize import minimize

from seed import grad


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def optimize(base, k, t0, prior, b, res, anchor=None, weight=1.0, steps=64):
    g0 = np.unique(t0)
    ia = np.searchsorted(g0, t0)
    ix = np.searchsorted(g0, k)
    g = base[g0].copy()

    def reduce(a, i):
        return np.stack(
            [np.bincount(i, weights=v, minlength=len(g0)) for v in a.T], axis=-1
        )

    def vec(a):
        return (a * a).sum(1)

    for weight_area in [3, 22, 110]:
        g[ix] = b
        faces = g[ia]
        normal = unit(grad(faces.mean(1), res))
        # Use a modest area floor scaled by typical XYZ density, NE-SW triangles.
        u = faces[:, 1] - faces[:, 0]
        v = faces[:, 2] - faces[:, 0]
        threshold = 0.24 * max(
            0.14, min(1, np.median(np.linalg.norm(np.cross(u, v), axis=1)))
        )

        def fun(w, weight_area=weight_area, normal=normal, threshold=threshold):
            p = w.reshape(-1, 3)
            g[ix] = p
            origin = g[ia[:, 0]]
            u = g[ia[:, 1]] - origin
            v = g[ia[:, 2]] - origin
            # Metric prior and membrane regularization
            expo = 0.18
            value = expo * ((u * u + v * v).sum())
            du = expo * u
            dv = expo * v
            for lam, edge, length, au, av in (
                (0.18, u, 1, 1, 0),
                (0.18, v, 1, 0, 1),
                (0.11, v - u, 2**0.5, -1, 1),
            ):
                mag = np.sqrt(vec(edge) + 1e-6)
                err = mag - length
                value += lam * (err @ err)
                de = edge * (lam * err / mag)[:, None]
                du += au * de
                dv += av * de
            if anchor is not None:
                # Hinge on the smaller XYZ singular value to avoid needle triangles.
                phi = 0.5 * np.arctan2(2 * (u * v).sum(1), vec(u) - vec(v))
                cu, cv = -np.sin(phi), np.cos(phi)
                vecmin = cu[:, None] * u + cv[:, None] * v
                sigma = np.sqrt(vec(vecmin) + 1.0e-12)
                gap = np.minimum(sigma - 0.62, 0)
                penalty = weight_area * 0.55
                value += penalty * (gap @ gap)
                force = (penalty * gap / sigma)[:, None] * vecmin
                du += cu[:, None] * force
                dv += cv[:, None] * force
            area = (np.cross(u, v) * normal).sum(1)
            neg = np.minimum(area - threshold, 0)
            value += weight_area * (neg @ neg)
            f = normal * (neg * weight_area)[:, None]
            du += np.cross(v, f)
            dv += np.cross(f, u)
            der = (
                reduce(du, ia[:, 1]) + reduce(dv, ia[:, 2]) - reduce(du + dv, ia[:, 0])
            )[ix]
            delta = p - prior
            value += 0.012 * (delta * delta).sum()
            der += 0.012 * delta
            field = res(p)
            value += weight * (field @ field)
            der += weight * field[:, None] * grad(p, res)
            if anchor is not None:
                center, nb, wt = anchor
                dist = np.sum((p - center) * nb, axis=1)
                value += np.sum(wt * dist**2)
                der += (wt * dist)[:, None] * nb
            return value, 2 * der.ravel()

        sol = minimize(
            fun,
            b.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": steps, "ftol": 1e-8, "maxcor": 7, "maxls": 9},
        )
        b = sol.x.reshape(-1, 3)
    return b
