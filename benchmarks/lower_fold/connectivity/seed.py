import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def lap(q, k, ne, alpha=0, prior=None):
    m = len(k)
    ind = np.full(len(q), m, "i4")
    ind[k] = np.arange(m)
    nb = np.where(ne < 0, m, ind[ne])
    u, v = np.where(nb != m)
    rhs = (q[ne] * ((nb == m) & (ne >= 0))[..., None]).sum(1)
    s = coo_matrix((np.ones(len(u)), (u, nb[u, v])), shape=(m, m)).tocsc()
    return spsolve(
        diags((ne >= 0).sum(1) + alpha, format="csc", dtype=float) - s,
        rhs + (0 if prior is None else alpha * prior),
    )


def grad(p, res):
    return np.stack([(res(p + d) - res(p - d)) / 2 for d in np.eye(3)], axis=1)


def clip(v, lim):
    return v * np.minimum(
        1, lim / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-6)
    )


def newton(q, res, goal=0, steps=8):
    p = q.copy().astype("f8")
    for i in range(steps):
        g = grad(p, res)
        p -= clip(
            ((res(p) - goal) / np.maximum((g * g).sum(1), 0.0004))[:, None] * g, 3
        )
    return p
