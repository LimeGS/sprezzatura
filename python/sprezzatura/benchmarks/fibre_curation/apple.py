"""Optional FP32 Apple GPU adapter for the pinned WSM v3 benchmark.

Mirror engine/src/nn/{backbone,surface,layers}.cpp on one NDHWC cube.
Only band and phase are used. This local adapter has no SDK runtime role.
"""

import math
import subprocess
from pathlib import Path

import mlx.core as m
import numpy as np

W: dict[str, m.array] = {}


def load(reader: Path, checkpoint: Path) -> None:
    """Stream averaged tensors from the native checked loader."""
    m.set_cache_limit(900 * 1024 * 1024)
    weights = {}
    with subprocess.Popen(
        [reader.resolve(), checkpoint], stdout=subprocess.PIPE
    ) as process:
        assert process.stdout is not None
        for line in iter(process.stdout.readline, b""):
            key, *sizes = line.decode("ascii").split()
            shape = tuple(map(int, sizes))
            a = np.frombuffer(process.stdout.read(math.prod(shape) * 4), "<f4").reshape(
                shape
            )
            weights[key] = m.array(
                a.transpose(0, 2, 3, 4, 1).copy() if a.ndim == 5 else a
            )
        if process.wait() or not weights:
            raise ValueError("invalid WSM checkpoint")
    W.clear()
    W.update(weights)


def conv(x, k, st=1):
    w = W[k + ".weight"]
    c = w.shape[1]
    if c > 1:
        # Stack the three slices as channels to bound temporary Metal allocations.
        d = x.shape[1]
        a = m.pad(x[0], [(1, 1), (0, 0), (0, 0), (0, 0)])
        w = w.transpose(0, 2, 3, 1, 4).reshape(w.shape[0], c, c, -1)
        out = []
        step = max(4, min(d, (8000000 // (d * d * x.shape[-1])) // 2 * 2))
        for j in range(0, d, step):
            y = m.concatenate(
                [a[j + i : min(j + step, d) + i : st] for i in range(3)], axis=-1
            )
            z = m.conv2d(y, w, stride=st, padding=1)
            out.append(z)
            if step < d:
                m.eval(z)
        v = m.concatenate(out, axis=0)[None]
    else:
        v = x @ w[:, 0, 0, 0].T
    return v + W.get(k + ".bias", 0)


def ln(x, k):
    return m.fast.layer_norm(x, W[k + ".weight"], W[k + ".bias"], 1e-5)


def silu(x):
    return m.sigmoid(x) * x


def gn(x, k):
    a = x.reshape(-1, 8, x.shape[-1] // 8)
    z = a - m.mean(a, axis=(0, 2), keepdims=True)
    return (z * m.rsqrt((z * z).mean(axis=(0, 2), keepdims=True) + 1e-5)).reshape(
        x.shape
    ) * W[k + ".weight"] + W[k + ".bias"]


def proj(x, k):
    return silu(gn(conv(x, k + ".0"), k + ".1"))


def rb(x, k):
    z = silu(gn(conv(x, k + ".first"), k + ".norm_first"))
    return silu(
        gn(conv(z, k + ".second"), k + ".norm_second")
        + (conv(x, k + ".skip") if k + ".skip.weight" in W else x)
    )


def pool(x, a=2):
    b = x.shape[1] // a
    return x.reshape(1, b, a, b, a, b, a, -1).mean(axis=(2, 4, 6))


def up(x, scale=2):
    if scale == 1:
        return x
    n = x.shape[1]
    t = m.clip((m.arange(int(n * scale)) + 0.5) / scale - 0.5, 0, n - 1)
    lo = m.floor(t)
    hi = m.ceil(t)
    for i in range(1, 4):
        u = t - lo
        u = u.reshape([1] * i + [-1] + [1] * (4 - i))
        x = (
            m.take(x, lo.astype(m.int32), axis=i) * (1 - u)
            + m.take(x, hi.astype(m.int32), axis=i) * u
        )
    return x


def lin(x, k):
    return x @ W[k + ".weight"].T + W.get(k + ".bias", 0)


def vit(x):
    # Compass rotary positions, DINOvol transformer blocks, and five prefix tokens.
    n = x.shape[1]
    ps = m.concatenate([W["backbone.cls_token"], W["backbone.reg_token"]], axis=1)
    x = m.concatenate([ps, x.reshape(1, n**3, 480)], axis=1)
    pos = (np.indices((n, n, n), dtype="f").reshape(3, -1).T + 0.5) / n * 2 - 1
    pos = m.array(np.pad(pos, ((ps.shape[1], 0), (0, 0))))
    o = np.arange(24, dtype="f")
    t = (2 * np.pi / 24 * o[:, None]) * o[None, :]
    hart = m.array((np.cos(t) + np.sin(t)) / np.float32(24**0.5))
    for j in range(10):
        k = f"backbone.blocks.{j}."
        r = W[k + "rope_embed.radii"]
        a = W[k + "rope_embed.angles"]
        p = a[..., 1]
        az = a[..., 0]
        d = m.stack(
            [r * m.sin(p) * m.cos(az), r * m.sin(p) * m.sin(az), r * m.cos(p)], axis=-1
        )
        v = (math.tau * (pos @ (hart @ d).transpose(0, 2, 1)))[None]
        co = m.cos(v)
        si = m.sin(v)

        def rot(z, nm, k=k, co=co, si=si):
            z = m.fast.rms_norm(z, W[k + "attn." + nm + "_norm.weight"], 1e-6)
            a, b = m.split(z, 2, axis=-1)
            return m.concatenate([a * co - b * si, b * co + a * si], axis=-1)

        q, key, value = (
            lin(ln(x, k + "norm1"), k + "attn.qkv")
            .reshape(1, -1, 3, 10, 48)
            .transpose(2, 0, 3, 1, 4)
        )
        q = rot(q, "q")
        key = rot(key, "k")
        out = m.fast.scaled_dot_product_attention(q, key, value, scale=48**-0.5)
        x = (
            x
            + lin(out.transpose(0, 2, 1, 3).reshape(1, -1, 480), k + "attn.proj")
            * W[k + "gamma_1"]
        )
        a, b = m.split(lin(ln(x, k + "norm2"), k + "mlp.fc1"), 2, axis=-1)
        x = x + lin(silu(a) * b, k + "mlp.fc2") * W[k + "gamma_2"]
        m.eval(x)
    return ln(x, "backbone.norm")[:, ps.shape[1] :].reshape(1, n, n, n, 480)


def predict(ct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if ct.shape not in ((160, 160, 160), (96, 96, 96)) or ct.dtype != np.uint8:
        raise ValueError("unexpected patch")
    a = ct.astype("f")
    fg = a > 0
    a[fg] = (a[fg] - a[fg].mean(dtype="d")) / max(1e-6, a[fg].std(dtype="d"))
    raw = m.array(fg.astype("f"))[None, ..., None]
    x0 = m.array(a)[None, ..., None]
    e = "backbone.down_projection."

    def unit(x, k, s=1):
        return ln(conv(x, k + ".conv", s), k + ".norm")

    x = m.maximum(unit(x0, e + "stem.convs.0"), 0)
    skips = []
    for level, n in enumerate([1, 2, 2, 1]):
        for i in range(n):
            k = e + f"stages.{level}.blocks.{i}."
            s = 2 if level and not i else 1
            y = unit(m.maximum(unit(x, k + "conv1", s), 0), k + "conv2")
            x = m.maximum(y + (unit(pool(x), k + "skip.1") if s == 2 else x), 0)
            m.eval(x)
        skips.append(x)
    tok = vit(conv(x, e + "final_proj"))
    d = "decoder."
    x = rb(rb(proj(tok, d + "tokens_proj"), d + "bottom1"), d + "bottom2")
    phi = conv(x, "heads.phi_24")
    for j, r in enumerate([24, 48, 96]):
        skip = skips[2 - j]
        if j == 2:
            skip = m.concatenate([skip, x0], axis=-1)
        x = rb(
            m.concatenate(
                [up(proj(x, d + f"proj_{r}")), proj(skip, d + f"skip{2 - j}_proj")],
                axis=-1,
            ),
            d + f"block_{2 * r}",
        )
        if j < 2:
            phi = up(phi) + conv(x, f"heads.delta_phi_{2 * r}")
        m.eval(x, phi)
    band = conv(x, "heads.band")
    bp = m.sigmoid(band)
    w = m.maximum(bp - 0.5, 0) ** 2
    phi = phi - phi.mean()
    base = up(phi)
    a = math.tau * base
    sh = m.where(
        w.sum() > 1e-4,
        m.arctan2((w * m.sin(a)).sum(), (w * m.cos(a)).sum()) / math.tau,
        0,
    )
    base -= sh
    phi -= sh
    z = ct.shape[0] // 16
    h = "heads.phasor."
    f = m.concatenate([w, bp, x0, m.ones_like(x0)], axis=-1)

    def demod(u):
        re = pool(u * m.cos(math.tau * base), z)
        im = pool(u * m.sin(math.tau * base), z)
        mag = m.sqrt(re * re + im * im + 1e-6)
        return [re / (mag + 0.05), im / (mag + 0.05), mag]

    g = np.array(pool(phi, z // 2))
    gr = m.array(
        np.concatenate(np.gradient(g, axis=(1, 2, 3)), axis=-1) * np.float32(16 / 24)
    )
    h0 = rb(
        m.concatenate(
            demod(f) + demod(conv(x, h + "ev_proj")) + [pool(f, z), gr, pool(raw, z)],
            axis=-1,
        ),
        h + "e0",
    )
    h1 = rb(pool(h0), h + "e1")
    # Match SurfaceNet::forward and Engine::center_mean in this checkout.
    h1 = h1 - h1.mean(axis=(1, 2, 3), keepdims=True)
    u0 = rb(m.concatenate([up(h1), h0], axis=-1), h + "u0")
    delta = 0.55 * m.tanh(conv(u0, h + "out_proj"))
    for i in range(1, 4):
        idx = m.arange(16)
        delta = (
            4 * delta
            + m.take(delta, m.maximum(idx - 1, 0), axis=i)
            + m.take(delta, m.minimum(idx + 1, 15), axis=i)
        ) / 6
    phase = base + up(up(delta, z // 2))
    m.eval(bp, phase, phi)
    return np.array(bp).squeeze(), np.array(phase).squeeze()
