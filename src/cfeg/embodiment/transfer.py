"""Variable-candidate, device-agnostic adaptation with a frozen FBCCA teacher.

Neither the number of appearances of a target nor the recording index is a
candidate feature. The past is summarized by its signed spectral agreement.
"""

from __future__ import annotations
import numpy as np
from scipy.special import softmax
import torch
from torch import nn
from .signal import unit
from .tokens import fbcca_from_tokens

N_STATIC = 36
N_MEMORY = 32
N_TOTAL = N_STATIC + N_MEMORY


def encode(x):
    """Encode N x candidates x 165. The classifier never sees raw signed phase."""
    a = x[..., :160].reshape(*x.shape[:-1], 2, 5, 8, 2)
    harmonics = np.linalg.norm(a, axis=(-2, -1))
    coherent = np.linalg.norm(a.mean(-2), axis=-1) * np.sqrt(8.0)
    peak = np.sqrt((a * a).sum(-1).max(-1))
    concat = [
        np.log1p(12 * x[..., 160:]),
        np.arcsinh(harmonics / 4).reshape(*x.shape[:-1], 10),
        np.arcsinh(coherent / 4).reshape(*x.shape[:-1], 10),
        np.arcsinh(peak / 4).reshape(*x.shape[:-1], 10),
    ]
    teacher = fbcca_from_tokens(x).astype(np.float32) * 30
    static = np.concatenate([teacher[..., None]] + concat, axis=-1).astype(np.float32)
    # Signed, normalized first four harmonics in two spatial representations.
    vectors = unit(a[..., :4, :, :].reshape(*x.shape[:-1], 8, 16))
    picked = teacher.argmax(1)
    weight = softmax(teacher, axis=-1).max(-1) ** 2
    return static, vectors, picked, weight


def evidence(vectors, picked, weight, offset=None):
    if offset is not None:
        picked = (picked + offset) % vectors.shape[1]
    return picked, weight, vectors[np.arange(len(picked)), picked]


def prefix(x):
    result = np.zeros_like(x)
    np.cumsum(x[:-1], axis=0, out=result[1:])
    return result


def context(vectors, freq, feedback, *, prior=None, update=True):
    """Score observation t from 0..t-1. A prior explicitly costs labeled trials."""
    k = len(freq)
    kernel = np.exp(-0.5 * np.subtract.outer(freq, freq) ** 2).astype(np.float32)

    def accumulate(items):
        picked, w, chosen = items
        # One global and K local directions. The classifier sees only dot products.
        g = np.concatenate([np.ones((len(w), 1), np.float32), kernel[picked]], axis=1) * w[:, None]
        return g, g[..., None, None] * chosen[:, None]

    if update:
        g, h = accumulate(feedback)
        g = prefix(g)
        h = prefix(h)
    else:
        g = np.zeros((1, 1 + k), np.float32)
        h = np.zeros((1, 1 + k, 8, 16), np.float32)
    if prior is not None:
        pg, ph = accumulate(prior)
        g += pg.sum(0)
        h += ph.sum(0)
    gate = np.minimum(g[:, :1] / 3.0, 1.0)

    def match(profile, weights):
        mean = profile / weights[..., None, None].clip(1.0e-7)
        sim = np.einsum("tkhd,tkhd->tkh", vectors, mean)
        length = np.linalg.norm(mean, axis=-1)
        return sim, sim / length.clip(1.0e-7)

    gmean, gcos = match(h[:, :1], g[:, :1])
    lmean, lcos = match(h[:, 1:], g[:, 1:])
    features = np.concatenate([gmean, gcos, lmean, lcos], -1)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite past agreement")
    return features, gate


def heuristic(static, memory, gate):
    """Fixed rule with unit contribution per z-standardized evidence source."""
    from .protocol import zscore

    fb = zscore(static[..., 0])
    sim = memory[..., 24:27].mean(-1)
    return fb + gate * zscore(sim)


def mlp(dim):
    return nn.Sequential(
        nn.Linear(dim, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1)
    )


class ContextDecoder(nn.Module):
    """Two residuals can correct the teacher, with or without a client profile."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(N_STATIC))
        self.register_buffer("scale", torch.ones(N_STATIC))
        self.base = mlp(N_STATIC)
        self.personal = mlp(N_TOTAL)

    @torch.no_grad()
    def fit_moments(self, source):
        values = torch.cat([s.reshape(-1, N_STATIC) for s in source])
        self.center.copy_(values.mean(0))
        self.scale.copy_(values.std(0, unbiased=False).clamp_min(0.02))

    def forward(self, x, past, gate):
        norm = ((x - self.center) / self.scale).clamp(-8, 8)
        fixed = x[..., 0] + self.base(norm).squeeze(-1)
        delta = self.personal(torch.cat([norm, 4 * past], dim=-1)).squeeze(-1)
        return fixed, fixed + gate * delta
