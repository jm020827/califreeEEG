"""Preserve relative channel phase when stimulus timing is uncertain."""

from __future__ import annotations

import numpy as np
import torch
from .transfer import ContextDecoder, mlp, N_STATIC, N_MEMORY, prefix, evidence, context

VARIANTS = (
    "signed_clean",
    "signed_jitter",
    "signed_noise",
    "signed_both",
    "dual_clean",
    "dual_both",
    "relative_only",
)
VIEWS = ("clean", "jitter", "noise", "both")


def rotate(vectors, freq, delay_seconds):
    """Change reference phase of both spatial views by h * f * delay."""
    a = vectors.reshape(len(vectors), len(freq), 2, 4, 8, 2)
    phase = (
        2 * np.pi * delay_seconds[:, None, None] * freq[None, :, None] * np.arange(1, 5)[None, None]
    )
    c, s = np.cos(phase)[:, :, None, :, None], np.sin(phase)[:, :, None, :, None]
    x, y = a[..., 0], a[..., 1]
    return (
        np.stack([c * x - s * y, s * x + c * y], axis=-1).reshape(vectors.shape).astype(np.float32)
    )


def relative(v):
    # z times conjugate(mean channel phasor), normalized by its magnitude.
    # Any common rotation of a harmonic cancels from this representation.
    a = v.reshape(*v.shape[:-1], 8, 2)
    r = a.sum(-2, keepdims=True)
    r = r / np.linalg.norm(r, axis=-1, keepdims=True).clip(1.0e-7)
    x, y = a[..., 0], a[..., 1]
    c, s = r[..., 0], r[..., 1]
    return np.stack([c * x + s * y, c * y - s * x], axis=-1).reshape(v.shape)


def reliability(feedback, prior=None):
    # Weighted pairwise vector agreement. The self products are subtracted
    # so a one-trial estimate does not appear perfectly consistent.
    _, w, chosen = feedback
    total = prefix(w)
    mass = prefix(w**2)
    steer = prefix(chosen * w[:, None, None])
    if prior is not None:
        _, u, d = prior
        total += u.sum()
        mass += (u**2).sum()
        steer += (u[:, None, None] * d).sum(0)
    num = (steer**2).sum(-1) - mass[:, None]
    denom = (total**2 - mass)[:, None]
    return (num / (denom + 1.0)).clip(-1, 1)


def dual_history(vectors, freq, guess, w, known=None):
    earlier = er = None
    if known is not None:
        a, labels = known
        ones = np.ones(len(labels), np.float32)
        earlier = evidence(a, labels, ones)
        er = evidence(relative(a), labels, ones)
    o = evidence(vectors, guess, w)
    signed, gate = context(vectors, freq, o, prior=earlier)
    u = relative(vectors)
    aligned, _ = context(u, freq, evidence(u, guess, w), prior=er)
    agree = reliability(o, earlier)
    features = np.concatenate(
        [signed, aligned, np.broadcast_to(agree[:, None, :], signed.shape[:-1] + (8,))], -1
    )
    return features, gate


class ReliableDecoder(ContextDecoder):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        if variant.startswith("dual"):
            self.personal = mlp(N_STATIC + N_MEMORY * 2 + 8)

    def forward(self, x, past, gate):
        if self.variant.startswith("signed"):
            past = past[..., :N_MEMORY]
        elif self.variant == "relative_only":
            past = past[..., N_MEMORY : 2 * N_MEMORY]
        return super().forward(x, past, gate)
