"""Convert any candidate set into physical harmonic coordinates without using y."""

import numpy as np
from .signal import basis, whiten, overlap, maxsq, WEIGHTS
from .protocol import FREQ

# [5 harmonics, 8 EEG channels, quadrature pair] twice + 5 band evidences.
PHASE_WIDTH = 80
BASE_WIDTH = 2 * PHASE_WIDTH
WIDTH = BASE_WIDTH + 5


def quadrature(frequencies, phases, t=400):
    phase = 2 * np.pi * frequencies[:, None] * np.arange(t)[None] / 200 + phases[:, None]
    a = phase[:, None, :] * np.arange(1, 6)[None, :, None]
    wave = np.stack([np.cos(a), np.sin(a)], axis=-1)
    return (wave - wave.mean(-2, keepdims=True)) * np.sqrt(2.0 / t)


def tokens(bands, frequencies=FREQ, phases=None, rho=None, w=None):
    # Choose one matched passband for each harmonic. Both branches use signed
    # components, not abs(FFT); quadrature sign survives cross-headband training.
    if phases is None:
        phases = np.arange(len(frequencies)) % 4 * np.pi / 2
    phase_ref = quadrature(frequencies, phases)
    n, nb, c, t = bands.shape
    if (nb, c, t) != (5, 8, 400):
        raise ValueError("Expected [5 banks,8 channels,400 samples]")
    if w is None:
        q, _ = whiten(bands)
    else:
        q = w @ bands
    if rho is None:
        rho = maxsq(overlap(q, basis(frequencies)))
    unit = bands / np.maximum(np.linalg.norm(bands, axis=-1, keepdims=True), 1e-10)
    signed = []
    for stream in (q, unit):
        vals = [overlap(stream[:, h : h + 1], phase_ref[:, h])[:, 0] for h in range(5)]
        signed.append(np.stack(vals, 2).reshape(n, len(frequencies), -1) * np.sqrt(t))
    x = np.concatenate(signed + [rho.transpose(0, 2, 1)], -1).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid spectral coordinates")
    return x


def fbcca_from_tokens(x):
    return x[..., BASE_WIDTH:] @ WEIGHTS
