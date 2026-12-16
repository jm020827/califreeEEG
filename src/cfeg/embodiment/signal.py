"""Per-record operations. No test-set normalization or adaptation."""

import numpy as np
from cfeg.baselines.fbcca import (
    apply_filterbank,
    filterbank_weights,
    make_filterbank,
    make_reference_signals,
)
from .protocol import FREQ

BANKS = make_filterbank()
WEIGHTS = filterbank_weights()


def remove_line(x):
    """Trial-local least squares. Four regressors allow slow drift at 50 Hz."""
    t = np.arange(x.shape[-1]) / 200.0
    r = np.stack((np.cos(100 * np.pi * t), np.sin(100 * np.pi * t)), axis=-1)
    q = np.linalg.qr(np.concatenate([r, r * (t - t.mean())[:, None]], axis=1))[0]
    y = x - (x @ q) @ q.T
    return ((y - y.mean(-1, keepdims=True)) / y.std(-1, keepdims=True).clip(1e-9)).clip(-15, 15)


def basis(freq=FREQ, samples=400, harmonics=5):
    refs = make_reference_signals(freq, 200, samples, harmonics).transpose(0, 2, 1)
    return np.linalg.qr(refs - refs.mean(1, keepdims=True))[0]


def transform(x):
    f = apply_filterbank(np.asarray(x, np.float64), BANKS)
    return f - f.mean(-1, keepdims=True)


def unit(a, axis=-1):
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-12)


def whiten(x):
    x = x.astype(np.float64, copy=False)
    cov = x @ x.swapaxes(-1, -2)
    vals, vec = np.linalg.eigh(cov)
    scale = 1.0 / np.sqrt(np.maximum(vals, 1e-20))
    scale[vals < np.maximum(1e-14, vals[..., -1:] * 1e-12)] = 0.0
    w = (vec * scale[..., None, :]) @ vec.swapaxes(-1, -2)
    return w @ x, w


def overlap(wave, reference):
    # batch, bands, channels, time -> batch, bands, target, channel, basis
    m, n, c, t = wave.shape
    f, _, h = reference.shape
    a = wave.reshape(-1, t) @ reference.transpose(1, 0, 2).reshape(t, -1)
    return a.reshape(m, n, c, f, h).transpose(0, 1, 3, 2, 4)


def maxsq(o):
    return np.linalg.eigvalsh(o @ o.swapaxes(-1, -2))[..., -1].clip(0, 1)


def scores(bands, reference):
    q, w = whiten(bands)
    ov = overlap(q, reference)
    rho2 = maxsq(ov)
    return np.einsum("b,nbf->nf", WEIGHTS, rho2), rho2, q, w, ov


def stress(x, seed, kind):
    rng = np.random.default_rng(seed)
    n, c, t = x.shape
    white = rng.standard_normal(x.shape)
    if kind == "pink5":
        freq = np.fft.rfftfreq(t, 1 / 200.0)
        shape = 1 / np.sqrt(freq.clip(1))
        shape[(freq < 6) | (freq > 90)] = 0
        noise = np.fft.irfft(np.fft.rfft(white, axis=-1) * shape, n=t, axis=-1)
        ratio = 10 ** (-5 / 20)
    elif kind == "contact":
        # Artificial one-channel interference, not a new real contact measurement.
        noise = white
        ratio = np.zeros((n, c, 1))
        valid = x.std(-1) > 1e-10
        channel = (rng.random((n, c)) * valid).argmax(1)
        ratio[np.arange(n), channel] = 10 ** (5 / 20)
    elif kind == "train":
        noise = white
        ratio = 10 ** (-rng.uniform(10, 20, size=(n, 1, 1)) / 20)
    else:
        raise ValueError(kind)
    noise -= noise.mean(-1, keepdims=True)
    y = x + noise / noise.std(-1, keepdims=True).clip(1e-8) * x.std(-1, keepdims=True) * ratio
    return ((y - y.mean(-1, keepdims=True)) / y.std(-1, keepdims=True).clip(1e-8)).clip(-15, 15)
