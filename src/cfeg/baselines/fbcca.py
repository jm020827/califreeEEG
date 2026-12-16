"""CCA and filter-bank CCA, replacing an unused first-channel correlation stub.

Filter specification: SSVEP Analysis Toolbox benchmarkpreprocess. The upper
stopband is explicitly below Nyquist for the project's 200 Hz input.
https://ssvep-analysis-toolbox.readthedocs.io/en/latest/API_pages/API_util.html
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def make_reference_signals(freqs, sfreq, n_samples, n_harmonics=5):
    frequencies = np.asarray(freqs, dtype=float)
    if np.any(frequencies <= 0) or frequencies.max() * n_harmonics >= sfreq / 2:
        raise ValueError("All reference harmonics must lie strictly below Nyquist")
    t = np.arange(n_samples, dtype=float) / sfreq
    return np.asarray(
        [
            [
                fn(2 * np.pi * h * freq * t)
                for h in range(1, n_harmonics + 1)
                for fn in (np.sin, np.cos)
            ]
            for freq in frequencies
        ]
    )


def _basis(x):
    x = np.asarray(x, dtype=float).T
    x = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > max(float(s.max(initial=0)), 1e-12) * 1e-8]


def cca_score(x, ref):
    left, right = _basis(x), _basis(ref)
    if not left.shape[1] or not right.shape[1]:
        return 0.0
    return float(np.linalg.svd(left.T @ right, compute_uv=False)[0])


def make_filterbank(sfreq=200.0, n_bands=5):
    upper_stop = min(100.0, sfreq / 2 - 1.0)
    if upper_stop <= 90.0:
        raise ValueError("Filter bank requires sample rate greater than 182 Hz")
    banks = []
    for i in range(1, n_bands + 1):
        if 8 * i >= 90:
            raise ValueError("Too many filter bands")
        order, critical = signal.cheb1ord([8 * i, 90], [8 * i - 2, upper_stop], 3, 40, fs=sfreq)
        banks.append(signal.cheby1(order, 0.5, critical, btype="bandpass", fs=sfreq, output="sos"))
    return banks


def filterbank_weights(n_bands=5):
    return np.arange(1, n_bands + 1, dtype=float) ** -1.25 + 0.25


def apply_filterbank(x, banks):
    return np.stack([signal.sosfiltfilt(sos, x, axis=-1) for sos in banks], axis=-3)


def predict_fbcca(x, freqs, sfreq, filterbank=None):
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("Expected channels by time")
    banks = make_filterbank(sfreq) if filterbank is None else filterbank
    refs = make_reference_signals(freqs, sfreq, x.shape[-1])
    filtered = apply_filterbank(x, banks)
    correlations = np.array([[cca_score(band, ref) for ref in refs] for band in filtered])
    scores = filterbank_weights(len(banks)) @ correlations**2
    return int(scores.argmax()), scores
