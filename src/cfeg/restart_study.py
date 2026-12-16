"""Subject-episodic SSVEP controls without adding spectral logits to models.

The compact encoder is inspired by EEGNet (Lawhern et al., 2018), but uses
GroupNorm rather than batch statistics. Episodic prototype supervision follows
the metric-learning idea of Snell et al., 2017, applied to new *users*, not new
classes. This is not a reproduction of either paper's evaluation protocol.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

METHODS = ('R0_reve_linear', 'R1_reve_adapter', 'R2_reve_noise',
           'R3_reve_noise_consistency', 'B0_raw_supervised', 'B1_raw_episodic')
TRAIN_VIEWS = ('clean', 'gaussian', 'channel')
BUDGETS = (0, 5, 10, 20, 40, 80)


class ReveReadout(nn.Module):
    """Cached, frozen REVE electrode tokens; external adapter and linear head."""
    def __init__(self, use_adapter=True, channels=8, dimension=512, classes=40):
        super().__init__()
        self.head = nn.Linear(channels * dimension, classes)
        self.adapter = nn.Sequential(nn.Linear(dimension, 64), nn.GELU(),
                                     nn.Linear(64, dimension))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.use_adapter = use_adapter
        if not use_adapter:
            self.adapter.requires_grad_(False)

    def encode(self, x):
        return (x + self.adapter(x) if self.use_adapter else x).flatten(1)

    def forward(self, x):
        return self.head(self.encode(x))


class RawMetricEEG(nn.Module):
    """Train directly on 8x400 raw EEG; no REVE, CCA, FFT or harmonic scores."""
    def __init__(self, channels=8, classes=40):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, (1, 65), padding=(0, 32), bias=False),
            nn.GroupNorm(4, 8),
            nn.Conv2d(8, 16, (channels, 1), groups=8, bias=False),
            nn.GroupNorm(4, 16), nn.ELU(), nn.AvgPool2d((1, 4)),
            nn.Conv2d(16, 16, (1, 33), padding=(0, 16), groups=16, bias=False),
            nn.Conv2d(16, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Flatten(), nn.Linear(16 * 12, 128),
            nn.LayerNorm(128))
        self.head = nn.Linear(128, classes, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(2.3))

    def encode(self, x):
        return F.normalize(self.encoder(x[:, None]), dim=-1)

    def classify(self, embedding):
        return self.log_scale.clamp(0, 4).exp() * F.linear(
            embedding, F.normalize(self.head.weight, dim=-1))

    def forward(self, x):
        return self.classify(self.encode(x))


def make_model(method):
    if method not in METHODS:
        raise ValueError('Unknown method')
    return RawMetricEEG() if method.startswith('B') else ReveReadout(method != 'R0_reve_linear')


def episode_indices(labels, subjects, eligible, rng, classes=40):
    """Two disjoint trials/class from one source-training user."""
    eligible = np.asarray(eligible)
    person = rng.choice(np.unique(subjects[eligible]))
    pool = eligible[subjects[eligible] == person]
    support, query = [], []
    for label in range(classes):
        chosen = rng.choice(pool[labels[pool] == label], 2, replace=False)
        support.append(chosen[0]); query.append(chosen[1])
    return np.asarray(support), np.asarray(query)


def personal_partition(labels, rng, maximum=80):
    """Reserve 2/class; prefixes of a balanced random order give TOTAL budgets.

    Query is fixed across all budgets. Class scheduling is randomized without
    inspecting EEG or predictions. This is a balanced experimental support
    schedule, not a passive/naturally sampled calibration stream.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if maximum != 2 * len(classes):
        raise ValueError('This study reserves exactly two trials per class')
    selected = {}
    for label in classes:
        pool = np.flatnonzero(labels == label)
        if len(pool) < 3:
            raise ValueError('Insufficient query trials after reservation')
        selected[int(label)] = rng.choice(pool, 2, replace=False)
    support = np.asarray([selected[int(label)][round_]
                          for round_ in range(2) for label in rng.permutation(classes)])
    query = np.setdiff1d(np.arange(len(labels)), support)
    if set(support) & set(query) or len(np.unique(support)) != maximum:
        raise ValueError('Overlapping personal support/query')
    return support, query


def prototype_logits(query, support, labels, classes=40, scale=10.):
    """All classes must have a support for the source-training episode."""
    prototypes = torch.stack([support[labels == k].mean(0) for k in range(classes)])
    return scale * F.normalize(query, dim=-1) @ F.normalize(prototypes, dim=-1).T


def adapted_prototypes(global_centers, support, labels, prior_count):
    """Shrink observed personal classes toward source-training prototypes."""
    if prior_count <= 0:
        raise ValueError('Positive source prior count required')
    centers = global_centers.clone()
    for label in torch.unique(labels):
        values = F.normalize(support[labels == label], dim=-1)
        centers[label] = (prior_count * centers[label] + values.sum(0)) / (prior_count + len(values))
    return F.normalize(centers, dim=-1)


def noise_view(eeg, indices, kind='pink5', seed=20261208):
    """Unseen synthetic family, label-free and invariant to batch boundaries.

    Pink noise is added at 5 dB/channel before per-window normalization. It is
    never a model-selection/training view in this study. Not contact artifacts.
    """
    if kind != 'pink5':
        raise ValueError('Unknown held-out noise')
    x = np.asarray(eeg, np.float32)
    out = x.copy()
    frequency = np.fft.rfftfreq(x.shape[-1])
    shape = np.zeros_like(frequency)
    shape[1:] = 1 / np.sqrt(frequency[1:])
    for row, index in enumerate(indices):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(index)]))
        white = rng.normal(size=x[row].shape)
        noise = np.fft.irfft(np.fft.rfft(white, axis=-1) * shape, n=x.shape[-1], axis=-1)
        noise -= noise.mean(-1, keepdims=True)
        noise /= np.sqrt((noise**2).mean(-1, keepdims=True)).clip(1e-12)
        rms = np.sqrt((x[row]**2).mean(-1, keepdims=True))
        out[row] += noise * rms * 10**(-5/20)
    out -= out.mean(-1, keepdims=True)
    out /= out.std(-1, keepdims=True).clip(1e-12)
    return np.clip(out, -15, 15)


def select_calibration(validation_rows):
    """Select once from validation users, averaging dataset/user, then views.

    Held-out pink noise is forbidden here. Ties prefer no adaptation, fewer
    gradient steps, then a stronger source prototype prior.
    """
    import pandas as pd
    frame = pd.DataFrame(validation_rows)
    if frame.empty or not frame.part.eq('validation').all():
        raise ValueError('Calibration selection requires validation users only')
    if not set(frame.condition).issubset(TRAIN_VIEWS):
        raise ValueError('Held-out noise must not select calibration settings')
    result = {}
    for budget, group in frame.groupby('budget'):
        scores = group.groupby(['strategy', 'setting', 'dataset', 'condition']).accuracy.mean()
        scores = scores.groupby(['strategy', 'setting']).mean()
        best = scores.max()
        choices = [(strategy, float(setting)) for (strategy, setting), score in scores.items()
                   if abs(float(score - best)) < 1e-12]
        priority = {'none': 0, 'gradient': 1, 'prototype': 2}
        choice = min(choices, key=lambda p: (priority[p[0]], -p[1] if p[0] == 'prototype' else p[1]))
        result[int(budget)] = {'strategy': choice[0], 'setting': choice[1], 'validation_accuracy': float(best)}
    return result
