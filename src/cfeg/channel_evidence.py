"""Channel-evidence reweighting without pretending channel scaling changes CCA."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from cfeg.baselines.fbcca import apply_filterbank, filterbank_weights, make_filterbank
from cfeg.decoder_diagnostics import ReferenceCCA


def standardize_scores(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)


class FilterBankEvidence(nn.Module):
    """Full multichannel FBCCA and per-channel squared projection evidence."""

    def __init__(self, frequencies, sfreq=200, n_times=400, n_bands=5):
        super().__init__()
        self.cca = ReferenceCCA(frequencies, sfreq, n_times, harmonics=5)
        self.banks = make_filterbank(sfreq, n_bands)
        self.register_buffer("band_weights", torch.tensor(filterbank_weights(n_bands)))

    @torch.no_grad()
    def forward(self, x):
        filtered = apply_filterbank(x.detach().cpu().double().numpy(), self.banks)
        combined = torch.zeros(
            len(x), self.cca.reference_q.shape[0], device=x.device, dtype=torch.float64
        )
        channel = torch.zeros(
            len(x), x.shape[1], self.cca.reference_q.shape[0], device=x.device, dtype=torch.float64
        )
        for band_index in range(len(self.banks)):
            band = torch.from_numpy(np.ascontiguousarray(filtered[:, band_index])).to(x.device)
            rho = self.cca(band).double()
            centered = band - band.mean(-1, keepdim=True)
            projection = torch.einsum("bct,ftk->bcfk", centered, self.cca.reference_q)
            explained = projection.square().sum(-1) / centered.square().sum(
                -1, keepdim=True
            ).clamp_min(1e-12)
            combined += self.band_weights[band_index] * rho.square()
            channel += self.band_weights[band_index] * explained
        return combined.float(), channel.float()


def quality_features(evidence):
    """Eight summaries per channel; no target labels or candidate index input."""
    sorted_scores = evidence.sort(dim=-1, descending=True).values
    probs = evidence.clamp_min(1e-8)
    probs = probs / probs.sum(-1, keepdim=True)
    return torch.stack(
        [
            evidence.mean(-1),
            evidence.std(-1, unbiased=False),
            sorted_scores[..., 0],
            sorted_scores[..., 1],
            sorted_scores[..., 0] - sorted_scores[..., 1],
            sorted_scores[..., -1],
            -(probs * probs.log()).sum(-1),
            (probs.square()).sum(-1),
        ],
        dim=-1,
    ).flatten(1)


class ChannelEvidenceGate(nn.Module):
    """FBCCA plus change from uniform to learned channel evidence.

    At zero-initialized gate output, predictions equal the FBCCA anchor.
    The correction coefficient is fixed across all learned ablations.
    Positive channel weighting is applied to scores, never to CCA's input.
    """

    def __init__(self, mode="adaptive", input_dim=64, channels=8, correction=0.5):
        super().__init__()
        self.mode = mode
        self.channels = channels
        self.correction = correction
        if mode == "static":
            self.channel_logits = nn.Parameter(torch.zeros(channels))
        elif mode == "adaptive":
            self.network = nn.Sequential(
                nn.Linear(input_dim, 32), nn.Tanh(), nn.Linear(32, channels)
            )
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)
        else:
            raise ValueError(mode)

    def forward(self, anchor, evidence, features):
        logits = (
            self.channel_logits.expand(len(anchor), -1)
            if self.mode == "static"
            else self.network(features)
        )
        weights = torch.softmax(logits, dim=-1)
        normalized = standardize_scores(evidence)
        delta = (weights[..., None] * normalized).sum(1) - normalized.mean(1)
        return standardize_scores(anchor) + self.correction * delta


def fixed_query_partition(labels, seed, maximum_support=2):
    """Nested k=0/1/2 support; query always excludes maximum reserved support."""
    rng = np.random.default_rng(seed)
    support = [[] for _ in range(maximum_support)]
    query = []
    for label in np.unique(labels):
        candidates = rng.permutation(np.flatnonzero(labels == label))
        if len(candidates) <= maximum_support:
            raise ValueError("Not enough trials to reserve support and an independent query")
        for k in range(maximum_support):
            support[k].append(candidates[k])
        query.extend(candidates[maximum_support:])
    return np.asarray(support, dtype=int), np.asarray(query, dtype=int)
