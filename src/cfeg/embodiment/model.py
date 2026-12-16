"""Learn candidate scores directly. Every test prediction receives a single record.
Sensor-specific stems share a trunk and a score head. During source training only,
an auxiliary decoder predicts the same person's response through the other device.
"""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .tokens import BASE_WIDTH, PHASE_WIDTH, WIDTH

METHODS = (
    "dry_only",
    "shared",
    "stems",
    "paired",
    "unmatched",
    "paired_noise",
    "no_cca",
    "bands_only",
    "shared_noise",
    "unmatched_noise",
    "stems_noise",
    "phase_only",
    "wet_only",
)
PRIMARY = "paired_noise"


def transforms(x):
    signed = torch.asinh(x[..., :BASE_WIDTH])
    bands = torch.log1p(12 * x[..., BASE_WIDTH:])
    return torch.cat([signed, bands], dim=-1)


class DeviceDecoder(nn.Module):
    def __init__(self, method, hidden=64):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.dual = method not in ("dry_only", "shared", "shared_noise", "bands_only", "wet_only")
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("std", torch.ones(WIDTH))
        # Shared initialization controls the effect of allocating distinct stems.
        self.dry = nn.Linear(WIDTH, hidden)
        self.wet = nn.Linear(WIDTH, hidden)
        self.wet.load_state_dict(self.dry.state_dict())
        self.wet.requires_grad_(self.dual)
        self.trunk = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 32),
            nn.GELU(),
        )
        self.score = nn.Linear(32, 1, bias=False)
        self.translation = nn.Linear(32, PHASE_WIDTH, bias=False)

    @torch.no_grad()
    def fit_moments(self, x):
        flat = transforms(x).reshape(-1, WIDTH)
        self.mean.copy_(flat.mean(0))
        self.std.copy_(flat.std(0, unbiased=False).clamp_min(0.02))

    def forward(self, x, e):
        z = ((transforms(x) - self.mean) / self.std).clamp(-8, 8)
        if self.method in ("no_cca", "phase_only"):
            z[..., BASE_WIDTH:] = 0
        if self.method == "bands_only":
            z[..., :BASE_WIDTH] = 0
        stem = self.dry(z)
        if self.dual:
            stem = torch.where(e[:, None, None].bool(), self.wet(z), stem)
        h = self.trunk(stem)
        return self.score(h).squeeze(-1), h

    def objective(self, x, e, y, other):
        logits, h = self(x, e)
        loss = F.cross_entropy(logits, y)
        align = logits.new_zeros(())
        if self.method in ("paired", "unmatched", "paired_noise", "unmatched_noise", "no_cca"):
            # Positive-candidate latent predicts the opposite electrode's average
            # phase/topography for that person and frequency, never a paired trial.
            positive = h[torch.arange(len(h), device=x.device), y]
            reconstruction = self.translation(positive)
            align = (1 - F.cosine_similarity(reconstruction, other, dim=-1)).mean()
        return loss + 0.8 * align, align
