"""V11. Learn two successive causal estimates of an unseen user's response.

Each read is before its matching write. No query label, timestamp or target
schedule participates in either pass. A labeled prefix is an explicit cost.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .transfer import N_STATIC, mlp


def kernel(hz):
    d = hz[:, None] - hz[None, :]
    return torch.cat([torch.ones_like(d[:1]), torch.exp(-0.5 * d.square())], 0)


def before(x):
    """Exclusive cumulative sum on the trial axis."""
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1].cumsum(1)], 1)


class EpisodicDecoder(nn.Module):
    def __init__(self, mode="soft"):
        super().__init__()
        if mode not in ("hard", "soft"):
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer("center", torch.zeros(N_STATIC))
        self.register_buffer("scale", torch.ones(N_STATIC))
        self.static = mlp(N_STATIC)
        self.readout = mlp(N_STATIC + 32)
        self.physical = None

    def attach(self):
        """Train a protocol-specific projection with frozen shared weights."""
        self.requires_grad_(False)
        self.physical = nn.Sequential(
            nn.Linear(128, 48),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(48, 16),
            nn.GELU(),
            nn.Linear(16, 1, bias=False),
        )
        nn.init.zeros_(self.physical[-1].weight)
        return self

    def base(self, x, v):
        z = ((x - self.center) / self.scale).clamp(-8, 8)
        score = 0.6 * x[..., 0] + self.static(z).squeeze(-1)
        if self.physical is not None:
            score = score + self.physical(4 * v.flatten(-2)).squeeze(-1)
        return z, score

    def association(self, score, known=None):
        """Retain direction and probability mass for every candidate."""
        p = score.softmax(-1)
        mass, top = p.max(-1, keepdim=True)
        if self.mode == "hard":
            p = torch.zeros_like(p).scatter_(-1, top, 1.0)
        weights = p * mass.square()
        if known is not None:
            m = known.shape[1]
            if known.ndim != 2 or len(known) != len(score) or m >= score.shape[1]:
                raise ValueError("Only earlier calibration trials can be labeled")
            target = torch.zeros_like(weights[:, :m]).scatter_(-1, known[..., None], 1.0)
            weights = torch.cat([target, weights[:, m:]], 1)
        return weights

    def write(self, v, weights, smooth):
        # Joint sums of signal vectors and their weights at all candidate frequencies.
        joined = torch.cat((v.flatten(-2), torch.ones_like(weights[..., None])), -1)
        return smooth @ (joined * weights[..., None])

    def read(self, z, v, state):
        num = state[..., :-1].unflatten(-1, (8, 16))
        mass = state[..., -1:]
        features = []
        for part, w in (
            (num[..., :1, :, :], mass[..., :1, :]),
            (num[..., 1:, :, :], mass[..., 1:, :]),
        ):
            dot = (part * v).sum(-1)
            features.extend([dot / (w + 0.10), dot / (part.square().sum(-1) + 0.01).sqrt()])
        match = torch.cat(features, -1)
        gate = mass[..., :1, 0] / (mass[..., :1, 0] + 1.0)
        return self.readout(torch.cat([z, 4 * match], -1)).squeeze(-1) * gate

    def forward(self, x, v, smooth, known=None):
        """B x trials x candidates x channels. Results exclude any paid prefix."""
        z, fixed = self.base(x, v)
        stages = [fixed]
        for _ in range(2):
            old = self.association(stages[-1], known)
            state = before(self.write(v, old, smooth))
            stages.append(fixed + self.read(z, v, state))
        start = 0 if known is None else known.shape[1]
        return tuple(y[:, start:] for y in stages)

    @torch.inference_mode()
    def step(self, x, v, smooth, state, label=None):
        """One window. Both memories are bounded independently of session length."""
        if self.training or x.ndim != 2 or v.shape != (len(x), 8, 16):
            raise ValueError("Use eval() and a single window")
        if label is not None and not 0 <= int(label) < len(x):
            raise ValueError("Invalid calibration prior")
        z, fixed = self.base(x, v)
        if state is None:
            state = x.new_zeros((2, len(x) + 1, 129))
        stage = torch.stack([fixed + self.read(z, v, s) for s in state])
        writes = []
        for score in (fixed, stage[0]):
            p = self.association(score)
            if label is not None:
                p.zero_()
                p[int(label)] = 1.0
            writes.append(self.write(v, p, smooth))
        return (fixed, stage[0], stage[1]), state + torch.stack(writes)
