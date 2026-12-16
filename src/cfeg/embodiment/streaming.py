"""Prefix-only transfer. The device starts empty and observes no label."""

import numpy as np
from scipy.special import softmax
from .signal import unit
from .protocol import zscore

STRENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0)
THRESHOLDS = (0.0, 0.6, 0.9, 0.98)


def coordinates(tokens):
    return np.arcsinh(tokens[..., :48] / 2).astype(np.float32)


def schedule(nblocks, seed):
    rng = np.random.default_rng(seed)
    return (rng.random((nblocks, 12)).argsort(1) + 12 * np.arange(nblocks)[:, None]).ravel()


def kernel(sigma):
    diff = np.subtract.outer(np.arange(12), np.arange(12))
    return np.exp(-0.5 * (diff / sigma) ** 2).astype(np.float32)


def observation(responses, logits, population, mode, feedback=None, offsets=None):
    # Time indices are supplied by the evaluator, never input to the model.
    prob = softmax(logits, axis=-1)
    confidence = prob.max(-1)
    guessed = prob.argmax(-1)
    if mode == "sham":
        if offsets is None:
            raise ValueError("Supply random offsets independent of labels")
        guessed = (guessed + offsets) % 12
    elif mode == "supervised":
        if feedback is None:
            raise ValueError("Missing past supervised labels")
        guessed = feedback
        confidence = np.ones_like(confidence)
    elif mode != "pseudo":
        raise ValueError(mode)
    chosen = np.take_along_axis(responses, guessed[..., None, None], axis=-2)[..., 0, :]
    return guessed, confidence, chosen - population[guessed]


def prefix(states):
    # Prefix[t] excludes observation[t] even in the supervised feedback control.
    out = np.zeros_like(states)
    np.cumsum(states[:, :-1], axis=1, out=out[:, 1:])
    return out


def context(signals, population, obs, threshold, sigma, mode="stream"):
    idx, conf, residual = obs
    weight = (conf >= threshold).astype(np.float32)
    contribution = kernel(sigma)[idx] * weight[..., None]
    offset = contribution[..., None] * residual[..., None, :]
    if mode == "stream":
        total = prefix(contribution)
        change = prefix(offset)
        n = prefix(weight)
    elif mode == "prior":
        total = contribution.sum(1, keepdims=True)
        change = offset.sum(1, keepdims=True)
        n = weight.sum(1, keepdims=True)
    else:
        raise ValueError("Unknown context window")
    profile = population + change / (total[..., None] + (2.0 if sigma < 10 else 3.0))
    matched = (signals * unit(profile)).sum(-1)
    # No observations yet means exactly the base prediction, including ties.
    correction = zscore(matched) * np.minimum(n[..., None] / 3.0, 1.0)
    return correction, weight


def choose(cases, population):
    # Validation-only selection. Zero strength is an explicit fallback.
    result = []
    base = np.concatenate([c["base"] for c in cases])
    y = np.concatenate([c["target"] for c in cases])
    result.append((float((base.argmax(-1) == y).mean()), 0.0, 0.9, 2.0))
    for threshold in THRESHOLDS:
        for sigma in (2.0, 100.0):
            correction = np.concatenate(
                [context(c["query"], population, c["obs"], threshold, sigma)[0] for c in cases]
            )
            for strength in STRENGTHS:
                acc = float(((base + strength * correction).argmax(-1) == y).mean())
                result.append((acc, strength, threshold, sigma))
    return max(result, key=lambda row: row[0]), result
