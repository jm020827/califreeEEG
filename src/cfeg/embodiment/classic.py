"""Individual and population decoders for exactly the same unlabeled query."""

import numpy as np
from scipy.linalg import eigh
from .signal import WEIGHTS, basis, whiten, maxsq, unit
from .protocol import zscore

REF = basis()
REG = (0.0, 0.1, 0.5)


def trca_filters(trials, reg):
    """[repetitions, targets, bands, channels, time], centered within trial.
    Sum of ordered cross-trial products = outer(sum) - sum(outer).
    Largest algebraic eigenvalue maximizes reproducibility, not absolute power.
    """
    if len(trials) < 2:
        raise ValueError("TRCA requires repeats")
    x = trials.astype(np.float64, copy=False)
    total = x.sum(axis=0)
    q = (x @ x.swapaxes(-1, -2)).sum(0)
    s = total @ total.swapaxes(-1, -2) - q
    n = q.shape[-1]
    q = (
        q
        + np.eye(n)
        * (reg + 1.0e-8)
        * np.maximum(q.trace(axis1=-2, axis2=-1) / n, 1.0e-10)[..., None, None]
    )
    # A single batched solve for the leading generalized eigenvectors.
    inv = np.linalg.inv(np.linalg.cholesky(q))
    v = np.linalg.eigh(inv @ s @ inv.swapaxes(-1, -2))[1][..., -1:]
    return (inv.swapaxes(-1, -2) @ v)[..., 0].transpose(1, 2, 0)


def trca_score(query, template, filters):
    def project(a):
        r = filters.transpose(0, 2, 1) @ a
        return unit(r.reshape(*r.shape[:2], -1))

    trial, model = project(query), project(template)
    return sum(w * (trial[:, j] @ model[:, j].T) for j, w in enumerate(WEIGHTS))


def trca_reference(trials, query):
    """Independent explicit implementation of the paired-product and correlation
    definitions in mnakanishi/TRCA-SSVEP. Input uses project bands + centering.
    This is a Python equation check, not a MATLAB or published-number replication.
    """
    out = np.zeros((len(query), trials.shape[1]))
    for b, weight in enumerate(WEIGHTS):
        filters = []
        for cls in range(trials.shape[1]):
            x = trials[:, cls, b].astype(float)
            s = sum(a @ c.T for i, a in enumerate(x) for j, c in enumerate(x) if i != j)
            z = np.concatenate(list(x), axis=1)
            q = z @ z.T
            q += 1.0e-8 * np.eye(len(q)) * max(np.trace(q) / len(q), 1.0e-10)
            filters.append(eigh(s, q)[1][:, -1])
        w = np.stack(filters)
        t = trials[:, :, b].astype(float).mean(0)
        for i, y in enumerate(query[:, b]):
            for j, a in enumerate(t):
                out[i, j] += weight * np.corrcoef((w @ y).ravel(), (w @ a).ravel())[0, 1]
    return out


def template_cca(x, templates):
    tx = whiten(x - x.mean(-1, keepdims=True))[0]
    ty = whiten(templates - templates.mean(-1, keepdims=True))[0]
    r = tx[:, None] @ ty.swapaxes(-1, -2)[None]
    return np.sqrt(maxsq(r))


def template_wave(template, ref=REF):
    """CCA projection of each labeled template onto its known sine/cosine span."""
    u = whiten(template)[0]
    o = u @ ref[:, None]
    a = np.linalg.eigh(o @ o.swapaxes(-1, -2))[1][..., -1]
    return unit((a[..., None, :] @ u)[..., 0, :])


def ls_corr(q, signals):
    """Squared correlation with a fitted projection, via projection onto row span."""
    return np.stack([((q[:, b] @ signals[:, b].T) ** 2).sum(1) for b in range(q.shape[1])], 1)


def et_fbcca(q, template, rho, direction):
    # Zhu et al. sec 3.6. Four subbands. LS matches the CCA-filtered support
    # waveform to the query. Its in-sample r1 is nonnegative. rho contains r2^2.
    exponent = 2.0 if direction == "wet_to_dry" else 1.75
    weights = np.arange(1, 5) ** (-exponent) + 0.25
    r1sq = ls_corr(q, template_wave(template))
    return np.einsum("b,nbf->nf", weights, (r1sq + rho)[:, :4])


def classical_choices(rows, budget):
    """rows maps method keys to [people, trials, candidates] scores."""
    a = rows["fbcca"]
    yield "fbcca", a
    if not budget:
        return
    for w in (0.25, 0.5, 1.0):
        yield f"template_cca_w{w}", zscore(a) + w * zscore(rows[f"template{budget}"])
    if budget >= 24:
        for reg in REG:
            t = rows[f"trca{budget}_r{reg}"]
            yield f"trca_r{reg}", t
            for w in (0.25, 0.5, 1.0, 2.0):
                yield f"fusion_r{reg}_w{w}", zscore(a) + w * zscore(t)
