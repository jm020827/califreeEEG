#!/usr/bin/env python3
"""How many labeled records does the same neural decoder really need?

A user's templates are latent context at inference. Signed harmonic coordinates
make different targets comparable. The residual from the population response
is smoothed over frequency or estimated from the paired training cohort.
"""

from _bootstrap import add_src_to_path

add_src_to_path()
import numpy as np
import pandas as pd
from cfeg.embodiment.protocol import ROOT, QUERY, arrays, folds, save, init_run, zscore, progress
from cfeg.embodiment.signal import unit
from cfeg.embodiment.classic import classical_choices

OUT = ROOT / "context"
BUDGETS = (0, 1, 3, 6, 12, 24, 48)
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0)
ORDER = [6, 1, 10, 3, 8, 5, 0, 11, 4, 9, 2, 7]


def response(x):
    # Signed electrode-referenced Fourier coefficients, first three harmonics.
    # 8 channels x 2 quadratures x 3. Other harmonics still available to V7.
    return np.arcsinh(x[..., :48] / 2).astype(np.float32)


def score(query, profile):
    return (unit(query) * unit(profile)[:, None, :, :]).sum(-1)


def feedback(target, mu, template, delta, k):
    freq = np.arange(12)
    labels = np.tile(ORDER, 4)[:k]
    x = template[:, np.arange(k) // 12, labels]
    residual = x - mu[None, labels]
    design = np.abs(freq[:, None] - labels[None, :])
    for name, sigma, prior in [
        ("specific", 0.01, 1.0),
        ("nearby", 2.0, 2.0),
        ("global", 100.0, 3.0),
    ]:
        kernel = np.exp(-0.5 * (design / sigma) ** 2)
        kernel = (kernel / (kernel.sum(-1, keepdims=True) + prior)).astype(np.float32)
        yield name, target[None] + kernel @ residual
    # Source-only feature-space Bayesian ridge. For each new person, explain
    # the observed responses as a mixture of source deviations, then carry the
    # weights to all candidate frequencies and to the other electrode.
    source, project = delta
    latent = source[:, labels].reshape(len(source), -1)
    gram = (latent @ latent.T) / len(source)
    scale = np.mean(gram.diagonal()) + 0.01
    for lam in (0.5, 3.0):
        transform = np.linalg.solve(
            gram + np.eye(len(gram)) * scale * lam, project.reshape(len(source), -1)
        )
        estimate = (residual.reshape(len(x), -1) @ latent.T / len(source)) @ transform
        yield (
            f"population_ridge_{lam}",
            target[None] + estimate.reshape(len(x), 12, -1).astype(np.float32),
        )


def choose(table, nv):
    acc = {k: float((v[:nv].argmax(-1) == QUERY).mean()) for k, v in table.items()}
    best = max(acc, key=acc.get)
    return table[best], best, acc[best]


def main():
    OUT.mkdir(exist_ok=True)
    x = arrays("token_clean")
    wet_first = arrays("wet_first")
    classical = dict(np.load(ROOT / "classic/scores.npz"))
    # Only the response at the known stimulus is used to construct a support
    # item. No block 5-10 personal labels are used for any model context.
    support = response(x[:, :, :4].diagonal(axis1=3, axis2=4).transpose(0, 1, 2, 4, 3))
    rows = []
    choices = []
    predictions = {}
    with init_run(
        OUT,
        "V7-C | shared response prior and 0-48 context sweep",
        {"labels": list(BUDGETS), "support_order": ORDER, "weights": list(WEIGHTS)},
        "personal",
    ) as run:
        for fold, seed, train, val, test in folds():
            oof = np.load(ROOT / "neural/paired_noise" / f"f{fold}" / "predictions.npz")
            if not np.array_equal(oof["val_ids"], val) or not np.array_equal(oof["test_ids"], test):
                raise ValueError("Mismatched subjects")
            subjects = np.r_[val, test]
            nv = len(val)
            neural = zscore(np.concatenate([oof["val_clean"], oof["test_clean"]])[:, 0])
            base = {k: v[subjects, 0] for k, v in classical.items()}
            fb = zscore(base["fbcca"])
            query = response(x[subjects, 0, 4:].reshape(len(subjects), 72, 12, -1))
            source = response(x[train].diagonal(axis1=3, axis2=4).transpose(0, 1, 2, 4, 3)).mean(2)
            mean = source.mean(0)
            diff = source - mean
            population = score(query, np.broadcast_to(mean[0], (len(subjects), 12, 48)))

            def record(name, k, profile, pred, selection):
                correct = pred[nv:].argmax(-1) == QUERY
                predictions[f"{fold}_{name}_{profile}_{k}"] = pred[nv:].argmax(-1)
                for p, row in zip(test, correct):
                    rows.append(
                        {
                            "fold": fold,
                            "subject": p + 1,
                            "method": name,
                            "profile": profile,
                            "budget": k,
                            "wet_first": bool(wet_first[p]),
                            "selected": selection,
                            "correct": int(row.sum()),
                            "accuracy": float(row.mean()),
                        }
                    )

            record("population", 0, "dry", population, "fixed")
            pool = {str(w): fb + w * zscore(population) for w in WEIGHTS}
            best, which, _ = choose(pool, nv)
            record("population_fbcca", 0, "dry", best, which)

            for e, profile in enumerate(["dry", "wet_history"]):
                for k in BUDGETS:
                    opts = {"no_personal": neural}
                    if k:
                        for key, t in feedback(
                            mean[0], mean[e], support[subjects, e], (diff[:, e], diff[:, 0]), k
                        ):
                            person = zscore(score(query, t))
                            for w in WEIGHTS[1:]:
                                opts[f"{key}_{w}"] = neural + w * person
                    pre, which, _ = choose(opts, nv)
                    record("V7_context", k, profile, pre, which)
                    if k >= 12:
                        if e == 0:
                            simple = dict(classical_choices(base, k))
                            calibrated = choose(simple, nv)[0]
                            if k >= 24:
                                real = {
                                    name: value
                                    for name, value in simple.items()
                                    if name.startswith("trca")
                                }
                                trca = choose(real, nv)[0]
                                for w in WEIGHTS[1:]:
                                    opts[f"trca_{w}"] = neural + w * zscore(trca)
                        else:
                            calibrated = base[f"et{k}"]
                        for w in WEIGHTS[1:]:
                            opts[f"reference_{w}"] = neural + w * zscore(calibrated)
                    pre, which, val_acc = choose(opts, nv)
                    choices.append(
                        {
                            "fold": fold,
                            "profile": profile,
                            "budget": k,
                            "chosen": which,
                            "val_accuracy": val_acc,
                        }
                    )
                    record("V7_personal", k, profile, pre, which)
            progress("context", fold=fold)
        save(OUT / "selected.json", choices)
        np.savez(OUT / "predictions.npz", **predictions)
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / "participants.csv", index=False)
        summary = frame.groupby(["method", "profile", "budget"]).accuracy.mean()
        summary.to_csv(OUT / "means.csv")
        for k in BUDGETS:
            run.log(
                {
                    "labels": k,
                    **{
                        f"accuracy/{key}/{prof}": v
                        for (key, prof, b), v in summary.items()
                        if b == k
                    },
                }
            )
        for (m, profile, k), a in summary.items():
            run.summary[f"{m}/{profile}/{k}"] = float(a)
        print(summary.to_string())
    save(OUT / "complete.json", {"subjects": 97, "budgets": BUDGETS})


if __name__ == "__main__":
    main()
