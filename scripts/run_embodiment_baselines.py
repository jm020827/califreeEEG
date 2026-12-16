#!/usr/bin/env python3
"""Independent calibration baselines, no adaptation to evaluation labels."""

from _bootstrap import add_src_to_path

add_src_to_path()
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from cfeg.embodiment.protocol import (
    ROOT,
    PREP,
    QUERY,
    BUDGETS,
    ELECTRODES,
    arrays,
    save,
    folds,
    progress,
    init_run,
)
from cfeg.embodiment.classic import (
    REG,
    trca_filters,
    trca_score,
    trca_reference,
    template_cca,
    et_fbcca,
    classical_choices,
)

OUT = ROOT / "classic"


def score_person(data, person):
    trials = data["bank"][person].astype(np.float64)
    raw = data["eeg"][person].astype(np.float64)
    device = []
    for e, kind in enumerate(ELECTRODES):
        query = trials[e, 4:].reshape(72, 5, 8, 400)
        q = data["white"][person, e, 4:].reshape(72, 5, 8, 8) @ query
        rho = data["rho2"][person, e, 4:].reshape(72, 5, 12)
        result = {"fbcca": data["fbcca"][person, e, 4:].reshape(72, 12)}
        for budget in (12, 24, 48):
            n = budget // 12
            support = trials[e, :n]
            result[f"template{budget}"] = template_cca(
                raw[e, 4:].reshape(72, 8, 400), raw[e, :n].mean(0)
            )
            result[f"et{budget}"] = et_fbcca(
                q, trials[1 - e, :n].mean(0), rho, ("wet_to_dry", "dry_to_wet")[e]
            )
            if n >= 2:
                for reg in REG:
                    result[f"trca{budget}_r{reg}"] = trca_score(
                        query, support.mean(0), trca_filters(support, reg)
                    )
        device.append(result)
    return {k: np.stack([d[k] for d in device]).astype(np.float32) for k in device[0]}


def val_acc(scores, indices):
    return float((scores[indices].argmax(-1) == QUERY).mean())


def select(scores, valid, budget):
    options = dict(classical_choices(scores, budget))
    acc = {k: val_acc(v, valid) for k, v in options.items()}
    best = max(acc, key=acc.get)
    return best, options[best], acc


def compute(run):
    data = {k: arrays(k) for k in ["bank", "white", "eeg", "rho2", "fbcca"]}
    t = data["bank"][0, 0, :4].astype(float)
    q = data["bank"][0, 0, 4].astype(float)
    a = trca_reference(t, q)
    b = trca_score(q, t.mean(0), trca_filters(t, 0.0))
    delta = np.max(abs(a - b))
    save(
        OUT / "algorithm_audit.json",
        {
            "source_person": 1,
            "max_correlation_error": float(delta),
            "explicit_vs_batched_predictions": int((a.argmax(-1) == b.argmax(-1)).sum()),
            "total": 12,
            "implementation": "Python sum of pairs and scipy generalized eigh against batched implementation. Project filter bank; not a byte-equivalent MATLAB reproduction.",
        },
    )
    if delta > 1e-6:
        raise ValueError("eTRCA equation disagreement")
    if (OUT / "scores.npz").exists():
        return dict(np.load(OUT / "scores.npz"))
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(lambda p: score_person(data, p), range(102)), 1):
            results.append(result)
            if not all(np.isfinite(a).all() for a in result.values()):
                raise ValueError("Non-finite baseline score")
            if i % 10 == 0 or i == 102:
                progress("classic", computed=i)
                run.log({"progress/participants": i})
    arrays_out = {k: np.stack([row[k] for row in results]) for k in results[0]}
    np.savez(OUT / "scores.npz", **arrays_out)
    return arrays_out


def main():
    if not (PREP / "ready.json").exists():
        raise RuntimeError("Prepare inputs first")
    OUT.mkdir(exist_ok=True)
    run = init_run(
        OUT,
        "V7-A | FBCCA, template, ensemble TRCA, electrode transfer",
        {"n": 102, "budgets": list(BUDGETS), "reg": list(REG)},
        "reference",
    )
    with run:
        data = compute(run)
        selections, rows, gates = [], [], []
        for legacy in (True, False):
            for fold, seed, _, valid, test in folds(legacy):
                for e, electrode in enumerate(ELECTRODES):
                    s = {k: v[:, e] for k, v in data.items()}
                    for budget in BUDGETS:
                        best, ch, acc = select(s, valid, budget)
                        selections.append(
                            {
                                "legacy": legacy,
                                "fold": fold,
                                "electrode": electrode,
                                "budget": budget,
                                "selection": best,
                                "validation_accuracy": acc,
                            }
                        )
                        if e == 0 and budget == 48:
                            delta = 100 * (acc[best] - acc["fbcca"])
                            gates.append(
                                {
                                    "legacy": legacy,
                                    "seed": seed,
                                    "val_method": best,
                                    "fbcca": acc["fbcca"],
                                    "personal": acc[best],
                                    "pp": delta,
                                    "pass": bool(delta >= 3),
                                }
                            )
                        if legacy:
                            continue
                        methods = {"conventional": ch}
                        if budget == 0:
                            methods["fbcca"] = s["fbcca"]
                        else:
                            methods["cross_electrode_ET"] = s[f"et{budget}"]
                            methods["template_fusion"] = dict(classical_choices(s, budget))[
                                max((key for key in acc if key.startswith("template")), key=acc.get)
                            ]
                        if budget >= 24:
                            key = max((key for key in acc if key.startswith("trca")), key=acc.get)
                            methods["ensemble_TRCA"] = dict(classical_choices(s, budget))[key]
                            key = max((key for key in acc if key.startswith("fusion")), key=acc.get)
                            methods["trca_fusion"] = dict(classical_choices(s, budget))[key]
                        for method, values in methods.items():
                            for p in test:
                                yhat = values[p].argmax(-1)
                                rows.append(
                                    {
                                        "fold": fold,
                                        "subject": p + 1,
                                        "electrode": electrode,
                                        "wet_first": bool(arrays("wet_first")[p]),
                                        "budget": budget,
                                        "method": method,
                                        "accuracy": float((yhat == QUERY).mean()),
                                        "correct": int((yhat == QUERY).sum()),
                                    }
                                )
        save(OUT / "selections.json", selections)
        save(OUT / "gate.json", gates)
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / "participants.csv", index=False)
        summary = frame.groupby(["electrode", "method", "budget"]).accuracy.mean()
        summary.to_csv(OUT / "means.csv")
        for (e, m, b), a in summary.items():
            run.summary[f"accuracy/{e}/{m}/{b}"] = float(a)
        print("Original V6 validation gates", gates[:5], flush=True)
        print(summary.to_string(), flush=True)
        progress("classic", complete=True)
    save(OUT / "complete.json", {"tested_users": 97, "reference_scores": True, "gate": gates[:5]})


if __name__ == "__main__":
    main()
