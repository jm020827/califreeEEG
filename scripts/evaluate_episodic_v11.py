#!/usr/bin/env python3
"""All held-out device and cohort arms at equal target times. No selection."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import json
import numpy as np
import pandas as pd
import torch
from train_episodic_v11 import ALL, DEVICE, OUT, PLAN, SEEDS, SOURCE, directory, restore
from cfeg.embodiment.protocol import FREQ, arrays, folds, init_run, progress, sha, save
from cfeg.embodiment.episodic import kernel
from cfeg.embodiment.streaming import schedule
from cfeg.embodiment.transfer import encode
from stress_transfer_v9 import shifted

SMOOTH = kernel(torch.as_tensor(FREQ, dtype=torch.float32))
BUDGETS = (0, 12, 24, 48)


def load(arm, fold, test):
    ids = set((test + 1).tolist())
    nets = []
    for seed in SEEDS:
        d = directory(arm, seed, fold)
        users = json.loads((d / "users.json").read_text())
        if arm in DEVICE:
            settings = json.loads((d / "config.json").read_text())
            soft = directory("soft", seed, None)
            if settings["source_checkpoint"] != sha(soft / "best.pt"):
                raise ValueError("Source model identity")
            if set(json.loads((soft / "users.json").read_text())) != set(SOURCE):
                raise ValueError("Incorrect source cohort")
            if set(users) != set(DEVICE[arm]):
                raise ValueError("Incorrect commissioning sensor")
            for v in users.values():
                if ids & (set(v["train"]) | set(v["val"])) or ids != set(v["excluded"]):
                    raise ValueError("Test identity used")
        elif set(users) != set(SOURCE):
            raise ValueError("Zhu recordings were used")
        nets.append(restore(arm, seed, fold))
    return nets


def ordered(x, p):
    arr = x[p, 0].reshape(120, 12, 165)
    ix = np.stack([schedule(10, 104729 * p + 1931 * rep + 481214) for rep in range(10)])
    if not np.all(np.sort(ix, axis=1) == np.arange(120)[None]):
        raise ValueError("Overlapping support and queries")
    return arr, ix


def check(nets, x, v, pred):
    # Alter the future, including stimulus directions, and check that every
    # prefix prediction remains the same. Separately verify bounded-state inference.
    x2, v2 = x[:1].clone(), v[:1].clone()
    x2[:, 33:] = x2[:, 33:].flip(1)
    v2[:, 33:] = -v2[:, 33:]
    future = torch.stack([n(x2, v2, SMOOTH)[-1] for n in nets]).mean(0)
    if not torch.allclose(pred[:1, :33], future[:, :33], atol=2e-5, rtol=1e-5):
        raise ValueError("Future dependence")
    states = [None] * len(nets)
    decisions = []
    for t in range(72):
        now = []
        for i, n in enumerate(nets):
            a, states[i] = n.step(x[0, t], v[0, t], SMOOTH, states[i])
            now.append(a[-1])
        decisions.append(torch.stack(now).mean(0))
    s = torch.stack(decisions)
    err = (s - pred[0]).abs().max().item()
    if err > 5.0e-5:
        raise ValueError(f"Step observation error {err}")
    return int((s.argmax(-1) == pred[0].argmax(-1)).sum()), err


def participant(p, sources, nets):
    raw, ix = ordered(sources["clean"], p)
    lag = np.random.default_rng(68134 + p).uniform(-40, 40, 72)
    jitter = raw.copy()
    jitter[48:] = shifted(raw[48:], lag)
    pink = sources["pink5"][p, 0].reshape(120, 12, 165)
    rows = []
    matches = error = None
    for view, signal in [("clean", raw), ("pink5", pink), ("jitter40", jitter)]:
        z, vec, _, _ = encode(signal)
        for labels in BUDGETS if view == "clean" else (0,):
            seq = np.concatenate([ix[:, :labels], ix[:, 48:]], axis=1)
            known = torch.from_numpy(ix[:, :labels] % 12).long() if labels else None
            x, v = (torch.from_numpy(a[seq]) for a in (z, vec))
            allparts = [n(x, v, SMOOTH, known) for n in nets]
            fixed, one, two = [torch.stack(t) for t in zip(*allparts)]
            result = two.mean(0)
            if labels == 0 and not torch.equal(fixed[:, :, 0], two[:, :, 0]):
                raise ValueError("Contaminated first decision")
            if view == "clean" and not labels:
                matches, error = check(nets, x, v, result)
            truth = torch.from_numpy(ix[:, 48:] % 12)
            hit = result.argmax(-1) == truth

            def rate(a):
                return float(a.double().mean())

            r = {
                "subject": p + 1,
                "view": view,
                "prior": labels,
                "accuracy": rate(hit),
                "first": rate(hit[:, 0]),
                "first12": rate(hit[:, :12]),
                "last12": rate(hit[:, -12:]),
                "static": rate(fixed.mean(0).argmax(-1) == truth),
                "pass_one": rate(one.mean(0).argmax(-1) == truth),
            }
            r.update({f"seed_{s}": rate(a.argmax(-1) == truth) for s, a in zip(SEEDS, two)})
            rows.append(r)
    return rows, matches, error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ALL, required=True)
    arm = parser.parse_args().arm
    torch.set_num_threads(1)
    out = OUT / "evaluated" / arm
    out.mkdir(parents=True, exist_ok=True)
    groups = [(i if arm in DEVICE else None, test) for i, _, _, _, test in folds()]
    tasks = [(test, load(arm, i, test)) for i, test in groups]
    data = {v: arrays("token_" + v) for v in ("clean", "pink5")}
    records = []
    matches = total = 0
    errors = []
    cfg = {
        "arm": arm,
        "protocol": sha(PLAN),
        "orders": 10,
        "seeds": list(SEEDS),
        "dry_personal_labels": list(BUDGETS),
        "held": "new dry users",
    }
    with init_run(out, f"V11 | paired evaluation {arm}", cfg, "episodic-evaluation") as run:
        for test, nets in tasks:
            for p in test:
                rows, count, error = participant(int(p), data, nets)
                records.extend(rows)
                matches += count
                total += 72
                errors.append(error)
            progress(f"v11_score_{arm}", trials=total, matches=matches)
        df = pd.DataFrame(records)
        if (
            set(df.subject) != set(range(6, 103))
            or len(df) != 97 * 6
            or df.duplicated(["subject", "view", "prior"]).any()
        ):
            raise ValueError("Incomplete results")
        df.to_csv(out / "participants.csv", index=False)
        table = df.groupby(["view", "prior"]).mean(numeric_only=True).drop(columns="subject")
        table.to_csv(out / "means.csv")
        print(table.to_string())
        run.define_metric("prior_labels")
        run.define_metric("accuracy_pct/*", step_metric="prior_labels")
        for (view, k), row in table.iterrows():
            if view == "clean":
                run.log(
                    {
                        "prior_labels": int(k),
                        "accuracy_pct/online": row.accuracy * 100,
                        "accuracy_pct/one_pass": row.pass_one * 100,
                        "accuracy_pct/static": row.static * 100,
                    }
                )
            run.summary[f"stream/{view}/{k}"] = float(row.accuracy)
        meta = dict(
            people=97,
            matches=matches,
            decisions=total,
            max_error=max(errors),
            future_checks=len(errors),
            protocol=sha(PLAN),
        )
        run.summary.update(meta)
    save(out / "complete.json", meta)


if __name__ == "__main__":
    main()
