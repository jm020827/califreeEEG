#!/usr/bin/env python3
"""Measure the user's calibration cost at fixed query times for each held-out study."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import json
import numpy as np
import pandas as pd
import torch
from prepare_transfer_v9 import OUT as BASE, schedule_for, SENSORS
from evaluate_transfer_v9 import models, client, predict
from evaluate_openbmi_v9 import OUT as LEE, bank_tokens, lowbank, FREQ as LEE_FREQ
from cfeg.embodiment.protocol import REPO, init_run, save, sha, progress
from cfeg.embodiment.signal import remove_line
from cfeg.embodiment.transfer import encode, context, evidence

PLAN = REPO / "configs/experiments/embodiment_v9_cost_20261215.json"
OUT = BASE / "cost"
COST = json.loads(PLAN.read_text())["calibration_pool"]


def cases(sensor, p):
    if sensor == "lee":
        for s in (1, 2):
            with np.load(LEE / "windows" / f"p{p}_s{s}.npz") as a:
                values = np.concatenate([a["train"], a["test"]])
                y = np.concatenate([a["train_y"], a["test_y"]])
            x, v, t, w = encode(bank_tokens(remove_line(values), lowbank()))
            yield s, 0, LEE_FREQ, x, v, t, w, y, np.arange(200)
    else:
        c = client(sensor, p)
        for rep in range(10):
            idx = schedule_for(sensor, p, c["blocks"], rep)
            yield 1, rep, c["freq"], c["static"], c["vec"], c["top"], c["weight"], c["y"], idx


def score(sensor, p, nets):
    records = []
    n = COST[sensor]
    for s, rep, freq, x, v, t, w, truth, idx in cases(sensor, p):
        prior, q = idx[:n], idx[n:]
        if len(np.unique(idx)) != len(idx) or len(idx) != len(x) or not len(q):
            raise ValueError("Duplicate or missing observations")
        signals = v[q]
        obs = evidence(signals, t[q], w[q])

        def add(method, labels, exposure, values):
            correct = values.argmax(-1) == truth[q]
            records.append(
                {
                    "sensor": sensor,
                    "subject": p,
                    "session": s,
                    "order": rep,
                    "method": method,
                    "labels": labels,
                    "prior_windows": exposure,
                    "query": len(q),
                    "accuracy": float(correct.mean()),
                    "first": int(correct[0]),
                }
            )

        h, g = context(signals, freq, obs)
        frozen, stream, _ = predict(nets, x[q], h, g)
        add("frozen", 0, 0, frozen)
        add("online", 0, 0, stream)
        for k in (n // 4, n // 2, n):
            a = prior[:k]
            sup = evidence(v[a], truth[a], np.ones(k, np.float32))
            h, g = context(signals, freq, obs, prior=sup)
            add("online", k, k, predict(nets, x[q], h, g)[1])
        h, g = context(signals, freq, obs, prior=sup, update=False)
        add("frozen", n, n, predict(nets, x[q], h, g)[1])
        hidden = evidence(v[prior], t[prior], w[prior])
        h, g = context(signals, freq, obs, prior=hidden)
        add("unlabeled_prior", 0, n, predict(nets, x[q], h, g)[1])
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor", required=True, choices=(*SENSORS, "lee"))
    sensor = parser.parse_args().sensor
    torch.set_num_threads(1)
    out = OUT / sensor
    out.mkdir(exist_ok=True, parents=True)
    nets = models(sensor.split("_")[0])
    ids = (
        list(range(1, 55))
        if sensor == "lee"
        else json.loads((BASE / "source_split.json").read_text())[sensor]["all"]
    )
    if sensor.startswith("zhu"):
        ids = [p for p in ids if p > 5]
    with init_run(
        out,
        f"V9 | cost at identical query times | {sensor}",
        {"held_out": sensor, "protocol": sha(PLAN), "max_prior": COST[sensor]},
        "calibration-cost",
    ) as run:
        rows = []
        for j, p in enumerate(ids):
            rows.extend(score(sensor, p, nets))
            if (j + 1) % 10 == 0:
                progress(f"cost_{sensor}", users=j + 1)
        df = pd.DataFrame(rows)
        df.to_csv(out / "orders.csv", index=False)
        by = ["sensor", "method", "labels", "prior_windows", "query"]
        people = df.groupby(by + ["subject"], as_index=False)[["accuracy", "first"]].mean()
        people.to_csv(out / "participants.csv", index=False)
        result = people.groupby(by).accuracy.mean()
        result.to_csv(out / "means.csv")
        print(result.to_string())
        for (_, m, k, n, t), v in result.items():
            run.summary[f"accuracy/{m}/{k}"] = float(v)
            if m == "online":
                run.log({"labels": k, "accuracy/stream": float(v)})
    save(
        out / "complete.json",
        {"people": len(ids), "queries": len(ids) * int(t) * (2 if sensor == "lee" else 1)},
    )


if __name__ == "__main__":
    main()
