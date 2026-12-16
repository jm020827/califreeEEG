#!/usr/bin/env python3
"""No label calibration under additive noise, interference and phase errors."""

from _bootstrap import add_src_to_path

add_src_to_path()
import json
import numpy as np
import pandas as pd
import torch
from cfeg.embodiment.protocol import ROOT, REPO, FREQ, arrays, progress, init_run, sha, save
from cfeg.embodiment.transfer import encode, context, evidence, heuristic
from cfeg.embodiment.streaming import schedule
from evaluate_transfer_v9 import models, predict
from prepare_transfer_v9 import OUT as BASE

PLAN = REPO / "configs/experiments/embodiment_v9_stress_20261215.json"
OUT = BASE / "stress"


def shifted(tokens, ms):
    shifted = tokens.copy()
    a = shifted[..., :160].reshape(-1, 12, 2, 5, 8, 2)
    theta = (
        2 * np.pi * 0.001 * ms[:, None, None] * FREQ[None, :, None] * np.arange(1, 6)[None, None, :]
    )
    c = np.cos(theta)[:, :, None, :, None]
    s = np.sin(theta)[:, :, None, :, None]
    x, y = a[..., 0].copy(), a[..., 1].copy()
    a[..., 0] = x * c - y * s
    a[..., 1] = x * s + y * c
    return shifted


def features(data, p):
    x = {key: value[p, 0, 4:].reshape(72, 12, 165) for key, value in data.items()}
    rng = np.random.default_rng(68134 + p)
    # Nested severity using the same per-trial perturbation directions.
    lag = rng.uniform(-1, 1, 72)
    x["delay20"] = shifted(x["clean"], np.full(72, 20.0))
    for ms in (10, 20, 40):
        x[f"jitter{ms}"] = shifted(x["clean"], lag * ms)
    return {key: encode(xx) for key, xx in x.items()}


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    data = {view: arrays(f"token_{view}") for view in ("clean", "pink5", "contact")}
    data["unfiltered"] = np.load(ROOT.parent / "prepared/token_clean.npy", mmap_mode="r")
    nets = models("zhu")
    rows = []
    with init_run(
        OUT, "V9 | noise, sudden failure and trigger phase", {"protocol": sha(PLAN)}, "stress"
    ) as run:
        for p in range(5, 102):
            encoded = features(data, p)
            for rep in range(10):
                idx = schedule(10, 104729 * p + rep * 1931 + 481214)[48:] - 48
                for view in (*encoded, "switch_contact", "switch_pink5"):
                    if view.startswith("switch_"):
                        later = encoded[view[7:]]
                        stat, v, t, w = (
                            np.concatenate([a[idx[:36]], b[idx[36:]]])
                            for a, b in zip(encoded["clean"], later)
                        )
                    else:
                        stat, v, t, w = (a[idx] for a in encoded[view])
                    h, g = context(v, FREQ, evidence(v, t, w))
                    frozen, live, _ = predict(nets, stat, h, g)
                    for m, z in (
                        ("fbcca", stat[..., 0]),
                        ("fixed_rule", heuristic(stat, h, g)),
                        ("learned_fixed", frozen),
                        ("learned_stream", live),
                    ):
                        hits = z.argmax(-1) == idx % 12
                        rows.append(
                            {
                                "subject": p + 1,
                                "view": view,
                                "order": rep,
                                "method": m,
                                "accuracy": hits.mean(),
                                "first_half": hits[:36].mean(),
                                "last_half": hits[36:].mean(),
                            }
                        )
            if p % 10 == 0:
                progress("stress", subjects=p - 4)
        df = pd.DataFrame(rows)
        by = (
            df.groupby(["view", "method", "subject"], as_index=False)
            .mean(numeric_only=True)
            .drop(columns="order")
        )
        by.to_csv(OUT / "participants.csv", index=False)
        tab = by.groupby(["view", "method"]).mean(numeric_only=True).drop(columns="subject")
        tab.to_csv(OUT / "means.csv")
        for (view, m), r in tab.iterrows():
            run.summary[f"accuracy/{view}/{m}"] = float(r.accuracy)
        print(tab.accuracy.unstack().to_string())
    save(OUT / "complete.json", {"subjects": 97, "views": 10, "orders": 10})


if __name__ == "__main__":
    main()
