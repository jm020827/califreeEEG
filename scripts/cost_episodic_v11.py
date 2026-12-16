#!/usr/bin/env python3
"""Unlabeled vs labeled prefix for identical EEG and later questions."""

from _bootstrap import add_src_to_path

add_src_to_path()

import argparse
import json
import numpy as np
import pandas as pd
import torch
from train_episodic_v11 import ALL, DEVICE, OUT, BASE
from evaluate_episodic_v11 import SMOOTH, ordered, load
from cfeg.embodiment.protocol import arrays, folds, init_run, progress, sha, save, REPO
from cfeg.embodiment.transfer import encode
from summarize_embodiment import DOC, paired

PLAN = REPO / "configs/experiments/embodiment_v11_budget_20261215.json"
FOLDER = OUT / "cost"
COUNTS = (0, 1, 3, 6, 12, 24, 48)


@torch.inference_mode()
def score(person, data, nets):
    token, ix = ordered(data, person)
    z, v, _, _ = encode(token)
    y = torch.as_tensor(ix[:, 48:] % 12)
    vals = []
    for n in COUNTS:
        seq = np.concatenate((ix[:, :n], ix[:, 48:]), axis=1)
        x, vec = (torch.from_numpy(b[seq]) for b in (z, v))
        prior = torch.as_tensor(ix[:, :n] % 12)

        def replay(support):
            outs = torch.stack([net(x, vec, SMOOTH, support)[-1][:, -72:] for net in nets])
            hit = outs.mean(0).argmax(-1) == y
            return float(hit.double().mean())

        hidden = replay(None)
        labeled = replay(prior) if n else hidden
        vals.append({"subject": person + 1, "prior": n, "labeled": labeled, "hidden": hidden})
    return vals


def run(arm):
    torch.set_num_threads(1)
    folder = FOLDER / arm
    folder.mkdir(exist_ok=True, parents=True)
    src = arrays("token_clean")
    tested = []
    for i, _, _, _, test in folds():
        nets = load(arm, i if arm in DEVICE else None, test)
        for index in test:
            tested.extend(score(int(index), src, nets))
        progress("v11_cost_" + arm, people=len(tested) // len(COUNTS))
    df = pd.DataFrame(tested)
    df["model"] = arm
    original = pd.read_csv(OUT / "evaluated" / arm / "participants.csv")
    ref = original[original.view == "clean"].set_index(["subject", "prior"]).accuracy
    measured = df.set_index(["subject", "prior"]).labeled.loc[ref.index]
    if len(df) != 97 * len(COUNTS) or not np.allclose(measured, ref, rtol=0, atol=1e-12):
        raise ValueError("Previous record not reproduced")
    df.to_csv(folder / "participants.csv", index=False)
    tab = df.groupby("prior")[["labeled", "hidden"]].mean()
    print(tab.to_string())
    save(
        folder / "complete.json",
        {"prior": list(COUNTS), "matched": len(measured), "plan": sha(PLAN)},
    )


def summary(track):
    rows = []
    original = pd.read_csv(BASE / "cost/zhu_dry/participants.csv")
    older = (
        original[(original.method == "online") & (original.labels == 48)]
        .set_index("subject")
        .accuracy
    )
    for arm in ALL:
        if json.loads((FOLDER / arm / "complete.json").read_text())["plan"] != sha(PLAN):
            raise ValueError("Incomplete")
        df = pd.read_csv(FOLDER / arm / "participants.csv")

        def at(k):
            return df[df.prior == k].set_index("subject")

        for k in COUNTS:
            client = at(k)
            refs = {
                "vs_full": (client.labeled, at(48).labeled),
                "label_value": (client.labeled, client.hidden),
                "extra_windows": (client.hidden, at(0).labeled),
                "hidden_vs_full": (client.hidden, at(48).labeled),
                "vs_V9_48": (client.labeled, older),
            }
            for name, (a, b) in refs.items():
                rows.append({"model": arm, "prior": k, "comparison": name, **paired(a, b)})
    res = pd.DataFrame(rows)
    res.to_csv(DOC / "v11_budget.csv", index=False, float_format="%.7f")
    print(
        res[(res.comparison == "vs_full") & res.model.isin(["joint", "soft"])]
        .round(3)
        .to_string(index=False)
    )
    if track:
        with init_run(
            FOLDER,
            "V11 | hidden vs known earlier stimuli",
            {"plan": sha(PLAN), "counts": list(COUNTS), "post_hoc": True},
            "episodic-exposure",
        ) as log:
            log.define_metric("prior_trials")
            log.define_metric("accuracy_pct/*", step_metric="prior_trials")
            for k in COUNTS:
                table = res[(res.prior == k) & (res.comparison == "label_value")].set_index("model")
                entry = {"prior_trials": k}
                for arm in ALL:
                    entry["accuracy_pct/" + arm + "_known"] = float(table.loc[arm, "a_pct"])
                    entry["accuracy_pct/" + arm + "_hidden"] = float(table.loc[arm, "b_pct"])
                log.log(entry)
            log.summary["table_sha256"] = sha(DOC / "v11_budget.csv")
    save(
        FOLDER / "complete.json",
        {"plan": sha(PLAN), "paired_contrasts": len(res), "arms": list(ALL)},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ALL)
    parser.add_argument("--wandb", action="store_true")
    opt = parser.parse_args()
    if opt.arm:
        run(opt.arm)
    else:
        summary(opt.wandb)


if __name__ == "__main__":
    main()
