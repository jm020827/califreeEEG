#!/usr/bin/env python3
"""Locked real-order replay on OpenBMI test-phase data with two fixed banks."""

from _bootstrap import add_src_to_path

add_src_to_path()
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import cheb1ord, cheby1
import torch
from prepare_openbmi_eval import OUT, PLAN, FREQ, CH
from prepare_transfer_v9 import OUT as BASE
from evaluate_transfer_v9 import models, predict
from cfeg.baselines.fbcca import apply_filterbank
from cfeg.embodiment.protocol import progress, save, init_run, sha
from cfeg.embodiment.signal import BANKS, remove_line, basis, scores
from cfeg.embodiment.tokens import tokens
from cfeg.embodiment.transfer import encode, evidence, context, heuristic
from cfeg.embodiment.live import OnlineSSVEP

PHASE = np.zeros_like(FREQ)
BUDGETS = (4, 12, 24, 48, 100)


def lowbank():
    result = []
    for low in [4, 8, 12, 16, 20]:
        n, wn = cheb1ord([low, 90], [low - 2, 98], 3, 40, fs=200)
        result.append(cheby1(n, 0.5, wn, btype="bandpass", fs=200, output="sos"))
    return result


def bank_tokens(x, filters):
    wave = apply_filterbank(x, filters)
    return tokens(wave - wave.mean(-1, keepdims=True), FREQ, PHASE)


def record(nets, s, folder):
    rows = []
    previous = {}
    audit = []
    for p in range(1, 55):
        with np.load(OUT / "windows" / f"p{p}_s{s}.npz") as file:
            a = {key: file[key] for key in file.files}
        x = remove_line(a["test"])
        earlier = remove_line(a["train"])

        def add(bank, method, z, budget=0):
            y = a["test_y"]
            pred = z.argmax(-1)
            hits = pred == y
            rows.append(
                {
                    "subject": p,
                    "session": s,
                    "bank": bank,
                    "method": method,
                    "labels": budget,
                    "accuracy": float(hits.mean()),
                    "first": int(hits[0]),
                    "first25": float(hits[:25].mean()),
                    "last25": float(hits[-25:].mean()),
                    "n": len(y),
                    "balanced": float(np.mean([hits[y == k].mean() for k in range(4)])),
                }
            )

        cca = scores(x[:, None], basis(FREQ))[0]
        add("broad", "cca", cca)
        for bank, filters in (("standard", BANKS), ("low", lowbank())):
            features = bank_tokens(x, filters)
            static, v, top, w = encode(features)
            o = evidence(v, top, w)
            h, g = context(v, FREQ, o)
            base, online, each = predict(nets, static, h, g)
            if not np.array_equal(base[0], online[0]):
                raise ValueError("Invalid first decision")
            if bank == "standard":
                # A second path gets exactly one window per call. It never sees
                # the next waveform, any trial metadata or a ground truth label.
                decoder = OnlineSSVEP.load(BASE / "incremental" / "lee.pt")
                single = np.array([decoder.step(window)["scores"] for window in a["test"]])
                agreement = int((single.argmax(1) == online.argmax(1)).sum())
                audit.append({"subject": p, "session": s, "agreement": agreement, "n": len(single)})
                if agreement != len(single):
                    raise ValueError("Incremental comparison failed")
            add(bank, "fbcca", static[..., 0])
            add(bank, "fixed_rule", heuristic(static, h, g))
            add(bank, "learned_fixed", base)
            add(bank, "learned_stream", online)
            for seed, z in zip((42, 123, 456), each):
                add(bank, f"seed_{seed}", z)
            sup = encode(bank_tokens(earlier, filters))[1]
            for n in BUDGETS:
                prior = evidence(sup[:n], a["train_y"][:n], np.ones(n, np.float32))
                for name, update in (("prior_stream", True), ("prior_only", False)):
                    mem, gate = context(v, FREQ, o, prior=prior, update=update)
                    add(bank, name, predict(nets, static, mem, gate)[1], n)
            if s == 2:
                with np.load(OUT / "windows" / f"p{p}_s1.npz") as old:
                    past = encode(bank_tokens(remove_line(old["train"]), filters))[1]
                    prior = evidence(past, old["train_y"], np.ones(len(past), np.float32))
                for name, update in (
                    ("previous_session_stream", True),
                    ("previous_session_only", False),
                ):
                    mem, gate = context(v, FREQ, o, prior=prior, update=update)
                    add(bank, name, predict(nets, static, mem, gate)[1], len(past))
        if p % 5 == 0:
            progress("lee_eval", session=s, completed=p)
    pd.DataFrame(audit).to_csv(folder / f"audit{s}.csv", index=False)
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(1)
    if json.loads((OUT / "ready.json").read_text())["protocol"] != sha(PLAN):
        raise ValueError("OpenBMI plan changed")
    folder = OUT / "scores"
    folder.mkdir(exist_ok=True)
    nets = models("lee")
    target = BASE / "incremental" / "lee.pt"
    torch.save(
        {
            "format": "cfeg-v9.1",
            "states": [net.state_dict() for net in nets],
            "frequency_hz": FREQ.tolist(),
            "phase_rad": PHASE.tolist(),
            "n_samples": 400,
            "sfreq": 200,
            "channel_order": list(CH),
            "held_out": "lee",
        },
        target,
    )
    save(
        target.with_suffix(".json"),
        {"channels": CH, "frequencies": FREQ, "phase": PHASE, "sha256": sha(target)},
    )
    with init_run(
        folder,
        "V9 | untouched Lee test branch in recorded order",
        {"protocol": sha(PLAN), "subjects": 54, "orders": 1, "sessions": 2},
        "external-chronological",
    ) as run:
        data = []
        for s in (1, 2):
            new = record(nets, s, folder)
            new.to_csv(folder / f"session{s}.csv", index=False)
            data.append(new)
            stats = new.groupby(["bank", "method", "labels"]).accuracy.mean()
            run.log({"session": s, **{f"{b}/{m}/{k}": float(v) for (b, m, k), v in stats.items()}})
        all_rows = pd.concat(data)
        group = ["bank", "method", "labels"]
        people = (
            all_rows.groupby(group + ["subject"], as_index=False)
            .mean(numeric_only=True)
            .drop(columns="session")
        )
        people.to_csv(folder / "participants.csv", index=False)
        table = people.groupby(group).mean(numeric_only=True).drop(columns="subject")
        table.to_csv(folder / "means.csv")
        for (b, m, n), row in table.iterrows():
            run.summary[f"overall/{b}/{m}/{n}"] = float(row.accuracy)
        print(table.accuracy.unstack().to_string())
    save(folder / "complete.json", {"subjects": 54, "sessions": 108, "test_records": 10800})


if __name__ == "__main__":
    main()
