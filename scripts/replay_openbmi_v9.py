#!/usr/bin/env python3
"""Class-by-class diagnostic and sequential replay of the lower frequency bank."""

from _bootstrap import add_src_to_path

add_src_to_path()
import numpy as np
import pandas as pd
import torch
from evaluate_openbmi_v9 import bank_tokens, lowbank, BANKS, FREQ, BASE, OUT, PLAN
from evaluate_transfer_v9 import models, predict
from cfeg.embodiment.live import OnlineSSVEP
from cfeg.embodiment.signal import remove_line
from cfeg.embodiment.protocol import sha, progress, save, init_run
from cfeg.embodiment.transfer import encode, context, evidence


def main():
    torch.set_num_threads(1)
    directory = OUT / "spectral_audit"
    directory.mkdir(exist_ok=True)
    standard = BASE / "incremental" / "lee.pt"
    lower = standard.with_name("lee_low.pt")
    cp = torch.load(standard, map_location="cpu", weights_only=True)
    cp["bank"] = "low"
    torch.save(cp, lower)
    save(
        lower.with_suffix(".json"),
        {**{k: v for k, v in cp.items() if k != "states"}, "sha256": sha(lower)},
    )
    decoder = OnlineSSVEP.load(lower)
    nets = models("lee")
    rows = []
    count = total = 0
    with init_run(
        directory,
        "V9 | OpenBMI frequency audit and single-window replay",
        {"protocol": sha(PLAN), "same_weights": True},
        "incremental",
    ) as run:
        for s in (1, 2):
            orig = pd.read_csv(OUT / "scores" / f"session{s}.csv")
            for p in range(1, 55):
                with np.load(OUT / "windows" / f"p{p}_s{s}.npz") as a:
                    x = a["test"]
                    y = a["test_y"]
                decoder.reset()
                prediction = np.array([decoder.step(u)["candidate"] for u in x])
                for bank, filters in [("low", lowbank()), ("standard", BANKS)]:
                    feat = bank_tokens(remove_line(x), filters)
                    z, v, t, w = encode(feat)
                    h, g = context(v, FREQ, evidence(v, t, w))
                    single, online, _ = predict(nets, z, h, g)
                    if bank == "low":
                        count += int((online.argmax(-1) == prediction).sum())
                        total += len(x)
                    expected = orig[
                        (orig.bank == bank)
                        & (orig.subject == p)
                        & (orig.method == "learned_stream")
                    ]
                    if not np.isclose((online.argmax(-1) == y).mean(), expected.accuracy.item()):
                        raise ValueError("Does not reproduce the locked result")
                    for m, guesses in [
                        ("fbcca", t),
                        ("learned_fixed", single.argmax(-1)),
                        ("learned_stream", online.argmax(-1)),
                    ]:
                        for i, freq in enumerate(FREQ):
                            rows.append(
                                {
                                    "subject": p,
                                    "session": s,
                                    "bank": bank,
                                    "method": m,
                                    "Hz": freq,
                                    "recall": float((guesses[y == i] == i).mean()),
                                    "count": int((y == i).sum()),
                                    "predicted": int((guesses == i).sum()),
                                }
                            )
                if p % 10 == 0:
                    progress("lee_replay", session=s, people=p, agreement=count, total=total)
        frame = pd.DataFrame(rows)
        frame.to_csv(directory / "by_subject.csv", index=False)
        by = frame.groupby(["bank", "method", "Hz"]).recall.mean()
        by.to_csv(directory / "means.csv")
        print(by.unstack().to_string())
        run.summary["incremental_agreement"] = count / total
        for (bank, m, f), value in by.items():
            run.summary[f"{bank}/{m}/{f}Hz"] = value
    save(directory / "complete.json", {"matched": count, "n": total, "same_weights": True})


if __name__ == "__main__":
    main()
