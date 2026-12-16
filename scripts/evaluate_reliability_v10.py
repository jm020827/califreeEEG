#!/usr/bin/env python3
"""All V10 arms on identical held-out Zhu dry windows. Never select by target."""

from _bootstrap import add_src_to_path

add_src_to_path()
import numpy as np
import pandas as pd
import torch
from prepare_noise_v10 import OUT, PLAN, SOURCES
from train_transfer_v9 import SEEDS
from evaluate_transfer_v9 import predict
from stress_transfer_v9 import features
from cfeg.embodiment.reliability import VARIANTS, dual_history, ReliableDecoder
from cfeg.embodiment.protocol import ROOT, FREQ, arrays, save, init_run, progress, sha
from cfeg.embodiment.streaming import schedule


def models(variant):
    nets = []
    for seed in SEEDS:
        path = OUT / "models" / variant / f"s{seed}"
        if not (path / "complete.json").exists():
            raise RuntimeError(f"Not ready {path}")
        state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if (
            set(state["sources"]) != set(SOURCES)
            or state["variant"] != variant
            or state["held_out"] != "zhu"
        ):
            raise RuntimeError("Wrong cohort")
        net = ReliableDecoder(variant)
        net.load_state_dict(state["model"])
        nets.append(net.eval())
    return nets


def rows(data, player, models):
    encoded = features(data, player)
    output = []
    for view, (stat, v, t, w) in encoded.items():
        parts = []
        for rep in range(10):
            idx = schedule(10, 104729 * player + rep * 1931 + 481214)[48:] - 48
            h, g = dual_history(v[idx], FREQ, t[idx], w[idx])
            parts.append((stat[idx], h, g, idx % 12))
        x, h, g, y = (np.concatenate(z) for z in zip(*parts))
        for key, nets in models.items():
            fixed, live, each = predict(nets, x, h, g)
            if not np.array_equal(live[::72], fixed[::72]):
                raise ValueError("Incorrect first prediction")
            out = {
                "subject": player + 1,
                "view": view,
                "method": key,
                "accuracy": (live.argmax(-1) == y).mean(),
                "fixed": (fixed.argmax(-1) == y).mean(),
            }
            out.update({f"seed_{s}": (z.argmax(-1) == y).mean() for s, z in zip(SEEDS, each)})
            output.append(out)
    return output


def main():
    torch.set_num_threads(2)
    out = OUT / "scored"
    out.mkdir(exist_ok=True)
    data = {view: arrays(f"token_{view}") for view in ("clean", "pink5", "contact")}
    data["unfiltered"] = np.load(ROOT.parent / "prepared/token_clean.npy", mmap_mode="r")
    collection = {method: models(method) for method in VARIANTS}
    with init_run(
        out,
        "V10 | timing and noise held-out comparison",
        {"plan": sha(PLAN), "orders": 10, "seeds": list(SEEDS)},
        "reliability-final",
    ) as run:
        records = []
        for p in range(5, 102):
            records.extend(rows(data, p, collection))
            if p % 10 == 0:
                progress("v10_eval", people=p - 4)
        frame = pd.DataFrame(records)
        frame.to_csv(out / "participants.csv", index=False)
        tab = frame.groupby(["view", "method"]).mean(numeric_only=True).drop(columns="subject")
        tab.to_csv(out / "means.csv")
        for (v, m), r in tab.iterrows():
            run.summary[f"stream/{v}/{m}"] = float(r.accuracy)
        print(tab.accuracy.unstack().to_string())
    save(out / "complete.json", {"participants": 97, "variants": VARIANTS, "seeds": SEEDS})


if __name__ == "__main__":
    main()
