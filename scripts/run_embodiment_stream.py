#!/usr/bin/env python3
"""V8 causal context simulation. Truth is used only for scoring and an oracle control."""

from _bootstrap import add_src_to_path

add_src_to_path()
import json
import numpy as np
import pandas as pd
import torch
from cfeg.embodiment.protocol import (
    ROOT,
    LINE,
    REPO,
    arrays,
    folds,
    save,
    init_run,
    zscore,
    progress,
    sha,
)
from cfeg.embodiment.model import DeviceDecoder, PRIMARY
from cfeg.embodiment.signal import unit
from cfeg.embodiment.streaming import coordinates, schedule, observation, context, choose
from cfeg.embodiment.tokens import WIDTH

OUT = ROOT / "stream"
PROTOCOL = REPO / "configs/experiments/embodiment_v8_causal_20261215.json"


def run_inputs(model, x, people, device):
    z = torch.from_numpy(np.ascontiguousarray(x[people, device])).reshape(-1, 12, WIDTH)
    with torch.inference_mode():
        preds = torch.cat([model(b, torch.full((len(b),), device))[0] for b in z.split(512)])
    return preds.numpy().reshape(len(people), 120, 12)


def case(x, logits, people, pop, rep):
    seeds = 104729 * np.asarray(people) + rep * 1931 + 481214
    idx = np.stack([schedule(10, seed) for seed in seeds])
    z = np.take_along_axis(logits, idx[..., None], axis=1)
    a = x[np.arange(len(x))[:, None], idx]
    query = a[:, 48:]
    b = z[:, 48:]
    # All y reads are outside the decoder. No per-block statistics.
    return {
        "query": unit(query),
        "base": zscore(b),
        "target": idx[:, 48:] % 12,
        "obs": observation(query, b, pop, "pseudo"),
        "signals": query,
        "logits": b,
        "past": a[:, :48],
        "past_logits": z[:, :48],
        "past_truth": idx[:, :48] % 12,
    }


def advance(c, pop, params, mode, rep):
    _, strength, threshold, sigma = params
    if mode == "pseudo":
        o = c["obs"]
    elif mode == "supervised":
        o = observation(c["signals"], c["logits"], pop, mode, feedback=c["target"])
    elif mode == "sham":
        offsets = np.random.default_rng(815 + rep).integers(1, 12, c["target"].shape)
        o = observation(c["signals"], c["logits"], pop, mode, offsets=offsets)
    elif mode == "frozen":
        return c["base"], np.zeros_like(c["target"])
    else:
        raise ValueError(mode)
    corr, weight = context(c["query"], pop, o, threshold, sigma)
    pred = c["base"] + strength * corr
    if not np.array_equal(pred[:, 0], c["base"][:, 0]):
        raise ValueError("Nonempty first prediction")
    return pred, weight


def main():
    if not LINE:
        raise RuntimeError("Use the line-regression V7 data root")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    data = arrays("token_clean")
    records = []
    selections = []
    audits = []
    config = json.loads(PROTOCOL.read_text())
    config["protocol_sha256_v8"] = sha(PROTOCOL)
    with init_run(
        OUT, "V8 | zero labels, causal user context, 10 orders", config, "online-simulation"
    ) as run:
        for fold, seed, train, val, test in folds():
            root = ROOT / "neural" / PRIMARY / f"f{fold}"
            trained = torch.load(root / "best.pt", weights_only=True, map_location="cpu")
            if not np.array_equal(trained["train"], train + 1):
                raise ValueError("Checkpoint or participants changed")
            net = DeviceDecoder(PRIMARY)
            net.load_state_dict(trained["model"])
            net.eval()
            old = np.load(root / "predictions.npz")
            for e, device in enumerate(("dry", "wet")):
                pop = coordinates(
                    data[train, e].diagonal(axis1=2, axis2=3).transpose(0, 1, 3, 2)
                ).mean((0, 1))
                valraw = coordinates(data[val, e].reshape(len(val), 120, 12, WIDTH))
                v = run_inputs(net, data, val, e)
                valid = [case(valraw, v, val, pop, rep) for rep in range(3)]
                params, curve = choose(valid, pop)
                selections.append(
                    {"fold": fold, "electrode": device, "settings": params, "validation": curve}
                )
                save(OUT / "selection.json", selections)
                testx = coordinates(data[test, e].reshape(len(test), 120, 12, WIDTH))
                logits = run_inputs(net, data, test, e)
                diff = float(abs(logits[:, 48:] - old["test_clean"][:, e]).max())
                if diff > 1e-4:
                    raise ValueError("V7 checkpoint mismatch")
                audits.append({"fold": fold, "electrode": device, "max_logit_difference": diff})

                for rep in range(10):
                    c = case(testx, logits, test, pop, rep)

                    def append(name, pred, weight, prior=0):
                        hits = (pred.argmax(-1) == c["target"]).reshape(len(test), 6, 12)
                        for p, w, h in zip(test, weight, hits):
                            records.append(
                                {
                                    "method": name,
                                    "fold": fold,
                                    "electrode": device,
                                    "subject": p + 1,
                                    "order": rep,
                                    "prior_windows": prior,
                                    "accepted": int(w.sum()),
                                    "accuracy": float(h.mean()),
                                    "first_correct": int(h[0, 0]),
                                    **{f"block{5 + j}": float(x.mean()) for j, x in enumerate(h)},
                                }
                            )

                    for mode in ("frozen", "pseudo", "sham", "supervised"):
                        pred, weight = advance(c, pop, params, mode, rep)
                        append(mode, pred, weight)
                    # Equal prior acquisitions for pseudo-label and ground-truth controls.
                    for k in (12, 24, 48):
                        for mode in ("pseudo", "supervised"):
                            o = observation(
                                c["past"][:, :k],
                                c["past_logits"][:, :k],
                                pop,
                                mode,
                                feedback=c["past_truth"][:, :k] if mode == "supervised" else None,
                            )
                            _, strength, threshold, sigma = params
                            corr, weight = context(c["query"], pop, o, threshold, sigma, "prior")
                            append("prior_" + mode, c["base"] + strength * corr, weight, k)
                progress("stream", fold=fold, electrode=device, settings=params)
            run.log({"finished_folds": fold + 1})
            pd.DataFrame(records).to_csv(OUT / "orders.csv", index=False)
        save(OUT / "audit.json", audits)
        frame = pd.DataFrame(records)
        gr = ["electrode", "method", "prior_windows"]
        people = (
            frame.groupby(gr + ["subject", "fold"], as_index=False)
            .mean(numeric_only=True)
            .drop(columns=["order"])
        )
        people.to_csv(OUT / "participants.csv", index=False)
        table = people.groupby(gr).mean(numeric_only=True).drop(columns=["fold", "subject"])
        table.to_csv(OUT / "means.csv")
        print(table.to_string())
        for (e, m, k), r in table.iterrows():
            run.summary[f"accuracy/{e}/{m}/prior{k}"] = float(r.accuracy)
        for b in range(5, 11):
            run.log(
                {
                    "block": b,
                    **{
                        f"dry/{m}": float(table.loc[("dry", m, 0), f"block{b}"])
                        for m in ["frozen", "pseudo", "sham", "supervised"]
                    },
                }
            )
    save(OUT / "complete.json", {"participants": 97, "orders": 10, "folds": 5, "primary": "pseudo"})


if __name__ == "__main__":
    main()
