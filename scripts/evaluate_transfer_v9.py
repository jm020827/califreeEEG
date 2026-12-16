#!/usr/bin/env python3
"""Score each held-out lab once, after freezing all checkpoints on other labs."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import json
import numpy as np
import pandas as pd
import torch
from prepare_transfer_v9 import SENSORS, LABS, OUT, PLAN, schedule_for
from train_transfer_v9 import SEEDS
from cfeg.embodiment.transfer import ContextDecoder, context, evidence, heuristic
from cfeg.embodiment.protocol import ROOT, progress, save, sha, init_run
from embodiment_context import ORDER, BUDGETS


def models(lab):
    result = []
    for seed in SEEDS:
        folder = OUT / "models" / lab / f"s{seed}"
        if not (folder / "complete.json").exists():
            raise ValueError(f"Unfinished {lab} {seed}")
        cp = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if set(cp["sources"]) != set(LABS) - {lab} or cp["held"] != lab:
            raise ValueError("Invalid lab split")
        model = ContextDecoder()
        model.load_state_dict(cp["model"])
        result.append(model.eval())
    return result


def client(sensor, p):
    with np.load(OUT / "clients" / sensor / f"p{p}.npz") as c:
        return dict(c)


def input_rows(c, q):
    obs = evidence(c["vec"][q], c["top"][q], c["weight"][q])
    return c["static"][q], c["vec"][q], obs


@torch.inference_mode()
def predict(nets, static, memory, g):
    result = [
        net(torch.from_numpy(static), torch.from_numpy(memory), torch.from_numpy(g)) for net in nets
    ]
    a, b = (torch.stack(parts) for parts in zip(*result))
    return a.mean(0).numpy(), b.mean(0).numpy(), b.numpy()


def run_person(sensor, p, donor, nets, orders=10):
    record = []
    c = client(sensor, p)
    other = client(sensor, donor)
    is_zhu = sensor.startswith("zhu")
    freq = c["freq"]
    if not np.array_equal(freq, other["freq"]):
        raise ValueError("Donor mismatch")
    for rep in range(orders):
        q = schedule_for(sensor, p, c["blocks"], rep)
        dq = schedule_for(sensor, donor, other["blocks"], rep)
        if is_zhu:
            q, dq = q[48:], dq[48:]
        if len(q) != len(dq) or len(np.unique(q)) != len(q):
            raise ValueError("Query length mismatch")
        stat, signals, obs = input_rows(c, q)
        hist, gate = context(signals, freq, obs)
        base, online, each = predict(nets, stat, hist, gate)
        rule = heuristic(stat, hist, gate)
        if not np.array_equal(online[0], base[0]) or gate[0] != 0:
            raise ValueError("Future observation used")

        def add(method, scores, idx, budget=0, subset="primary"):
            # Only prior labeled examples and this scorer access y.
            correct = scores.argmax(-1) == c["y"][idx]
            record.append(
                {
                    "sensor": sensor,
                    "subject": p,
                    "subset": subset,
                    "order": rep,
                    "method": method,
                    "labels": budget,
                    "n": len(correct),
                    "accuracy": float(correct.mean()),
                    "first": int(correct[0]),
                    "first12": float(correct[:12].mean()),
                    "last12": float(correct[-12:].mean()),
                    "early": float(correct[: len(correct) // 2].mean()),
                    "late": float(correct[len(correct) // 2 :].mean()),
                }
            )

        add("fbcca", stat[..., 0], q)
        add("fixed_rule", rule, q)
        add("learned_fixed", base, q)
        add("learned_stream", online, q)
        for seed, m in zip(SEEDS, each):
            add(f"seed_{seed}", m, q)
        rng = np.random.default_rng(97341 + rep * 9173 + int(p))
        random_offset = rng.integers(1, len(freq), len(q))
        sham = evidence(signals, c["top"][q], c["weight"][q], random_offset)
        for name, o in (("random_history", sham), ("other_user", input_rows(other, dq)[2])):
            h, g = context(signals, freq, o)
            add(name, predict(nets, stat, h, g)[1], q)
        alt = rng.permutation(q)
        a, v, o = input_rows(c, alt)
        h, g = context(v, freq, o)
        add("unblocked", predict(nets, a, h, g)[1], alt)
        if is_zhu and sensor.endswith("dry"):
            add("prior_only", base, q, 0, "support")
            add("prior_stream", online, q, 0, "support")
            for k in BUDGETS[1:]:
                sup = np.tile(ORDER, 4)[:k] + 12 * (np.arange(k) // 12)
                if not np.array_equal(c["y"][sup], sup % 12) or np.intersect1d(sup, q).size:
                    raise ValueError("Invalid known examples")
                prior = evidence(c["vec"][sup], c["y"][sup], np.ones(k, np.float32))
                for name, update in (("prior_only", False), ("prior_stream", True)):
                    h, g = context(signals, freq, obs, prior=prior, update=update)
                    add(name, predict(nets, stat, h, g)[1], q, k, "support")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", choices=LABS, required=True)
    lab = parser.parse_args().lab
    torch.set_num_threads(1)
    folder = OUT / "evaluated" / lab
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"held_out": lab, "protocol": sha(PLAN), "orders": 10, "seeds": SEEDS}
    results = []
    nets = models(lab)
    split = json.loads((OUT / "source_split.json").read_text())
    with init_run(
        folder, f"V9 | unseen study {lab} | 3 seeds x 10 orders", cfg, "held-out-inference"
    ) as run:
        for sensor in (s for s in SENSORS if s.split("_")[0] == lab):
            people = split[sensor]["all"]
            if lab == "zhu":
                people = [p for p in people if p > 5]
            for j, p in enumerate(people):
                donor = people[(j + 1) % len(people)]
                results.extend(run_person(sensor, p, donor, nets))
                if (j + 1) % 10 == 0:
                    progress(f"eval9_{lab}", sensor=sensor, users=j + 1)
            df = pd.DataFrame(results)
            df.to_csv(folder / "orders.csv", index=False)
            by = ["sensor", "subset", "method", "labels"]
            people = (
                df.groupby(by + ["subject"], as_index=False)
                .mean(numeric_only=True)
                .drop(columns="order")
            )
            people.to_csv(folder / "participants.csv", index=False)
            table = people.groupby(by).mean(numeric_only=True).drop(columns="subject")
            table.to_csv(folder / "means.csv")
            for (ss, subset, m, k), v in table.iterrows():
                if ss == sensor:
                    run.summary[f"accuracy/{ss}/{m}/{k}"] = v.accuracy
            values = table.loc[(sensor, "primary")].accuracy
            run.log({f"{sensor}/{m}": float(v) for (m, k), v in values.items()})
            print(sensor, values.to_string())
            if sensor == "zhu_dry":
                for k in BUDGETS:
                    run.log(
                        {
                            "labels": k,
                            **{
                                m: table.loc[(sensor, "support", m, k)].accuracy
                                for m in ("prior_only", "prior_stream")
                            },
                        }
                    )
    save(folder / "complete.json", cfg)


if __name__ == "__main__":
    main()
