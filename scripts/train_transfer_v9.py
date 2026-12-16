#!/usr/bin/env python3
"""Fit using four cohorts, excluding all recordings and device types of the fifth."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import ast
import json
import numpy as np
import torch
from torch.nn import functional as F
from prepare_transfer_v9 import PLAN, OUT, LABS, SENSORS
from cfeg.embodiment.protocol import seed_all, sha, save, init_run, progress, REPO
from cfeg.embodiment.transfer import ContextDecoder

SEEDS = (42, 123, 456)


def check_episodes():
    """Accept cached inputs only with matching plan and encoder semantics."""
    ready = json.loads((OUT / "ready.json").read_text())
    relative = "src/cfeg/embodiment/transfer.py"
    current = REPO / relative
    if ready["protocol"] != sha(PLAN):
        raise RuntimeError("Changed V9 plan. Rebuild source episodes.")
    if ready["encoder"] == sha(current):
        return
    # The 15 December archive retains the exact pre-formatting source.
    original = OUT.parent.parent / "source_snapshot" / relative
    if (
        not original.is_file()
        or sha(original) != ready["encoder"]
        or ast.dump(ast.parse(original.read_text())) != ast.dump(ast.parse(current.read_text()))
    ):
        raise RuntimeError("Changed V9 encoder. Rebuild source episodes.")


def load(lab):
    data = {}
    for sensor in SENSORS:
        if sensor.split("_")[0] != lab:
            continue
        data[sensor] = {}
        for role in ("train", "val"):
            folder = OUT / "source_episodes" / sensor / role
            data[sensor][role] = tuple(
                torch.from_numpy(np.load(folder / f"{key}.npy", mmap_mode="c"))
                for key in ("static", "history", "gate", "label")
            )
    return data


@torch.no_grad()
def valid(model, data):
    model.eval()
    measures = {}
    for lab, sensors in data.items():
        values = []
        for sensor, records in sensors.items():
            x, h, g, y = records["val"]
            pred = [
                model(xx, hh, gg) for xx, hh, gg in zip(x.split(256), h.split(256), g.split(256))
            ]
            a, b = (torch.cat(parts) for parts in zip(*pred))
            values.append(
                [
                    (a.argmax(-1) == y).double().mean().item(),
                    (b.argmax(-1) == y).double().mean().item(),
                    F.cross_entropy(b, y).item(),
                ]
            )
        measures[lab] = np.array(values).mean(0)
    base, live, ce = np.mean(list(measures.values()), 0)
    return {
        "val/accuracy": float(live),
        "val/stateless": float(base),
        "val/ce": float(ce),
        **{f"val/{s}/stream": float(v[1]) for s, v in measures.items()},
    }


def fit(held, seed):
    path = OUT / "models" / held / f"s{seed}"
    path.mkdir(parents=True, exist_ok=True)
    if (path / "complete.json").exists():
        return
    seed_all(seed)
    rng = np.random.default_rng(seed)
    data = {lab: load(lab) for lab in LABS if lab != held}
    if held not in (*LABS, "lee") or held in data or set(data) != set(LABS) - {held}:
        raise RuntimeError("Incorrect exclusion")
    model = ContextDecoder()
    model.fit_moments([v["train"][0] for pack in data.values() for v in pack.values()])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=0.0002)
    cfg = {
        "seed": seed,
        "held_out": held,
        "sources": list(data),
        "v9_protocol": sha(PLAN),
        "batch": 192,
        "max_epochs": 25,
        "updates_per_epoch": 20 * len(data),
        "patience": 6,
        "loss": "past CE plus half frozen CE",
        "joint_history": True,
    }
    save(path / "config.json", cfg)
    with init_run(path, f"V9 | exclude {held} s{seed}", cfg, "held-out-training") as run:
        best = None
        log = []
        for epoch in range(1, 26):
            model.train()
            cost = 0.0
            # Equal number of optimizer steps per contributing lab, with
            # uniform device draws for Zhu. Sampling is independent of y.
            for lab in rng.permutation(list(data) * 20):
                pack = data[lab]
                sensor = rng.choice(list(pack))
                x, h, g, y = pack[sensor]["train"]
                idx = torch.randint(len(x), (192,))
                a, b = model(x[idx], h[idx], g[idx])
                loss = F.cross_entropy(b, y[idx]) + 0.5 * F.cross_entropy(a, y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
                opt.step()
                cost += loss.item() / (20 * len(data))
            sched.step()
            val = valid(model, data)
            metrics = {"epoch": epoch, "train/loss": cost, **val}
            log.append(metrics)
            run.log(metrics)
            save(path / "history.json", log)
            key = (val["val/accuracy"], -val["val/ce"])
            if best is None or key > best[0]:
                best = (key, epoch)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "sources": list(data),
                        "held": held,
                        "seed": seed,
                        "epoch": epoch,
                    },
                    path / "best.pt",
                )
            if epoch == 1 or epoch % 5 == 0:
                progress(f"training_v9_s{seed}", held=held, **metrics)
            if epoch - best[1] >= 6:
                break
        meta = {"epoch": best[1], "chosen_source_validation": best[0][0]}
        run.summary.update(meta)
    save(path / "complete.json", meta)
    progress(f"training_v9_s{seed}", held=held, done=True, **meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_episodes()
    for held in LABS:
        fit(held, args.seed)


if __name__ == "__main__":
    main()
