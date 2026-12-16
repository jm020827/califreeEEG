#!/usr/bin/env python3
"""Train timing and synthetic noise controls, using no Zhu training or validation."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from cfeg.embodiment.protocol import seed_all, sha, save, init_run, progress
from cfeg.embodiment.reliability import VIEWS, VARIANTS, ReliableDecoder
from prepare_noise_v10 import OUT, PLAN, SOURCES
from train_transfer_v9 import SEEDS


def read(s, role, view):
    d = OUT / "episodes" / s / role / view
    return tuple(
        torch.from_numpy(np.load(d / f"{k}.npy", mmap_mode="c"))
        for k in ("static", "history", "gate", "label")
    )


def mix(variant, choice):
    if variant.endswith("clean") or variant == "relative_only":
        return "clean"
    if variant.endswith("jitter"):
        return VIEWS[choice % 2]
    if variant.endswith("noise"):
        return VIEWS[(choice // 2) * 2]
    return VIEWS[choice]


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    acc = {}
    loss = []
    for v in VIEWS:
        rates = []
        for s in SOURCES:
            x, h, g, y = data[s, "val", v]
            pred = torch.cat([net(*a)[1] for a in zip(x.split(256), h.split(256), g.split(256))])
            rates.append(float((pred.argmax(-1) == y).double().mean()))
            loss.append(F.cross_entropy(pred, y).item())
        acc[f"val/{v}"] = float(np.mean(rates))
    acc.update({"val/accuracy": float(np.mean(list(acc.values()))), "val/ce": float(np.mean(loss))})
    return acc


def fit(data, variant, seed):
    folder = OUT / "models" / variant / f"s{seed}"
    if (folder / "complete.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    rng = np.random.default_rng(seed)
    aug = np.random.default_rng(seed + 2400)
    # Hold batches identical even when the model sizes differ.
    stream = torch.Generator().manual_seed(seed + 18)
    model = ReliableDecoder(variant)
    model.fit_moments([data[s, "train", "clean"][0] for s in SOURCES])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25, eta_min=0.0002)
    cfg = {
        "variant": variant,
        "seed": seed,
        "held_out": "zhu",
        "sources": list(SOURCES),
        "plan": sha(PLAN),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    save(folder / "config.json", cfg)
    with init_run(folder, f"V10 | {variant} s{seed}", cfg, "reliability") as run:
        log = []
        best = None
        for epoch in range(1, 26):
            model.train()
            total = 0.0
            for lab in rng.permutation(list(SOURCES) * 20):
                v = mix(variant, int(aug.integers(4)))
                x, h, g, y = data[lab, "train", v]
                idx = torch.randint(len(x), (192,), generator=stream)
                fixed, live = model(x[idx], h[idx], g[idx])
                loss = F.cross_entropy(live, y[idx]) + 0.5 * F.cross_entropy(fixed, y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
                opt.step()
                total += loss.item() / 80
            scheduler.step()
            val = evaluate(model, data)
            row = {"epoch": epoch, "train/loss": total, **val}
            log.append(row)
            run.log(row)
            save(folder / "history.json", log)
            key = (row["val/accuracy"], -row["val/ce"])
            if best is None or key > best[0]:
                best = (key, epoch)
                torch.save({"model": model.state_dict(), "epoch": epoch, **cfg}, folder / "best.pt")
            if epoch == 1 or epoch % 10 == 0:
                progress(f"v10_s{seed}", method=variant, **row)
            if epoch - best[1] >= 6:
                break
        summary = {"chosen_validation": best[0][0], "chosen_epoch": best[1]}
        run.summary.update(summary)
    save(folder / "complete.json", summary)
    progress(f"v10_s{seed}", method=variant, complete=True, **summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if json.loads((OUT / "ready.json").read_text())["protocol"] != sha(PLAN):
        raise ValueError("Reliability data changed")
    data = {
        (s, role, v): read(s, role, v) for s in SOURCES for role in ("train", "val") for v in VIEWS
    }
    for variant in args.variants:
        fit(data, variant, args.seed)


if __name__ == "__main__":
    main()
