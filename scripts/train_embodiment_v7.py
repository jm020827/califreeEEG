#!/usr/bin/env python3
"""Train the primary wearable model and paired ablations. No personal history at inference."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cfeg.embodiment.protocol import (
    ROOT,
    PREP,
    SEEDS,
    QUERY,
    arrays,
    folds,
    seed_all,
    save,
    sha,
    init_run,
    progress,
    REPO,
    LINE,
)
from cfeg.embodiment.model import DeviceDecoder, METHODS, PRIMARY
from cfeg.embodiment.tokens import PHASE_WIDTH, WIDTH, fbcca_from_tokens

VIEWS = ("clean", "pink5", "contact")


def on_device(a, device):
    return torch.as_tensor(np.ascontiguousarray(a), device=device)


@torch.inference_mode()
def predict(model, features, people, device):
    model.eval()
    x = on_device(features[people, :, 4:], device).reshape(-1, 12, WIDTH)
    e = torch.arange(2, device=device).repeat_interleave(72).repeat(len(people))
    output = torch.cat([model(xx, ee)[0] for xx, ee in zip(x.split(512), e.split(512))])
    return output.reshape(len(people), 2, 72, 12)


def fit(args, data, device, i, seed, train, val, method, folder, run):
    seed_all(seed)
    only = method in ("dry_only", "wet_only")
    sensors = [1] if method == "wet_only" else ([0] if only else [0, 1])
    n = len(train)
    model = DeviceDecoder(method).to(device)
    x = on_device(data["clean"][train][:, sensors], device)
    model.fit_moments(x)
    use_noise = method.endswith("_noise") or method == "no_cca"
    xn = on_device(data["train"][train][:, sensors], device) if use_noise else None
    ids = torch.arange(12, device=device)
    # [person, electrode, block, label, candidate, coordinate]
    templates = x.diagonal(dim1=3, dim2=4).transpose(-1, -2).mean(2)[..., :PHASE_WIDTH]
    if method in ("unmatched", "unmatched_noise"):
        # A fixed derangement of source participants preserves the target and
        # marginal template distribution, disallowing same-person matches.
        shift = 1 + (seed % (n - 1))
        templates = templates.roll(shift, 0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=0.0002)
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    blend = torch.Generator(device=device).manual_seed(seed + 2000)
    best = None
    history = []
    steps = (len(train) * 10 * 12 * 2 + args.batch - 1) // args.batch
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_pair = 0.0
        # Same order, samples and optimizer steps across joint conditions.
        rand = torch.randperm(n * len(sensors) * 120, generator=gen, device=device)
        if only:
            rand = torch.cat([rand, torch.randperm(len(rand), generator=gen, device=device)])
        for j in rand.split(args.batch):
            slot = (j // 120) % len(sensors)
            p = j // (120 * len(sensors))
            block = (j // 12) % 10
            y = j % 12
            inp = x[p, slot, block, y]
            if use_noise:
                replace = torch.rand((len(j), 1, 1), generator=blend, device=device) < 0.5
                inp = torch.where(replace, xn[p, slot, block, y], inp)
            paired = templates[p, slot if only else 1 - slot, y]
            loss, aux = model.objective(inp, slot, y, paired)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite objective")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            epoch_loss += float(loss.detach())
            epoch_pair += float(aux.detach())
        scheduler.step()
        v = predict(model, data["clean"], val, device)
        y = ids.repeat(len(val) * 6)
        metrics = {
            "epoch": epoch,
            "train/loss": epoch_loss / steps,
            "train/translation": epoch_pair / steps,
        }
        for e, name in enumerate(["dry", "wet"]):
            logits = v[:, e].reshape(-1, 12)
            metrics[f"val/{name}_accuracy"] = float((logits.argmax(1) == y).float().mean())
            metrics[f"val/{name}_ce"] = float(F.cross_entropy(logits, y))
        metrics["val/accuracy"] = metrics["val/dry_accuracy"]
        history.append(metrics)
        run.log(metrics)
        save(folder / "history.json", history)
        criterion = (metrics["val/accuracy"], -metrics["val/dry_ce"])
        if best is None or criterion > best[0]:
            best = (criterion, epoch)
            torch.save(
                {
                    "model": model.state_dict(),
                    "method": method,
                    "epoch": epoch,
                    "seed": seed,
                    "train": (train + 1).tolist(),
                    "validation": (val + 1).tolist(),
                },
                folder / "best.pt",
            )
        if epoch in (1, 3) or epoch % 5 == 0:
            progress("line_net" if LINE else "net", fold=i, method=method, **metrics)
        if epoch - best[1] >= args.patience:
            break
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location=device, weights_only=True)["model"]
    )
    return model, best[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=[
            PRIMARY,
            "stems",
            "paired",
            "unmatched",
            "dry_only",
            "shared",
            "no_cca",
            "bands_only",
        ],
    )
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if os.environ.get("V7_GPU_UUID") and torch.cuda.device_count() != 1:
        raise RuntimeError("One GPU required for requested accelerator")
    device = torch.device("cuda:0" if os.environ.get("V7_GPU_UUID") else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08)
    data = {}
    for name in (*VIEWS, "train"):
        if not (PREP / f"token_{name}.json").exists():
            raise ValueError(f"Missing {name}")
        data[name] = arrays(f"token_{name}")
    signatures = {
        f.name: sha(f)
        for f in [
            Path(__file__),
            *sorted((REPO / "src/cfeg/embodiment").glob("*.py")),
            PREP / "ready.json",
        ]
    }
    for method in args.methods:
        for i, seed, train, val, test in folds():
            if i not in args.folds:
                continue
            folder = ROOT / "neural" / method / f"f{i}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                continue
            config = {
                "fold": i,
                "seed": seed,
                "method": method,
                "device": str(device),
                "budget": 0,
                "epochs": args.epochs,
                "patience": args.patience,
                "batch": args.batch,
                "code": signatures,
                "participants": [len(train), len(val), len(test)],
            }
            save(folder / "config.json", config)
            run = init_run(folder, f"V7-N | {method} | fold{i} s{seed}", config, "zero-label")
            with run:
                model, epoch = fit(args, data, device, i, seed, train, val, method, folder, run)
                results = {"best_epoch": epoch, "method": method, "fold": i}
                out = {"val_ids": val, "test_ids": test}
                for split, people in [("val", val), ("test", test)]:
                    for view in VIEWS if split == "test" else ("clean",):
                        scores = predict(model, data[view], people, device).cpu().numpy()
                        if not np.isfinite(scores).all():
                            raise ValueError("Invalid prediction")
                        out[f"{split}_{view}"] = scores
                        for e, name in enumerate(["dry", "wet"]):
                            if method == "dry_only" and e == 1:
                                continue
                            results[f"{split}_selected/{name}/{view}"] = float(
                                (scores[:, e].argmax(-1) == QUERY).mean()
                            )
                np.savez(folder / "predictions.npz", **out)
                run.summary.update(results)
                save(folder / "metrics.json", results)
            save(folder / "complete.json", results)
            progress("line_net" if LINE else "net", completed=True, **results)


if __name__ == "__main__":
    main()
