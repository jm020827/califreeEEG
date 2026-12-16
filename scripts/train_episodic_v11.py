#!/usr/bin/env python3
"""Source-only episodic training followed by optional cross-device commissioning."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
from dataclasses import dataclass
import json
import numpy as np
import torch
from torch.nn import functional as F
from cfeg.embodiment.episodic import EpisodicDecoder, kernel
from cfeg.embodiment.protocol import REPO, LINE, folds, progress, init_run, save, sha, seed_all
from prepare_transfer_v9 import OUT as BASE, schedule_for, LABS
from train_transfer_v9 import check_episodes, SEEDS
from evaluate_transfer_v9 import client

OUT = BASE / "episodic"
PLAN = REPO / "configs/experiments/embodiment_v11_causal_20261215.json"
SOURCE = tuple(lab for lab in LABS if lab != "zhu")
DEVICE = {"wet": ("zhu_wet",), "dry": ("zhu_dry",), "joint": ("zhu_dry", "zhu_wet")}
ALL = ("hard", "soft", *DEVICE)
CODE = REPO / "src/cfeg/embodiment/episodic.py"


def directory(arm, seed, fold):
    return OUT / "models" / arm / f"s{seed}" / ("external" if fold is None else f"fold{fold}")


@dataclass
class Cohort:
    x: torch.Tensor
    v: torch.Tensor
    y: torch.Tensor
    k: torch.Tensor
    order: torch.Tensor
    ids: tuple

    def sample(self, rows, count=4, length=32):
        r = rows[torch.randint(len(rows), (count,))]
        q = torch.rand(count, self.x.shape[1]).argsort(-1)[:, :length]
        return self.x[r[:, None], q], self.v[r[:, None], q], self.y[r[:, None], q]


def cohort(sensor):
    split = json.loads((BASE / "source_split.json").read_text())[sensor]
    ids = tuple(split["all"])
    all_x, all_v, all_y, orders = [], [], [], []
    freq = None
    for i in ids:
        c = client(sensor, i)
        if freq is not None and not np.array_equal(freq, c["freq"]):
            raise ValueError("Inconsistent cohort")
        freq = c["freq"]
        all_x.append(c["static"])
        all_v.append(c["vec"])
        all_y.append(c["y"])
        idx = schedule_for(sensor, i, c["blocks"], 0)
        orders.append(idx[48:] if sensor.startswith("zhu") else idx)
    x, v, y, order = (torch.from_numpy(np.stack(a)) for a in (all_x, all_v, all_y, orders))
    return Cohort(
        x, v, y.long(), kernel(torch.as_tensor(freq, dtype=torch.float32)), order.long(), ids
    )


def partition(pack, fold):
    split = json.loads((BASE / "source_split.json").read_text())
    tr, va, records = {}, {}, {}
    for sensor, c in pack.items():
        if fold is None:
            if sensor not in SOURCE:
                raise ValueError("Unexpected source")
            train, valid, exclude = split[sensor]["train"], split[sensor]["val"], []
        else:
            if not sensor.startswith("zhu"):
                raise ValueError("Unexpected device")
            _, _, a, b, o = list(folds())[fold]
            train, valid, exclude = (list(map(int, u + 1)) for u in (a, b, o))
        if (
            set(train) & set(valid)
            or set(exclude) & (set(train) | set(valid))
            or set(train + valid + exclude) != set(c.ids)
        ):
            raise RuntimeError("Subject leakage")
        tr[sensor] = torch.tensor([c.ids.index(i) for i in train])
        va[sensor] = torch.tensor([c.ids.index(i) for i in valid])
        records[sensor] = {"train": train, "val": valid, "excluded": exclude}
    return tr, va, records


def restore(arm, seed, fold=None):
    directory_ = directory(arm, seed, fold)
    done = json.loads((directory_ / "complete.json").read_text())
    path = directory_ / "best.pt"
    if done["checkpoint"] != sha(path) or done["plan"] != sha(PLAN) or done["code"] != sha(CODE):
        raise ValueError("Checkpoint or source changed")
    cp = torch.load(path, weights_only=True, map_location="cpu")
    if (cp["arm"], cp["seed"], cp["fold"]) != (arm, seed, fold):
        raise ValueError("Model identity")
    model = EpisodicDecoder("hard" if arm == "hard" else "soft")
    if arm in DEVICE:
        model.attach()
    model.load_state_dict(cp["model"])
    return model.eval()


@torch.inference_mode()
def validation(model, pack, va):
    model.eval()
    metrics = {}
    values = []
    for sensor, c in pack.items():
        rows = []
        for batch in va[sensor].split(3):
            j = batch[:, None]
            q = c.order[batch]
            x, v, y = c.x[j, q], c.v[j, q], c.y[j, q]
            base, first, last = model(x, v, c.k)
            if not torch.equal(last[:, 0], base[:, 0]):
                raise RuntimeError("Invalid first prediction")
            cols = [(o.argmax(-1) == y).double().mean(1) for o in (base, first, last)]
            loss = F.cross_entropy(last.transpose(1, 2), y, reduction="none").mean(1)
            rows.append(torch.stack([*cols, loss], 1))
        averages = torch.cat(rows).mean(0).tolist()
        values.append(averages)
        metrics[f"val/{sensor}"] = averages[2]
    for k, a in zip(("stateless", "first_pass", "accuracy", "ce"), np.mean(values, 0)):
        metrics["val/" + k] = float(a)
    return metrics


def fit(arm, seed, fold, pack):
    path = directory(arm, seed, fold)
    if (path / "complete.json").is_file():
        restore(arm, seed, fold)
        return
    path.mkdir(parents=True, exist_ok=True)
    commissioning = arm in DEVICE
    tr, va, users = partition(pack, fold)
    seed_all(seed if fold is None else seed + 7919 * (fold + 1))
    if commissioning:
        model = restore("soft", seed).attach()
    else:
        model = EpisodicDecoder(arm)
        n = sum(len(tr[s]) * c.x.shape[1] * c.x.shape[2] for s, c in pack.items())
        sm = sum(c.x[tr[s]].sum((0, 1, 2)) for s, c in pack.items()) / n
        sq = sum(c.x[tr[s]].square().sum((0, 1, 2)) for s, c in pack.items()) / n
        model.center.copy_(sm)
        model.scale.copy_((sq - sm.square()).clamp_min(0.0004).sqrt())
    saved = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("physical.")}
    count = 18 if commissioning else 20
    steps = 24 if commissioning else 48
    params = [t for t in model.parameters() if t.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=count, eta_min=0.0002)
    cfg = dict(
        seed=seed,
        arm=arm,
        fold=fold,
        epochs=count,
        steps_per_epoch=steps,
        batch=4,
        length=32,
        sensors=list(pack),
        personal_labels=0,
        plan=sha(PLAN),
        code=sha(CODE),
        parameters=sum(t.numel() for t in params),
        freeze=commissioning,
    )
    if commissioning:
        cfg["source_checkpoint"] = sha(directory("soft", seed, None) / "best.pt")
    save(path / "users.json", users)
    save(path / "config.json", cfg)
    tag = f"{arm} {seed}" + (f" fold {fold}" if commissioning else " exclude Zhu")
    with init_run(
        path, "V11 | " + tag, cfg, "episodic-device" if commissioning else "episodic-source"
    ) as run:
        best = None
        history = []
        for epoch in range(1, count + 1):
            model.train()
            loss_sum = 0.0
            for i in torch.randperm(steps).tolist():
                s = list(pack)[i % len(pack)]
                x, v, y = pack[s].sample(tr[s])
                outputs = model(x, v, pack[s].k)
                loss = sum(
                    weight * F.cross_entropy(a.transpose(1, 2), y)
                    for weight, a in zip((0.5, 0.5, 1.0), outputs)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
                opt.step()
                loss_sum += float(loss.detach()) / steps
            sched.step()
            scores = validation(model, pack, va)
            row = {"epoch": epoch, "train/loss": loss_sum, **scores}
            history.append(row)
            run.log(row)
            save(path / "history.json", history)
            key = (scores["val/accuracy"], -scores["val/ce"])
            if best is None or key > best[0]:
                best = (key, epoch)
                torch.save({**cfg, "epoch": epoch, "model": model.state_dict()}, path / "best.pt")
            if epoch in (1, 5, 10, 15, count):
                progress(f"v11_{arm}_{seed}", fold=fold, **row)
        if commissioning and any(
            not torch.equal(v, model.state_dict()[k]) for k, v in saved.items()
        ):
            raise RuntimeError("Source decoder changed")
        meta = {
            "chosen_epoch": best[1],
            "best_validation": best[0][0],
            "checkpoint": sha(path / "best.pt"),
            "code": sha(CODE),
            "plan": sha(PLAN),
            "frozen_verified": commissioning,
        }
        run.summary.update(meta)
    save(path / "complete.json", meta)
    progress(f"v11_{arm}_{seed}", fold=fold, done=True, **meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--arm", choices=ALL, required=True)
    args = p.parse_args()
    if not LINE:
        raise RuntimeError("Missing corrected root")
    torch.set_num_threads(1)
    check_episodes()
    sensors = DEVICE[args.arm] if args.arm in DEVICE else SOURCE
    pack = {s: cohort(s) for s in sensors}
    for f in range(5) if args.arm in DEVICE else [None]:
        fit(args.arm, args.seed, f, pack)


if __name__ == "__main__":
    main()
