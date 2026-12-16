"""All participant indices are zero based internally. Persist publisher IDs in CSV."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import time
import numpy as np

REPO = Path(__file__).resolve().parents[3]
STUDY = REPO / "configs/experiments/embodiment_v7_20261215.json"
PLAN = json.loads(STUDY.read_text())
EXPERIMENTS = Path(
    os.environ.get("CFEG_EXPERIMENT_ROOT", "/mnt/ssd3/jm020827/califreeEEG/experiments")
)
ROOT = Path(os.environ.get("CFEG_V7_ROOT", EXPERIMENTS / "20261215/embodiment_v7"))
OLD = EXPERIMENTS / "20261208/wearable_conditions_v1"
PREP = ROOT / "prepared"
LINE = ROOT.name == "line"
FREQ = np.arange(9.25, 15.0, 0.5)
ELECTRODES = ("dry", "wet")
BUDGETS = (0, 12, 24, 48)
SEEDS = PLAN["v6_splits"]
QUERY = np.tile(np.arange(12), 6)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item(),
        )
        + "\n"
    )
    tmp.replace(path)


def folds(legacy=False):
    audit = np.asarray(PLAN["fixed_audit_only_train"]) - 1
    eligible = np.setdiff1d(np.arange(102), audit)
    groups = np.array_split(
        np.random.default_rng(PLAN["primary_folds"]["seed"]).permutation(eligible), 5
    )
    for i, seed in enumerate(SEEDS):
        if legacy:
            perm = np.random.default_rng(seed).permutation(eligible)
            test, valid = perm[:20], perm[20:40]
        else:
            test, valid = groups[i], groups[(i + 1) % 5]
        train = np.setdiff1d(np.arange(102), np.r_[valid, test])
        if len(np.unique(np.r_[train, valid, test])) != 102 or not np.isin(audit, train).all():
            raise RuntimeError("Invalid split")
        yield i, seed, train, valid, test


def init_run(directory, name, config, kind):
    import wandb

    folder = ROOT / "wandb"
    folder.mkdir(parents=True, exist_ok=True)
    old = directory / "wandb.json"
    key = json.loads(old.read_text())["id"] if old.exists() else None
    run = wandb.init(
        entity=os.getenv("WANDB_ENTITY", "jm020827"),
        project=os.getenv("WANDB_PROJECT", "calibration-free-eeg"),
        group=PLAN["study"],
        job_type=kind,
        name=("50Hz removed | " if LINE else "") + name,
        dir=str(folder),
        mode="online",
        config={**config, "protocol_sha256": sha(STUDY), "line_rejection": LINE},
        id=key,
        resume="allow" if key else None,
        settings=wandb.Settings(init_timeout=90, disable_git=True, save_code=False),
    )
    save(old, {"id": run.id, "url": run.url, "name": name})
    return run


def progress(stage, **fields):
    row = {"stage": stage, "timestamp": time.time(), **fields}
    print(json.dumps(row), flush=True)
    save(ROOT / f"{stage}_progress.json", row)


def arrays(name):
    return np.load(PREP / f"{name}.npy", mmap_mode="r")


def seed_all(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def zscore(x):
    return (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), 1e-7)
