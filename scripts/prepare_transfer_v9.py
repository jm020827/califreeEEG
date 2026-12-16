#!/usr/bin/env python3
"""Independent client episodes for leave-one-study-out learning."""

from _bootstrap import add_src_to_path

add_src_to_path()
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cfeg.embodiment.protocol import ROOT, LINE, FREQ, arrays, save, progress, sha, REPO
from cfeg.embodiment.transfer import encode, context, evidence
from cfeg.embodiment.streaming import schedule

PLAN = REPO / "configs/experiments/embodiment_v9_heldout_20261215.json"
OUT = ROOT / "generalization"
LABS = ("zhu", "beta", "wang", "dong2023", "nakanishi2015")
SENSORS = ("zhu_dry", "zhu_wet", *LABS[1:])


def recorded(sensor):
    if sensor.startswith("zhu"):
        source = arrays("token_clean")[:, int(sensor.endswith("wet"))]
        for p, a in enumerate(source):
            yield p + 1, a.reshape(120, 12, -1), np.arange(120) % 12, FREQ, np.arange(120) // 12
    else:
        from embodiment_external import read, CHANNELS

        folder = ROOT / "external" / sensor
        freq = np.array(json.loads((folder / "ready.json").read_text())["frequencies"])
        z = np.load(folder / "tokens.npy", mmap_mode="r")
        frame, f, _ = read(sensor, CHANNELS, meta_only=True)
        if not np.allclose(freq, f):
            raise ValueError("Frequency mismatch")
        for sid, a in frame.groupby("subject_id"):
            p = int(str(sid).replace("sub", ""))
            yield p, z[a.index], a.label.values, freq, a.block.values


def schedule_for(sensor, person, blocks, rep):
    if sensor.startswith("zhu"):
        return schedule(10, 104729 * (person - 1) + rep * 1931 + 481214)
    rng = np.random.default_rng(20261215 + rep * 317 + person * 2347)
    return np.concatenate([rng.permutation(np.flatnonzero(blocks == b)) for b in np.unique(blocks)])


def prepare(sensor, item, role):
    p, x, y, freq, blocks = item
    folder = OUT / "clients" / sensor
    folder.mkdir(exist_ok=True, parents=True)
    static, vec, top, weight = encode(x)
    # Only the block membership is used to create a simulated measurement order.
    query = schedule_for(sensor, p, blocks, 0)
    if sensor.startswith("zhu"):
        query = query[48:]
    if len(query) != len(np.unique(query)):
        raise RuntimeError("Repeated query")
    path = folder / f"p{p}.npz"
    np.savez(path, static=static, vec=vec, top=top, weight=weight, blocks=blocks, freq=freq, y=y)

    def episode(order, known=None):
        earlier = None
        if known is not None:
            earlier = evidence(vec[known], y[known], np.ones(len(known), np.float32))
        signals = vec[order]
        obs = evidence(signals, top[order], weight[order])
        hist, g = context(signals, freq, obs, prior=earlier)
        return static[order], hist, g, y[order]

    if role == "val":
        batches = [episode(query)]
    else:
        # Independent randomization over source trials avoids training on the
        # released class order. Second episode uses the first block for support.
        rng = np.random.default_rng(1231452 + 71 * p)
        all_rows = rng.permutation(len(y))
        first = np.flatnonzero(blocks == blocks.min())
        later = np.flatnonzero(blocks != blocks.min())
        batches = [episode(all_rows), episode(rng.permutation(later), first)]
    return [np.concatenate(x, axis=0) for x in zip(*batches)]


def main():
    if not LINE:
        raise RuntimeError("Use corrected input folder")
    OUT.mkdir(exist_ok=True)
    roles = {}
    for sensor in SENSORS:
        lab = sensor.split("_")[0]
        people = list(recorded(sensor))
        ids = np.array([a[0] for a in people])
        if len(ids) != len(set(ids)):
            raise ValueError("Ambiguous person ID")
        eligible = ids[ids > 5] if lab == "zhu" else ids
        val = np.random.default_rng(20261215 + LABS.index(lab)).permutation(eligible)[
            : max(2, round(0.2 * len(ids)))
        ]
        roles[sensor] = {"val": val, "train": np.setdiff1d(ids, val), "all": ids}
        for role in ("train", "val"):
            cases = [item for item in people if item[0] in roles[sensor][role]]
            with ThreadPoolExecutor(3) as pool:
                jobs = list(pool.map(lambda item: prepare(sensor, item, role), cases))
            d = OUT / "source_episodes" / sensor / role
            d.mkdir(parents=True, exist_ok=True)
            for k, parts in zip(("static", "history", "gate", "label"), zip(*jobs)):
                arr = np.concatenate(parts)
                np.save(d / f"{k}.npy", arr)
            progress("episodes", sensor=sensor, role=role, rows=len(arr))
            del jobs
    if not np.array_equal(roles["zhu_dry"]["val"], roles["zhu_wet"]["val"]):
        raise ValueError("Zhu device identity mismatch")
    save(OUT / "source_split.json", roles)
    save(
        OUT / "ready.json",
        {"protocol": sha(PLAN), "encoder": sha(REPO / "src/cfeg/embodiment/transfer.py")},
    )


if __name__ == "__main__":
    main()
