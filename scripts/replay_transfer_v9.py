#!/usr/bin/env python3
"""Export compact bundles and replay from 2-second EEG, one decision at a time."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from prepare_transfer_v9 import OUT, LABS, SENSORS, schedule_for
from evaluate_transfer_v9 import models, client, predict, input_rows
from embodiment_external import CHANNELS, read
from cfeg.embodiment.transfer import context
from cfeg.embodiment.protocol import ROOT, FREQ, progress, save, init_run, sha
from cfeg.embodiment.live import OnlineSSVEP

FOLDER = OUT / "incremental"


def windows(sensor):
    if sensor.startswith("zhu"):
        raw = np.load(ROOT.parent / "prepared/eeg.npy", mmap_mode="r")
        for p in range(6, 103):
            yield p, raw[p - 1, int(sensor.endswith("wet"))].reshape(120, 8, 400)
    else:
        x, frame, _, _ = read(sensor, CHANNELS)
        for sid, a in frame.groupby("subject_id"):
            yield int(str(sid).replace("sub", "")), x[a.index]


def export(sensor, nets):
    if sensor.startswith("zhu"):
        freq = FREQ
        phase = np.arange(12) % 4 * np.pi / 2
    else:
        _, freq, phase = read(sensor, CHANNELS, meta_only=True)
    ch = CHANNELS
    if sensor in ("dong2023", "nakanishi2015"):
        ch = [{"PO5": "PO7", "PO6": "PO8"}.get(n, n) for n in ch]
    bundle = {
        "format": "cfeg-v9.1",
        "held_out": sensor.split("_")[0],
        "channel_order": ch,
        "frequency_hz": freq.tolist(),
        "phase_rad": phase.tolist(),
        "sfreq": 200,
        "n_samples": 400,
        "states": [net.state_dict() for net in nets],
    }
    target = FOLDER / f"{sensor}.pt"
    torch.save(bundle, target)
    save(
        target.with_suffix(".json"),
        {**{k: v for k, v in bundle.items() if k != "states"}, "sha256": sha(target)},
    )
    return OnlineSSVEP.load(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", choices=LABS, required=True)
    lab = parser.parse_args().lab
    torch.set_num_threads(1)
    folder = FOLDER / lab
    folder.mkdir(parents=True, exist_ok=True)
    nets = models(lab)
    rows = []
    cfg = {
        "order": 0,
        "held_out": lab,
        "waveform": "preprocessed uncorrected, 8x400",
        "per_trial": True,
        "latency": "CPU compute only, excludes acquiring and preprocessing windows",
    }
    with init_run(folder, f"V9 | one window at a time | {lab}", cfg, "incremental") as run:
        for sensor in (s for s in SENSORS if s.split("_")[0] == lab):
            decoder = export(sensor, nets)
            elapsed = []
            for i, (p, a) in enumerate(windows(sensor)):
                c = client(sensor, p)
                q = schedule_for(sensor, p, c["blocks"], 0)
                if lab == "zhu":
                    q = q[48:]
                decoder.reset()
                predictions = []
                # No y, target index, timing position, sensor ID or future data
                # are passed through the decoding interface.
                for pos, index in enumerate(q):
                    t = time.perf_counter()
                    result = decoder.step(a[index])
                    elapsed.append(1000 * (time.perf_counter() - t))
                    if result["earlier_windows"] != pos:
                        raise RuntimeError("Incorrect reset")
                    predictions.append(result)
                # Reconstruct vectorized outputs only after all steps complete.
                vals = np.stack([r["scores"] for r in predictions])
                teacher = np.array([r["teacher_candidate"] for r in predictions])
                fixed = np.array([r["stateless_candidate"] for r in predictions])
                x, z, o = input_rows(c, q)
                h, g = context(z, c["freq"], o)
                _, benchmark, _ = predict(nets, x, h, g)
                y = c["y"][q]
                if fixed[0] != vals[0].argmax():
                    raise ValueError("Nonempty first query")
                rows.append(
                    {
                        "subject": p,
                        "sensor": sensor,
                        "trials": len(q),
                        "fbcca": int((teacher == y).sum()),
                        "stateless": int((fixed == y).sum()),
                        "online": int((vals.argmax(-1) == y).sum()),
                        "agreement": int((vals.argmax(-1) == benchmark.argmax(-1)).sum()),
                        "max_error": float(abs(vals - benchmark).max()),
                    }
                )
                if (i + 1) % 10 == 0:
                    progress(f"replay_{lab}", sensor=sensor, users=i + 1)
            frame = pd.DataFrame(rows)
            frame.to_csv(folder / "participants.csv", index=False)
            subset = frame[frame.sensor == sensor]
            agg = subset.sum(numeric_only=True)
            res = {
                m: float(agg[m] / agg.trials) for m in ["fbcca", "stateless", "online", "agreement"]
            }
            res.update(
                {
                    "trials": int(agg.trials),
                    "matches": int(agg.agreement),
                    "p50_ms": float(np.median(elapsed)),
                    "p95_ms": float(np.quantile(elapsed, 0.95)),
                }
            )
            run.log({f"{sensor}/{k}": v for k, v in res.items()})
            save(folder / f"{sensor}.json", res)
            progress(f"replay_{lab}", sensor=sensor, **res)
    save(folder / "complete.json", cfg)


if __name__ == "__main__":
    main()
