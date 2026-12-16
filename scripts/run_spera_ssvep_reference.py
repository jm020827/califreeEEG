#!/usr/bin/env python
"""Fixed FBCCA reference on the SPERA study's exact SSVEP test subjects/noise."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from run_spera_benchmark import batches, deterministic_noise, load_corpus, metrics, save_json, sha256_file
from cfeg.channel_evidence import FilterBankEvidence


OCCIPITAL_NAMES = ["PZ", "PO3", "PO4", "POZ", "PO7", "O1", "OZ", "O2"]


def reference_inputs(metadata, class_map, labels):
    if int(max(labels)) + 1 != 40 or len(class_map) != 40:
        raise ValueError("This FBCCA reference requires the canonical 40-class SSVEP task")
    frequencies = [float(class_map[str(i)]["stimulus_frequency_hz"]) for i in range(40)]
    if not np.allclose(frequencies, 8 + 0.2 * np.arange(40), atol=1e-8, rtol=0):
        raise ValueError("Class mapping is not the verified ascending 8:0.2:15.8 Hz mapping")
    names = [name.upper() for name in metadata["channel_names"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate channel names in processed inputs")
    missing = set(OCCIPITAL_NAMES) - set(names)
    if missing:
        raise ValueError(f"FBCCA occipital inputs are missing: {sorted(missing)}")
    return frequencies, [names.index(name) for name in OCCIPITAL_NAMES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class-map", type=Path, required=True)
    parser.add_argument("--group", default="spera_corpus_subjectheld_20261013")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    arrays, metadata, manifest, split, identity = load_corpus(args.data)
    if args.data.name != "pooled_ssvep":
        raise ValueError("FBCCA task is restricted to the verified pooled_ssvep corpus")
    class_map = json.loads(args.class_map.read_text())
    frequencies, channels = reference_inputs(metadata, class_map, arrays["labels"])
    if arrays["eeg"].shape[-1] != 400:
        raise ValueError("This fixed reference requires the same 2-second SSVEP windows")
    config = {"method": "F0_FBCCA_no_training", "data_identity": identity,
              "frequencies_hz": frequencies, "channels": OCCIPITAL_NAMES,
              "class_map_sha256": sha256_file(args.class_map), "noise_seed": 731927,
              "noise_conditions": ["clean", "gaussian_10dB", "gaussian_0dB"],
              "harmonics": 5, "filter_bands": 5, "sfreq": 200, "n_times": 400,
              "reference_runner_sha256": sha256_file(__file__),
              "shared_runner_sha256": sha256_file(Path(__file__).with_name("run_spera_benchmark.py"))}
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Reference output belongs to another dataset/configuration")
    save_json(config_path, config)
    import wandb
    state_path = args.output / "wandb.json"
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    run = wandb.init(entity=os.environ.get("WANDB_ENTITY", "jm020827"),
                     project=os.environ.get("WANDB_PROJECT", "calibration-free-eeg"),
                     dir=os.environ["WANDB_DIR"], mode="online", group=args.group,
                     name=f"{args.group}_pooled_ssvep_F0_FBCCA_no_training", config=config,
                     tags=["spera-preparation", "pooled_ssvep", "subject-held", "fbcca", "no-training"],
                     id=previous.get("id"), resume="must" if previous else None)
    save_json(state_path, {"id": run.id, "url": run.url, "name": run.name})
    try:
        device = torch.device(args.device)
        reference = FilterBankEvidence(frequencies, 200, 400).to(device).eval()
        indices = split[2]
        results = {}
        for name, snr in (("clean", None), ("gaussian_10dB", 10), ("gaussian_0dB", 0)):
            scores_path = args.output / f"scores_{name}.npz"
            if scores_path.exists():
                cached = np.load(scores_path)
                if not np.array_equal(cached["indices"], indices):
                    raise ValueError("Saved reference scores have different sample ordering")
                logits = cached["logits"]
            else:
                outputs = []
                for part in batches(indices, args.batch_size):
                    # Generate all channels first: matches the exact deterministic noise
                    # realizations seen by the full-channel REVE/SPERA benchmark.
                    x = deterministic_noise(arrays["eeg"][part], part, snr)[:, channels]
                    with torch.inference_mode():
                        score, _ = reference(torch.tensor(x, device=device))
                    if not torch.isfinite(score).all():
                        raise ValueError("Nonfinite FBCCA score")
                    outputs.append(score.cpu().numpy())
                    save_json(args.output / "state.json", {"status": "evaluating", "condition": name,
                              "samples": sum(map(len, outputs)), "total": len(indices),
                              "heartbeat_unix": time.time()})
                logits = np.concatenate(outputs)
                np.savez_compressed(scores_path, logits=logits, indices=indices)
            result = metrics(arrays["labels"][indices], logits, arrays["subjects"][indices], 40)
            predictions = manifest.iloc[indices].copy()
            predictions["prediction"] = logits.argmax(-1)
            predictions["correct"] = predictions.prediction == predictions.label
            predictions.to_csv(args.output / f"predictions_{name}.csv", index=False)
            predictions.groupby("subject_id").agg(trials=("correct", "size"), accuracy=("correct", "mean")).to_csv(
                args.output / f"subjects_{name}.csv")
            if "dataset_id" in predictions:
                result["by_dataset"] = {
                    str(dataset): {"accuracy": float(frame.correct.mean()), "trials": len(frame),
                                   "subjects": int(frame.subject_id.nunique())}
                    for dataset, frame in predictions.groupby("dataset_id")}
            results[name] = result
            run.log({f"test/{name}/{key}": value for key, value in result.items() if key != "by_dataset"})
            run.summary.update({f"test/{name}/{key}": value for key, value in result.items()})
            print(json.dumps({"condition": name, "result": result}), flush=True)
        run.summary["trainable_parameters"] = 0
        save_json(args.output / "results.json", {"config": config, "test": results, "wandb_url": run.url})
        save_json(args.output / "state.json", {"status": "completed", "heartbeat_unix": time.time()})
    except BaseException as exc:
        save_json(args.output / "state.json", {"status": "failed", "error": repr(exc), "heartbeat_unix": time.time()})
        run.finish(exit_code=1)
        raise
    else:
        run.finish()


if __name__ == "__main__":
    main()
