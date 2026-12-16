#!/usr/bin/env python
"""Frozen pretrained REVE + C4 adapter: clean versus Gaussian-noise training.

Both arms have the same initialization, train-only normalization, allowed epoch
budget, updates per epoch, subject split, and validation checkpoint selection.
Only training-view selection changes. No foundation backbone is trained here.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

from _bootstrap import add_src_to_path
add_src_to_path()

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from cfeg.channel_evidence import ChannelEvidenceGate
from cfeg.decoder_diagnostics import subject_protocols
from cfeg.seed import seed_everything
from run_channel_evidence_study import adaptation_curve, model_inputs, predict, summarize
from run_decoder_diagnostics import batches, save_json


VIEWS = ("clean", "noise10", "noise0")
METHODS = ("C4_clean", "C4_noise_mix")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cache(root):
    manifest = pd.read_csv(root / "manifest.csv")
    identity = json.loads((root / "cache/index_identity.json").read_text())
    if manifest.sample_id.duplicated().any() or identity["sample_ids"] != manifest.sample_id.tolist():
        raise ValueError("Feature cache and manifest sample identities/order disagree")
    caches = {}
    files = {"index": digest(root / "cache/index_identity.json"), "manifest": digest(root / "manifest.csv")}
    for name in VIEWS:
        path = root / "cache" / name
        completion = json.loads((path / "complete.json").read_text())
        files[name] = digest(path / "complete.json")
        if completion.get("index_identity_sha256") != files["index"]:
            raise ValueError(f"Mismatched shared cache identity for {name}")
        caches[name] = {}
        for field, shape in (("fbcca", (40,)), ("evidence", (8, 40)), ("reve64", (64,))):
            array = np.load(path / f"{field}.npy", mmap_mode="r")
            if array.shape != (len(manifest), *shape) or not np.isfinite(array).all():
                raise ValueError(f"Invalid cache shape/values: {name}/{field}")
            caches[name][field] = array
    return manifest, caches, {"cache_files": files, "cache_identity": identity}


def feature_views(caches, train, directory):
    """The same clean-training statistics are used in both ablation arms."""
    values = np.asarray(caches["clean"]["reve64"])[train]
    mean, std = values.mean(0), values.std(0).clip(1e-6)
    np.savez(directory / "feature_stats.npz", mean=mean, std=std)
    return {name: ((np.asarray(caches[name]["reve64"]) - mean) / std).astype(np.float32) for name in VIEWS}


def mixed_inputs(caches, features, indices, view_ids, device):
    """Keep each trial's FBCCA, channel evidence, and REVE view synchronized."""
    if len(indices) != len(view_ids) or not np.isin(view_ids, np.arange(len(VIEWS))).all():
        raise ValueError("Training view selection is invalid")
    outputs = [np.empty((len(indices), *shape), dtype=np.float32) for shape in ((40,), (8, 40), (64,))]
    for view_id, name in enumerate(VIEWS):
        mask = view_ids == view_id
        selected = indices[mask]
        if not len(selected):
            continue
        for output, values in zip(outputs, (caches[name]["fbcca"], caches[name]["evidence"], features[name])):
            output[mask] = values[selected]
    return tuple(torch.from_numpy(value).to(device) for value in outputs)


def validation_scores(model, caches, features, labels, indices, device):
    return {name: float(np.mean(predict(model, caches[name], features[name], indices, device).argmax(1)
                               == labels[indices])) for name in VIEWS}


def checkpoint(path, content):
    temporary = path.with_suffix(".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def fit(args, model, caches, features, labels, split, directory, device, run, method, seed, identity):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    best_path, latest_path = directory / "best.pt", directory / "latest.pt"
    if latest_path.exists():
        latest = torch.load(latest_path, map_location=device, weights_only=True)
        if latest["identity"] != identity:
            raise ValueError("Adapter resume identity changed")
        model.load_state_dict(latest["state"])
        optimizer.load_state_dict(latest["optimizer"])
        start_epoch, best, stale, history = latest["epoch"] + 1, latest["best"], latest["stale"], latest["history"]
    else:
        scores = validation_scores(model, caches, features, labels, split.val, device)
        best, stale, start_epoch, history = float(np.mean(list(scores.values()))), 0, 1, []
        checkpoint(best_path, {"state": model.state_dict(), "epoch": 0, "val_mean_accuracy": best,
                               "val_conditions": scores, "identity": identity})
    started = time.monotonic()
    for epoch in range(start_epoch, args.epochs + 1):
        if stale >= args.patience:
            break
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        # Generate order and view choices before fitting: both arms have identical
        # trial order and update count, while the clean arm always picks view 0.
        order = rng.permutation(split.train)
        choices = rng.integers(0, len(VIEWS), size=len(order))
        if method == "C4_clean":
            choices.fill(0)
        model.train()
        total, seen = 0.0, 0
        for positions in batches(np.arange(len(order)), args.batch_size):
            indices = order[positions]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*mixed_inputs(caches, features, indices, choices[positions], device))
            loss = F.cross_entropy(logits, torch.as_tensor(labels[indices], device=device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adapter loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise ValueError("Nonfinite adapter gradient")
            optimizer.step()
            total += float(loss.detach()) * len(indices)
            seen += len(indices)
        conditions = validation_scores(model, caches, features, labels, split.val, device)
        accuracy = float(np.mean(list(conditions.values())))
        row = {"epoch": epoch, "train_loss": total / seen, "val_mean_accuracy": accuracy,
               **{f"val_{name}_accuracy": value for name, value in conditions.items()},
               **{f"train_{name}_trials": int(np.sum(choices == i)) for i, name in enumerate(VIEWS)}}
        history.append(row)
        if accuracy > best:
            best, stale = accuracy, 0
            checkpoint(best_path, {"state": model.state_dict(), "epoch": epoch,
                                   "val_mean_accuracy": best, "val_conditions": conditions, "identity": identity})
        else:
            stale += 1
        checkpoint(latest_path, {"state": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "epoch": epoch, "best": best, "stale": stale,
                                 "history": history, "identity": identity})
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        run.log(row)
        if epoch == 1 or epoch % 5 == 0:
            print(directory.name, json.dumps(row), flush=True)
            save_json(args.root / "progress.json", {"stage": "adapter_training", "run": directory.name,
                                                     **row, "heartbeat_unix": time.time()})
        if time.monotonic() - started > args.max_hours * 3600:
            break
    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected["state"])
    run.summary.update({"best/epoch": selected["epoch"], "best/val_mean_accuracy": selected["val_mean_accuracy"]})
    return selected


def calibration(model, caches, features, labels, manifest, split, device, seed, directory, run):
    """Use BETA only; the same query and locked validation-selected steps at every noise level."""
    val = split.val[manifest.iloc[split.val].dataset_id.eq("beta").to_numpy()]
    test = split.test[manifest.iloc[split.test].dataset_id.eq("beta").to_numpy()]
    validation, assignments = [], {}
    for name in VIEWS:
        curve, assignment = adaptation_curve(model, caches[name], features[name], labels, manifest, val, device, seed)
        curve["condition"] = name
        validation.append(curve)
        assignments[name] = assignment
        if not assignments["clean"].equals(assignment):
            raise ValueError("Calibration validation query changed across noise conditions")
    validation = pd.concat(validation, ignore_index=True)
    selected = {k: int(validation.loc[validation.k.eq(k)].groupby("steps").accuracy.mean().idxmax()) for k in (1, 2)}
    validation.to_csv(directory / "calibration_val.csv", index=False)
    assignments["clean"].to_csv(directory / "calibration_val_split.csv", index=False)
    save_json(directory / "calibration_selected_steps.json", selected)
    results = []
    test_assignment = None
    for name in VIEWS:
        curve, assignment = adaptation_curve(model, caches[name], features[name], labels, manifest, test, device, seed, selected)
        if test_assignment is not None and not test_assignment.equals(assignment):
            raise ValueError("Calibration test query changed across noise conditions")
        test_assignment = assignment
        curve["condition"] = name
        query_ids = set(assignment.loc[assignment.role.eq("query"), "sample_id"])
        query = test[manifest.iloc[test].sample_id.isin(query_ids).to_numpy()]
        per_subject = {}
        for subject in manifest.iloc[query].subject_id.unique():
            indices = query[manifest.iloc[query].subject_id.eq(subject).to_numpy()]
            per_subject[subject] = float(np.mean(caches[name]["fbcca"][indices].argmax(1) == labels[indices]))
        curve["fbcca_query_accuracy"] = curve.subject_id.map(per_subject)
        results.append(curve)
        for k, group in curve.groupby("k"):
            run.summary[f"calibration/{name}/k{k}/accuracy"] = float(group.accuracy.mean())
            run.summary[f"calibration/{name}/k{k}/delta_fbcca"] = float((group.accuracy - group.fbcca_query_accuracy).mean())
    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(directory / "calibration_test.csv", index=False)
    test_assignment.to_csv(directory / "calibration_test_split.csv", index=False)
    return combined.groupby(["condition", "k"], as_index=False).agg(
        accuracy=("accuracy", "mean"), fbcca_query_accuracy=("fbcca_query_accuracy", "mean"),
        support_trials=("support_trials", "first"), query_trials=("query_trials", "first")).to_dict("records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--protocols", nargs="+", choices=("pooled", "wang_to_beta"), default=["pooled", "wang_to_beta"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-hours", type=float, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-calibration", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.max_hours) <= 0:
        raise ValueError("Training limits must be positive")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one assigned GPU to the adapter runner")
    manifest, caches, cache_identity = load_cache(args.root)
    labels = manifest.label.to_numpy(np.int64)
    fingerprints = {str(p): digest(p) for p in [Path(__file__), Path("src/cfeg/channel_evidence.py"),
                  Path("scripts/run_channel_evidence_study.py"), Path("src/cfeg/decoder_diagnostics.py")]}
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"cache_identity": cache_identity, "source_hashes": fingerprints,
                   "pretrained_backbone": "brain-bzh/reve-base", "backbone_frozen": True,
                   "trainable_component": "C4 adaptive channel-evidence gate, 2344 parameters",
                   "head_rule": "FBCCA + 0.5*(learned channel evidence - uniform channel evidence)",
                   "normalization": "shared clean training subjects only",
                   "checkpoint_selection": "mean validation accuracy over clean, 10dB, 0dB; epoch zero eligible",
                   "augmentation": "one view/trial/epoch; uniform clean/10dB/0dB; same updates per epoch and maximum epoch budget; independent early stopping",
                   "noise_scope": "synthetic additive Gaussian noise, not observed hardware/electrode failure",
                   "difference_from_prior_study": "three-condition validation replaces clean-only selection; compare new paired control",
                   "calibration": "BETA; nested 0/1/2 trials per class; fixed query; common steps from validation conditions"})
    study_path = args.root / "adapter_study.json"
    if study_path.exists() and json.loads(study_path.read_text()) != config:
        raise ValueError("Study inputs/configuration changed; choose a new output root")
    save_json(study_path, config)
    import wandb
    all_results, all_calibration = [], []
    for seed in args.seeds:
        for protocol in args.protocols:
            split = subject_protocols(manifest, seed)[protocol]
            for method in args.methods:
                name = f"{protocol}_{method}_s{seed}"
                directory = args.root / name
                directory.mkdir(exist_ok=True)
                done = directory / "complete.json"
                if done.exists():
                    old = json.loads(done.read_text())
                    all_results.extend(old["results"])
                    all_calibration.extend(old.get("calibration", []))
                    continue
                seed_everything(seed)
                assignment = manifest[["sample_id", "dataset_id", "subject_id", "label"]].copy()
                assignment["split"] = "unused"
                for part in ("train", "val", "test"):
                    assignment.loc[getattr(split, part), "split"] = part
                assignment.to_csv(directory / "split.csv", index=False)
                features = feature_views(caches, split.train, directory)
                model = ChannelEvidenceGate("adaptive").to(device)
                run_state = directory / "wandb.json"
                previous = json.loads(run_state.read_text()) if run_state.exists() else {}
                run = wandb.init(entity=os.environ["WANDB_ENTITY"], project=os.environ["WANDB_PROJECT"],
                    dir=os.environ["WANDB_DIR"], mode="online", group=args.root.name,
                    name=f"20261013_pretrainedREVE_adapter_{name}",
                    tags=["calibration-free", "pretrained-REVE-frozen", "adapter-only", "Gaussian-noise", method, protocol],
                    config={**config, "seed": seed, "method": method, "protocol": protocol},
                    id=previous.get("id"), resume="must" if previous else None)
                save_json(run_state, {"id": run.id, "url": run.url, "name": run.name})
                try:
                    identity = {"config": config, "seed": seed, "protocol": protocol, "method": method}
                    selected = fit(args, model, caches, features, labels, split, directory, device, run, method, seed, identity)
                    results = []
                    for condition in VIEWS:
                        destination = directory / condition
                        destination.mkdir(exist_ok=True)
                        scores = predict(model, caches[condition], features[condition], split.test, device)
                        rows = summarize(destination, manifest, split.test, scores, caches[condition]["fbcca"][split.test],
                            protocol=protocol, method=method, seed=seed, condition=condition,
                            best_epoch=selected["epoch"], best_val_mean=selected["val_mean_accuracy"], trainable_parameters=2344)
                        for row in rows:
                            indices = split.test[manifest.iloc[split.test].dataset_id.eq(row["dataset"]).to_numpy()]
                            row["fbcca_accuracy"] = float(np.mean(caches[condition]["fbcca"][indices].argmax(1) == labels[indices]))
                            run.summary[f"test/{condition}/{row['dataset']}/accuracy"] = row["accuracy"]
                            run.summary[f"test/{condition}/{row['dataset']}/fbcca_accuracy"] = row["fbcca_accuracy"]
                            run.summary[f"test/{condition}/{row['dataset']}/delta_fbcca"] = row["paired_delta_fbcca"]
                        results.extend(rows)
                    curves = []
                    if protocol == "pooled" and not args.skip_calibration:
                        curves = calibration(model, caches, features, labels, manifest, split, device, seed, directory, run)
                        curves = [{"method": method, "protocol": protocol, "seed": seed, **row} for row in curves]
                    run.summary["trainable_parameters"] = sum(p.numel() for p in model.parameters())
                    run.summary["backbone_trained"] = False
                    save_json(done, {"results": results, "calibration": curves, "wandb_url": run.url,
                                     "finished_unix": time.time()})
                    all_results.extend(results)
                    all_calibration.extend(curves)
                    pd.DataFrame(all_results).to_csv(args.root / "adapter_summary.csv", index=False)
                    pd.DataFrame(all_calibration).to_csv(args.root / "calibration_summary.csv", index=False)
                    print("COMPLETE", name, json.dumps(results), flush=True)
                except BaseException as exc:
                    save_json(directory / "failure.json", {"error": repr(exc), "at_unix": time.time()})
                    run.finish(exit_code=1)
                    raise
                else:
                    run.finish()
    save_json(args.root / "adapter_finished.json", {"results": all_results, "calibration": all_calibration,
                                                    "finished_unix": time.time()})
    save_json(args.root / "progress.json", {"stage": "finished", "heartbeat_unix": time.time()})


if __name__ == "__main__":
    main()
