#!/usr/bin/env python
"""One-GPU, restartable channel-evidence study with train-only feature statistics."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
import yaml
from run_decoder_diagnostics import batches, save_json

from cfeg.channel_evidence import (
    ChannelEvidenceGate,
    FilterBankEvidence,
    fixed_query_partition,
    quality_features,
)
from cfeg.data import prepare_mat as mat
from cfeg.data.collate import collate_eeg
from cfeg.data.datasets import EEGProcessedDataset, ssvep_directory
from cfeg.data.label_mapping import remap_source_label
from cfeg.data.preprocess import CanonicalChannelMap, PreprocessConfig, preprocess_trial
from cfeg.decoder_diagnostics import OCCIPITAL_IDS, ReferenceCCA, subject_protocols
from cfeg.models.backbones.reve import REVEBackbone, extract_reve_tokens
from cfeg.seed import seed_everything

METHODS = ("C0_cca", "C1_fbcca", "C2_static", "C3_eeg", "C4_reve")


def now():
    return datetime.now(timezone.utc).isoformat()


def track(args, name, **config):
    return wandb.init(
        entity=os.environ["WANDB_ENTITY"],
        project=os.environ["WANDB_PROJECT"],
        dir=os.environ["WANDB_DIR"],
        mode="offline" if args.offline else "online",
        group=args.root.name,
        name=name,
        tags=["channel-evidence", "single-gpu", "frequency-anchored"],
        config={
            "epochs": args.epochs,
            "patience": args.patience,
            "correction": 0.5,
            "source_cache": str(args.source_cache),
            **config,
        },
    )


def audit_inputs(args, dataset, manifest, device):
    identity = json.loads((args.source_cache / "complete.json").read_text())["identity"]
    if identity["sample_ids"] != manifest.sample_id.tolist():
        raise ValueError("Cache sample order differs from current manifest")
    for name, previous in identity["assets"].items():
        stat = Path(name).stat()
        if previous != {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}:
            raise ValueError(f"Source asset changed: {name}")
    revision = (
        (Path(os.environ["HF_HUB_CACHE"]) / "models--brain-bzh--reve-base/refs/main")
        .read_text()
        .strip()
    )
    if identity["revision"] != revision or identity["occipital_ids"] != OCCIPITAL_IDS:
        raise ValueError("REVE revision or channel selection changed")
    arrays = {
        name: np.load(args.source_cache / f"{name}.npy", mmap_mode="r")
        for name in ("eeg", "reve_occ8", "cca")
    }
    if arrays["eeg"].shape != (len(dataset), 64, 400):
        raise ValueError("Unexpected cached EEG shape")
    if arrays["reve_occ8"].shape != (len(dataset), 4096):
        raise ValueError("Unexpected REVE cache shape")
    freqs = [float(dataset.class_map[str(i)]["stimulus_frequency_hz"]) for i in range(40)]
    np.testing.assert_allclose(freqs, np.arange(40) * 0.2 + 8, atol=1e-4)
    rows = []
    selected = []
    cmap = CanonicalChannelMap.from_yaml()
    for name in ("wang", "beta"):
        subset = manifest.loc[manifest.dataset_id.eq(name)]
        cfg = yaml.safe_load(Path(f"configs/data/{name}.yaml").read_text())
        pcfg = PreprocessConfig.from_dict(cfg["preprocess"])
        np.testing.assert_allclose(subset.window_start_sec, pcfg.window_start_sec)
        np.testing.assert_allclose(subset.sfreq_processed, 200)
        np.testing.assert_allclose(subset.window_duration_sec, 2)
        root = next(p for p in dataset.roots if p.name == ssvep_directory(name))
        with h5py.File(root / "signals.h5", "r") as h5:
            # The public writer uses y; reject labels inconsistent with the manifest.
            np.testing.assert_array_equal(h5["y"][:], subset.label.to_numpy())
        # Recreate three raw records from one source file per dataset, not the entire corpus.
        file_rows = subset.loc[subset.source_file.eq(subset.iloc[0].source_file)]
        raw = mat._load_arrays(Path(file_rows.iloc[0].source_file))
        _, data = mat._select_data_array(raw, expected_channels=64)
        trials = mat._to_trials_channels_time(data, expected_channels=64)
        labels = mat._extract_labels(
            raw, len(trials), n_targets=40, data=data, expected_channels=64
        )
        names = mat._extract_channel_names(raw, 64) or cfg["channel_names"]
        source_freqs = (
            mat._extract_numeric_vector(raw, mat.FREQUENCY_KEYS, 40) or cfg["class_frequencies"]
        )
        sfreq = mat._extract_scalar(raw, mat.SFREQ_KEYS) or cfg["raw_sfreq"]
        for index in file_rows.index[[0, len(file_rows) // 2, len(file_rows) - 1]]:
            row = manifest.loc[index]
            sample = dataset[int(index)]
            reconstructed, mask, _, _ = preprocess_trial(
                trials[int(row.trial_id)], names, sfreq, pcfg, cmap
            )
            label, frequency = remap_source_label(
                int(labels[int(row.trial_id)]), source_freqs, freqs
            )
            if label != int(row.label):
                raise ValueError(f"Raw label mismatch: {row.sample_id}")
            np.testing.assert_array_equal(mask, sample.channel_mask)
            np.testing.assert_allclose(reconstructed, sample.x, atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(arrays["eeg"][index], sample.x, atol=1e-7)
            selected.append(int(index))
            rows.append(
                {
                    "sample_id": row.sample_id,
                    "frequency": frequency,
                    "raw_max_abs_error": float(np.abs(reconstructed - sample.x).max()),
                }
            )
    batch = collate_eeg([dataset[i] for i in selected])
    x = batch["x"].to(device)
    cond = {k: v.to(device) for k, v in batch["cond"].items()}
    scorer = ReferenceCCA(freqs, 200, 400).to(device)
    with torch.inference_mode():
        cca = scorer(x[:, [i - 1 for i in OCCIPITAL_IDS]]).cpu().numpy()
    np.testing.assert_allclose(cca, arrays["cca"][selected], atol=2e-5, rtol=2e-5)
    backbone = (
        REVEBackbone(
            {
                "hf_model": "brain-bzh/reve-base",
                "hf_positions": "brain-bzh/reve-positions",
                "local_files_only": True,
                "freeze": True,
            }
        )
        .to(device)
        .eval()
    )
    names64 = [cmap.id_to_name[i] for i in range(1, 65)]
    keep, _, _ = backbone._resolve_positions(names64)
    occ = [[i + 1 for i in keep].index(i) for i in OCCIPITAL_IDS]
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        output = backbone(x, cond, return_tokens=True)
    tokens = output.tokens.float().reshape(len(x), len(keep), -1, backbone.d_model)
    representation = tokens[:, occ].mean(2).flatten(1).cpu().numpy()
    old_representation = np.asarray(arrays["reve_occ8"][selected])
    relative_error = np.linalg.norm(representation - old_representation, axis=1) / np.maximum(
        np.linalg.norm(old_representation, axis=1), 1e-8
    )
    if not np.isfinite(relative_error).all() or relative_error.max() > 0.01:
        raise ValueError(f"Large REVE cache drift: {relative_error}")
    report = {
        "passed_at": now(),
        "samples": rows,
        "all_h5_labels_checked": True,
        "source_identity_verified": True,
        "reve_cache_spot_checked": True,
        "reve_cache_relative_l2_errors": relative_error.tolist(),
        "reve_features_will_be_recomputed": True,
        "raw_audit_scope": "one subject and three trials per dataset, not full raw audit",
        "n_trials": len(manifest),
        "revision": revision,
        "channels": [cmap.id_to_name[i] for i in OCCIPITAL_IDS],
    }
    save_json(args.root / "input_audit.json", report)
    del backbone, output, tokens, x
    torch.cuda.empty_cache()
    print("INPUT AUDIT PASSED", report, flush=True)
    return arrays, freqs, identity


def build_cache(args, arrays, frequencies, identity, device):
    root = args.root / "cache"
    root.mkdir(exist_ok=True)
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    done = root / "complete.json"
    if done.exists():
        if json.loads(done.read_text())["source_signature"] != signature:
            raise ValueError("Evidence cache source changed")
        return {
            k: np.load(root / f"{k}.npy", mmap_mode="r")
            for k in ("fbcca", "evidence", "quality", "reve64")
        }
    run = track(args, f"{args.root.name}_input_audit_and_cache", stage="cache")
    try:
        model = FilterBankEvidence(frequencies).to(device).eval()
        backbone = (
            REVEBackbone(
                {
                    "hf_model": "brain-bzh/reve-base",
                    "hf_positions": "brain-bzh/reve-positions",
                    "local_files_only": True,
                    "freeze": True,
                }
            )
            .to(device)
            .eval()
        )
        names = [backbone.canonical_map.id_to_name[i] for i in range(1, 65)]
        keep, positions, _ = backbone._resolve_positions(names)
        positions = positions.to(device)
        occ = [[i + 1 for i in keep].index(i) for i in OCCIPITAL_IDS]
        projection = np.random.default_rng(20261003).normal(size=(4096, 64)).astype("float32")
        projection /= np.sqrt(4096)
        np.save(root / "reve_projection.npy", projection)
        projection_tensor = torch.from_numpy(projection).to(device)
        output = {
            k: np.lib.format.open_memmap(
                root / f"{k}.npy", mode="w+", dtype="float32", shape=(len(arrays["eeg"]), *shape)
            )
            for k, shape in (
                ("fbcca", (40,)),
                ("evidence", (8, 40)),
                ("quality", (64,)),
                ("reve64", (64,)),
            )
        }
        start = time.monotonic()
        for count, indices in enumerate(batches(np.arange(len(arrays["eeg"])), 64), 1):
            x = torch.from_numpy(np.array(arrays["eeg"][indices], copy=True)).to(device)
            score, evidence = model(x[:, [i - 1 for i in OCCIPITAL_IDS]])
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                encoded = backbone._forward_reve(
                    x[:, keep], positions.unsqueeze(0).expand(len(x), -1, -1)
                )
            tokens = (
                extract_reve_tokens(encoded)
                .float()
                .reshape(len(x), len(keep), -1, backbone.d_model)
            )
            values = {
                "fbcca": score,
                "evidence": evidence,
                "quality": quality_features(evidence),
                "reve64": tokens[:, occ].mean(2).flatten(1) @ projection_tensor,
            }
            for key, value in values.items():
                if not torch.isfinite(value).all():
                    raise ValueError(f"Nonfinite {key}")
                output[key][indices] = value.cpu().numpy()
            if count == 1 or count % 10 == 0:
                elapsed = time.monotonic() - start
                progress = {"cache/trials": int(indices[-1] + 1), "cache/elapsed_sec": elapsed}
                run.log(progress)
                print("CACHE", progress, flush=True)
                save_json(args.root / "progress.json", {"stage": "cache", **progress, "at": now()})
        for value in output.values():
            value.flush()
        save_json(
            done,
            {
                "source_signature": signature,
                "finished_at": now(),
                "filter_pass": "8*i to 90 Hz",
                "filter_stop": "8*i-2 to 99 Hz",
                "n_bands": 5,
                "processed_window_filtering": True,
                "reve_recomputed": True,
            },
        )
        run.finish()
    except BaseException:
        run.finish(exit_code=1)
        raise
    return {k: np.load(root / f"{k}.npy", mmap_mode="r") for k in output}


def model_inputs(cache, features, indices, device):
    return tuple(
        torch.from_numpy(np.array(array[indices], copy=True)).to(device)
        for array in (cache["fbcca"], cache["evidence"], features)
    )


@torch.no_grad()
def predict(model, cache, features, indices, device):
    model.eval()
    return np.concatenate(
        [
            model(*model_inputs(cache, features, batch, device)).cpu().numpy()
            for batch in batches(indices, 512)
        ]
    )


def prepare_features(method, cache, arrays, split, directory):
    if method == "C4_reve":
        raw = np.asarray(cache["reve64"])
    else:
        raw = np.asarray(cache["quality"])
    mean, std = raw[split.train].mean(0), raw[split.train].std(0).clip(1e-6)
    np.savez(directory / "feature_stats.npz", mean=mean, std=std)
    return ((raw - mean) / std).astype("float32")


def fit(args, model, features, cache, labels, split, directory, device, run, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    # Epoch zero is an eligible checkpoint: all models initially equal FBCCA.
    best = float(
        np.mean(predict(model, cache, features, split.val, device).argmax(1) == labels[split.val])
    )
    state = copy.deepcopy(model.state_dict())
    best_epoch, stale, history = 0, 0, []
    checkpoint = directory / "best.pt"
    torch.save({"state": state, "epoch": 0, "val_accuracy": best}, checkpoint)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for indices in batches(rng.permutation(split.train), 512):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*model_inputs(cache, features, indices, device))
            loss = F.cross_entropy(logits, torch.as_tensor(labels[indices], device=device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        val = predict(model, cache, features, split.val, device)
        accuracy = float(np.mean(val.argmax(1) == labels[split.val]))
        row = {"epoch": epoch, "train_loss": total / len(split.train), "val_accuracy": accuracy}
        history.append(row)
        run.log(row, step=epoch)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        if accuracy > best:
            best, best_epoch, stale = accuracy, epoch, 0
            state = copy.deepcopy(model.state_dict())
            torch.save({"state": state, "epoch": epoch, "val_accuracy": best}, checkpoint)
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(directory.name, row, flush=True)
            save_json(
                args.root / "progress.json",
                {"stage": "training", "run": directory.name, **row, "at": now()},
            )
        if stale >= args.patience:
            break
    model.load_state_dict(state)
    run.summary["best/epoch"] = best_epoch
    run.summary["best/val_accuracy"] = best
    return best_epoch, best


def summarize(directory, manifest, indices, scores, anchor, **identity):
    table = manifest.iloc[indices][["sample_id", "dataset_id", "subject_id", "label"]].copy()
    table["prediction"] = scores.argmax(1)
    table["fbcca_prediction"] = anchor.argmax(1)
    table.to_csv(directory / "test_predictions.csv", index=False)
    np.savez_compressed(
        directory / "test_scores.npz", scores=scores, sample_id=table.sample_id.to_numpy(str)
    )
    rows = []
    subject_rows = []
    for name, group in table.groupby("dataset_id"):
        changes, accuracies = [], []
        for subject, samples in group.groupby("subject_id"):
            accuracy = float(np.mean(samples.prediction == samples.label))
            baseline = float(np.mean(samples.fbcca_prediction == samples.label))
            changes.append(accuracy - baseline)
            accuracies.append(accuracy)
            subject_rows.append(
                {
                    "dataset": name,
                    "subject_id": subject,
                    "accuracy": accuracy,
                    "fbcca_accuracy": baseline,
                    "delta": accuracy - baseline,
                }
            )
        sampled = (
            np.random.default_rng(42).choice(changes, (2000, len(changes)), replace=True).mean(1)
        )
        rows.append(
            {
                **identity,
                "dataset": name,
                "accuracy": float(np.mean(group.prediction == group.label)),
                "n_trials": len(group),
                "n_subjects": len(accuracies),
                "subject_mean_accuracy": float(np.mean(accuracies)),
                "subject_accuracy_q25": float(np.quantile(accuracies, 0.25)),
                "paired_delta_fbcca": float(np.mean(changes)),
                "paired_ci_low": float(np.quantile(sampled, 0.025)),
                "paired_ci_high": float(np.quantile(sampled, 0.975)),
            }
        )
    pd.DataFrame(subject_rows).to_csv(directory / "subjects.csv", index=False)
    return rows


def adaptation_curve(
    model, cache, features, labels, manifest, indices, device, seed, selected_steps=None
):
    """Choose steps on validation subjects; apply locked choice on test subjects."""
    rows, assignments = [], []
    subjects = sorted(manifest.iloc[indices].subject_id.unique())
    for number, subject in enumerate(subjects):
        group = indices[manifest.iloc[indices].subject_id.eq(subject).to_numpy()]
        support, query = fixed_query_partition(labels[group], seed + number)
        support, query = group[support], group[query]
        for i in query:
            assignments.append({"sample_id": manifest.iloc[i].sample_id, "role": "query"})
        for k, row in enumerate(support, 1):
            for i in row:
                assignments.append(
                    {"sample_id": manifest.iloc[i].sample_id, "role": f"support_{k}"}
                )
        before = predict(model, cache, features, query, device)
        rows.append(
            {
                "subject_id": subject,
                "k": 0,
                "steps": 0,
                "accuracy": float(np.mean(before.argmax(1) == labels[query])),
                "support_trials": 0,
                "query_trials": len(query),
            }
        )
        for k in (1, 2):
            steps_to_record = [0, 10, 30] if selected_steps is None else [selected_steps[k]]
            adapted = copy.deepcopy(model)
            optimizer = torch.optim.AdamW(adapted.parameters(), lr=0.0003, weight_decay=0.01)
            start = [p.detach().clone() for p in model.parameters()]
            selected = support[:k].flatten()
            for step in range(max(steps_to_record) + 1):
                if step:
                    adapted.train()
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(
                        adapted(*model_inputs(cache, features, selected, device)),
                        torch.as_tensor(labels[selected], device=device),
                    )
                    loss = loss + 0.01 * sum(
                        (p - a).square().mean() for p, a in zip(adapted.parameters(), start)
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapted.parameters(), 1.0)
                    optimizer.step()
                if step in steps_to_record:
                    scores = predict(adapted, cache, features, query, device)
                    rows.append(
                        {
                            "subject_id": subject,
                            "k": k,
                            "steps": step,
                            "accuracy": float(np.mean(scores.argmax(1) == labels[query])),
                            "support_trials": len(selected),
                            "query_trials": len(query),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(assignments)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--protocols", nargs="+", default=["wang_to_beta", "pooled"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU is required")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    args.root.mkdir(parents=True, exist_ok=True)
    # Capture exact dirty-worktree source, not only a potentially stale git commit.
    source_files = [
        Path(__file__),
        Path("src/cfeg/channel_evidence.py"),
        Path("src/cfeg/baselines/fbcca.py"),
        Path("src/cfeg/decoder_diagnostics.py"),
    ]
    fingerprints = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    config = {
        **vars(args),
        "root": str(args.root),
        "source_cache": str(args.source_cache),
        "source_hashes": fingerprints,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    study_file = args.root / "study.json"
    if study_file.exists():
        if json.loads(study_file.read_text())["config"] != config:
            raise ValueError("Study configuration/source changed; use a new root")
    else:
        save_json(
            study_file,
            {
                "config": config,
                "started_at": now(),
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            },
        )
    dataset = EEGProcessedDataset(
        [Path(os.environ["EEG_DATA_ROOT"]) / "processed" / ssvep_directory(d) for d in ("wang", "beta")]
    )
    manifest = pd.DataFrame([entry[2] for entry in dataset.entries])
    labels = manifest.label.to_numpy(np.int64)
    arrays, frequencies, identity = audit_inputs(args, dataset, manifest, device)
    cache = build_cache(args, arrays, frequencies, identity, device)
    if args.cache_only:
        return
    results = []
    for seed in args.seeds:
        protocols = subject_protocols(manifest, seed)
        for protocol in args.protocols:
            split = protocols[protocol]
            for method in METHODS:
                name = f"{protocol}_{method}_s{seed}"
                directory = args.root / name
                directory.mkdir(exist_ok=True)
                done = directory / "complete.json"
                if done.exists():
                    results.extend(json.loads(done.read_text())["results"])
                    continue
                seed_everything(seed)
                assignment = manifest[["sample_id", "dataset_id", "subject_id", "label"]].copy()
                assignment["split"] = "unused"
                for part in ("train", "val", "test"):
                    assignment.loc[getattr(split, part), "split"] = part
                assignment.to_csv(directory / "split.csv", index=False)
                run = track(
                    args,
                    f"20261003_{name}",
                    method=method,
                    protocol=protocol,
                    seed=seed,
                    train_trials=len(split.train),
                    val_trials=len(split.val),
                    test_trials=len(split.test),
                    source_hashes=fingerprints,
                )
                try:
                    best_epoch, best_val = None, None
                    if method in ("C0_cca", "C1_fbcca"):
                        scores = np.asarray(
                            (arrays["cca"] if method == "C0_cca" else cache["fbcca"])[split.test]
                        )
                        parameters = 0
                    else:
                        features = prepare_features(method, cache, arrays, split, directory)
                        model = ChannelEvidenceGate(
                            "static" if method == "C2_static" else "adaptive"
                        ).to(device)
                        parameters = sum(p.numel() for p in model.parameters())
                        best_epoch, best_val = fit(
                            args,
                            model,
                            features,
                            cache,
                            labels,
                            split,
                            directory,
                            device,
                            run,
                            seed,
                        )
                        scores = predict(model, cache, features, split.test, device)
                    rows = summarize(
                        directory,
                        manifest,
                        split.test,
                        scores,
                        np.asarray(cache["fbcca"][split.test]),
                        method=method,
                        seed=seed,
                        protocol=protocol,
                        best_epoch=best_epoch,
                        best_val=best_val,
                        trainable_parameters=parameters,
                    )
                    for row in rows:
                        run.summary[f"test/{row['dataset']}/accuracy"] = row["accuracy"]
                        run.summary[f"test/{row['dataset']}/delta_fbcca"] = row[
                            "paired_delta_fbcca"
                        ]
                    if protocol == "pooled" and method not in ("C0_cca", "C1_fbcca"):
                        val_beta = split.val[
                            manifest.iloc[split.val].dataset_id.eq("beta").to_numpy()
                        ]
                        test_beta = split.test[
                            manifest.iloc[split.test].dataset_id.eq("beta").to_numpy()
                        ]
                        curves, val_assignment = adaptation_curve(
                            model, cache, features, labels, manifest, val_beta, device, seed
                        )
                        selected = {
                            k: int(
                                curves.loc[curves.k.eq(k)].groupby("steps").accuracy.mean().idxmax()
                            )
                            for k in (1, 2)
                        }
                        # Selection above only reads validation-query accuracy.
                        adapted, test_assignment = adaptation_curve(
                            model,
                            cache,
                            features,
                            labels,
                            manifest,
                            test_beta,
                            device,
                            seed,
                            selected,
                        )
                        curves.to_csv(directory / "calibration_val.csv", index=False)
                        val_assignment.to_csv(directory / "calibration_val_split.csv", index=False)
                        adapted.to_csv(directory / "calibration_test.csv", index=False)
                        test_assignment.to_csv(
                            directory / "calibration_test_split.csv", index=False
                        )
                        save_json(directory / "calibration_selected_steps.json", selected)
                        for k, values in adapted.groupby("k"):
                            run.summary[f"calibration/k{k}/accuracy"] = float(
                                values.accuracy.mean()
                            )
                    results.extend(rows)
                    pd.DataFrame(results).to_csv(args.root / "summary.csv", index=False)
                    save_json(done, {"results": rows, "wandb_url": run.url, "finished_at": now()})
                    run.summary["trainable_parameters"] = parameters
                    print("COMPLETE", name, rows, flush=True)
                    run.finish()
                except BaseException as exc:
                    save_json(directory / "failure.json", {"error": repr(exc), "at": now()})
                    run.finish(exit_code=1)
                    raise
    save_json(
        args.root / "finished.json", {"finished_at": now(), "results": results, "failures": []}
    )
    save_json(args.root / "progress.json", {"stage": "finished", "at": now()})


if __name__ == "__main__":
    main()
