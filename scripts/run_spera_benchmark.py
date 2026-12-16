#!/usr/bin/env python
"""Subject-held EEGMMIDB comparison; SPERA scratch is never called pretrained.

The shared dataset supplies an immutable subject split. Checkpoints are selected
only on clean validation balanced accuracy. Test subjects and synthetic noise
are evaluated once after training. Noise is deterministic per trial and shared
between both methods. Online W&B logging is required for real jobs.
"""

from __future__ import annotations

import argparse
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
from torch import nn

from cfeg.models.backbones.reve import REVEBackbone, extract_reve_tokens
from cfeg.models.backbones.spera import SPERA_SOURCE_REVISION, load_spera_api


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_split(labels, subjects, splits):
    """Fail closed on cross-split subject leakage or missing classes."""
    labels, subjects, splits = map(np.asarray, (labels, subjects, splits))
    if not (labels.ndim == subjects.ndim == splits.ndim == 1):
        raise ValueError("Labels, subjects, and splits must be one-dimensional")
    if not (len(labels) == len(subjects) == len(splits)) or not len(labels):
        raise ValueError("Dataset metadata lengths disagree or are empty")
    if set(np.unique(splits)) != {0, 1, 2}:
        raise ValueError("All three splits are required: 0=train, 1=validation, 2=test")
    classes = np.unique(labels)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Class indices must be contiguous and start at zero")
    sets = [set(subjects[splits == i].tolist()) for i in range(3)]
    if any(sets[a] & sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Subject leakage between train, validation, and test")
    if any(not np.array_equal(np.unique(labels[splits == i]), classes) for i in range(3)):
        raise ValueError("Every split must contain every class")
    return [np.flatnonzero(splits == i) for i in range(3)]


def deterministic_noise(x, indices, snr_db, seed=731927):
    """Add Gaussian noise with exact per-channel SNR, invariant to batching."""
    x = np.asarray(x, dtype=np.float32)
    if snr_db is None:
        return np.array(x, copy=True)
    if len(x) != len(indices):
        raise ValueError("Noise indices and batch size disagree")
    output = np.array(x, copy=True)
    for row, index in enumerate(indices):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(index)]))
        noise = rng.standard_normal(x[row].shape).astype(np.float32)
        noise -= noise.mean(-1, keepdims=True)
        noise_rms = np.sqrt(np.mean(noise ** 2, axis=-1, keepdims=True)).clip(1e-12)
        signal_rms = np.sqrt(np.mean(x[row] ** 2, axis=-1, keepdims=True))
        output[row] += noise / noise_rms * signal_rms * 10 ** (-float(snr_db) / 20)
    return output


def metrics(labels, logits, subjects, n_classes):
    predicted = np.asarray(logits).argmax(-1)
    labels, subjects = np.asarray(labels), np.asarray(subjects)
    recalls = [float(np.mean(predicted[labels == k] == k)) for k in range(n_classes)]
    per_subject = [float(np.mean(predicted[subjects == s] == labels[subjects == s]))
                   for s in np.unique(subjects)]
    return {"accuracy": float(np.mean(predicted == labels)),
            "balanced_accuracy": float(np.mean(recalls)),
            "subject_mean_accuracy": float(np.mean(per_subject)),
            "subject_std_accuracy": float(np.std(per_subject)),
            "trials": len(labels), "subjects": len(per_subject)}


def load_corpus(root):
    if not (root / "complete.json").is_file():
        raise FileNotFoundError(f"Preprocessing is not complete: {root}/complete.json")
    metadata = json.loads((root / "metadata.json").read_text())
    arrays = {name: np.load(root / f"{name}.npy", mmap_mode="r")
              for name in ("eeg", "labels", "subjects", "split", "coords")}
    manifest = pd.read_csv(root / "manifest.csv")
    n, channels, samples = arrays["eeg"].shape
    if float(metadata["sfreq"]) != 200 or samples % 200:
        raise ValueError("The shared benchmark requires complete 1-second patches at 200 Hz")
    if channels != len(metadata["channel_names"]) or arrays["coords"].shape != (channels, 3):
        raise ValueError("Native channel names, EEG channel axis, and coordinates disagree")
    if not np.isfinite(arrays["coords"]).all():
        raise ValueError("Nonfinite electrode coordinates")
    if len(manifest) != n or manifest.sample_id.duplicated().any():
        raise ValueError("Manifest order/length or sample identities are invalid")
    if not np.array_equal(manifest.label, arrays["labels"]):
        raise ValueError("Manifest labels disagree with labels.npy")
    if not np.array_equal(manifest.subject_id, arrays["subjects"]):
        raise ValueError("Manifest subjects disagree with subjects.npy")
    split = validate_split(arrays["labels"], arrays["subjects"], arrays["split"])
    if sum(map(len, split)) != n:
        raise ValueError("Signal and label lengths disagree")
    identity = {"root": str(root.resolve()),
                "files": {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                          for p in root.glob("*.npy")},
                "metadata_sha256": sha256_file(root / "metadata.json"),
                "manifest_sha256": sha256_file(root / "manifest.csv"),
                "completion_sha256": sha256_file(root / "complete.json")}
    return arrays, metadata, manifest, split, identity


def validate_pretraining_provenance(manifest_path, data_root, arrays):
    """Verify that this corpus contributed only its training-subject examples."""
    manifest_path = Path(manifest_path)
    completion_path = manifest_path.parent / "complete.json"
    completion = json.loads(completion_path.read_text())
    manifest = pd.read_csv(manifest_path)
    if completion.get("val_or_test_in_shards") is not False or completion.get("labels_in_shards") is not False:
        raise ValueError("Local pretraining provenance does not guarantee label-free train-only shards")
    if len(manifest) != completion["n_samples"] or not manifest.split.eq("train").all():
        raise ValueError("Local pretraining sample manifest is incomplete or contains held-out examples")
    selected = manifest.loc[manifest.dataset.eq(data_root.name)]
    if selected.empty:
        raise ValueError(f"The declared local pretraining manifest omits {data_root.name}")
    if completion["identity"][data_root.name] != sha256_file(data_root / "complete.json"):
        raise ValueError("Pretraining corpus differs from the current processed dataset")
    indices = selected["index"].to_numpy(dtype=np.int64)
    if (indices < 0).any() or (indices >= len(arrays["split"])).any():
        raise ValueError("Pretraining sample indices are invalid")
    if not np.all(arrays["split"][indices] == 0):
        raise ValueError("Pretraining includes held-out validation/test trials")
    if not np.array_equal(arrays["subjects"][indices], selected.subject.to_numpy()):
        raise ValueError("Pretraining subject identities disagree")
    return {"manifest_path": str(manifest_path.resolve()), "manifest_sha256": sha256_file(manifest_path),
            "completion_sha256": sha256_file(completion_path), "this_dataset_train_examples": len(indices)}


def batches(indices, size):
    for start in range(0, len(indices), size):
        yield np.asarray(indices[start:start + size])


class SPERAClassifier(nn.Module):
    def __init__(self, source, coordinates, n_classes, checkpoint_dir=None):
        super().__init__()
        encoder_class, config_class, self.source_revision = load_spera_api(source)
        config_path = (Path(checkpoint_dir) / "config.json" if checkpoint_dir is not None
                       else Path(source) / "configs/model/spera_tiny_18m.json")
        self.encoder = (encoder_class.from_pretrained(str(checkpoint_dir), map_location="cpu")
                        if checkpoint_dir is not None else encoder_class(config_class.from_json(str(config_path))))
        if int(self.encoder.cfg.sample_rate) != 200:
            raise ValueError("SPERA checkpoint sample rate differs from the 200 Hz benchmark")
        self.config_sha256 = sha256_file(config_path)
        self.head = nn.Linear(self.encoder.cfg.d_model, n_classes)
        self.register_buffer("coordinates", torch.tensor(np.array(coordinates), dtype=torch.float32))

    def forward(self, x):
        coords = self.coordinates.unsqueeze(0).expand(len(x), -1, -1)
        return self.head(self.encoder(x, coords).mean(1))


class FrozenREVE(nn.Module):
    def __init__(self, channel_names, cache_dir):
        super().__init__()
        self.backbone = REVEBackbone({"hf_model": "brain-bzh/reve-base",
                                     "hf_positions": "brain-bzh/reve-positions",
                                     "cache_dir": cache_dir, "local_files_only": True, "freeze": True})
        keep, positions, missing = self.backbone._resolve_positions(list(channel_names))
        if missing or keep != list(range(len(channel_names))):
            raise ValueError(f"The matched-input experiment requires all channels; REVE missing {missing}")
        self.register_buffer("positions", positions.float())
        self.backbone.requires_grad_(False)
        self.d_model = self.backbone.d_model

    def forward(self, x):
        positions = self.positions.unsqueeze(0).expand(len(x), -1, -1)
        return extract_reve_tokens(self.backbone._forward_reve(x, positions)).mean(1)


def autocast(device):
    return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
                              enabled=device.type == "cuda")


def extract_features(args, extractor, eeg, indices, tag, identity, device, run, snr_db=None):
    """Persist offsets only after flushing features, so interrupted extraction resumes."""
    cache = args.output / "features"
    cache.mkdir(exist_ok=True)
    progress_path, feature_path = cache / f"{tag}.json", cache / f"{tag}.npy"
    expected = {"inputs": identity, "index_sha256": hashlib.sha256(np.asarray(indices).tobytes()).hexdigest(),
                "snr_db": snr_db, "noise_seed": 731927, "model": args.model,
                "torch_version": str(torch.__version__), "precision": "bfloat16"}
    progress = {"identity": expected, "offset": 0}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["identity"] != expected:
            raise ValueError(f"Feature cache identity changed: {progress_path}")
    offset = int(progress["offset"])
    if not 0 <= offset <= len(indices):
        raise ValueError("Feature cache offset is invalid")
    if offset and not feature_path.exists():
        raise ValueError("Feature progress exists without its array")
    features = np.lib.format.open_memmap(feature_path, mode="r+" if feature_path.exists() else "w+",
                                        dtype="float32", shape=(len(indices), extractor.d_model))
    extractor.eval()
    with torch.inference_mode():
        for part in batches(indices[offset:], args.batch_size):
            x = torch.from_numpy(deterministic_noise(eeg[part], part, snr_db)).to(device)
            with autocast(device):
                result = extractor(x).float()
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite REVE features")
            features[offset:offset + len(part)] = result.cpu().numpy()
            offset += len(part)
            features.flush()
            progress["offset"] = offset
            save_json(progress_path, progress)
            if offset == len(indices) or offset % (args.batch_size * 20) == 0:
                print(f"{tag} features {offset}/{len(indices)}", flush=True)
                run.log({f"feature_extraction/{tag}_fraction": offset / len(indices)})
                save_json(args.output / "state.json", {"status": "feature_extraction", "tag": tag,
                                                       "completed": offset, "total": len(indices),
                                                       "heartbeat_unix": time.time()})
    return np.load(feature_path, mmap_mode="r")


def model_input(array, indices, device, stats=None, snr_db=None):
    x = deterministic_noise(array[indices], indices, snr_db)
    x = torch.from_numpy(x).to(device)
    if stats is not None:
        x = (x - stats[0]) / stats[1]
    return x


@torch.no_grad()
def predict(model, array, indices, device, batch_size, stats=None, snr_db=None):
    model.eval()
    outputs = []
    for part in batches(indices, batch_size):
        with autocast(device):
            result = model(model_input(array, part, device, stats, snr_db))
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite inference logits")
        outputs.append(result.float().cpu().numpy())
    return np.concatenate(outputs)


def save_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def fit(args, model, inputs, arrays, split, device, run, identity, stats=None):
    train, validation, _ = split
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    latest = args.output / "latest.pt"
    best_path = args.output / "best.pt"
    history_path = args.output / "history.csv"
    start_epoch, best_score, stale = 1, -1.0, 0
    history = []
    if latest.exists():
        checkpoint = torch.load(latest, map_location=device, weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint data/model identity changed")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_score, stale = checkpoint["best_score"], checkpoint["stale"]
        history = checkpoint["history"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint["cuda_rng"]])
        print(f"Resume training at epoch {start_epoch}", flush=True)
    started = time.monotonic()
    stop_reason = "max_epochs"
    n_classes = int(np.max(arrays["labels"])) + 1
    train_batch = args.linear_batch_size if args.model == "reve_linear" else args.batch_size
    for epoch in range(start_epoch, args.epochs + 1):
        if stale >= args.patience:
            stop_reason = "validation_patience"
            break
        model.train()
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
        total_loss, seen = 0.0, 0
        epoch_started = time.monotonic()
        for step, part in enumerate(batches(rng.permutation(train), train_batch)):
            x = model_input(inputs, part, device, stats)
            y = torch.as_tensor(np.array(arrays["labels"][part]), device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = nn.functional.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradient_norm):
                raise ValueError("Nonfinite gradients")
            optimizer.step()
            total_loss += float(loss.detach()) * len(part)
            seen += len(part)
            if step % 25 == 0:
                save_json(args.output / "state.json", {"status": "training", "epoch": epoch,
                                                       "seen": seen, "total": len(train),
                                                       "heartbeat_unix": time.time()})
        logits = predict(model, inputs, validation, device, train_batch, stats)
        validation_metrics = metrics(arrays["labels"][validation], logits,
                                     arrays["subjects"][validation], n_classes)
        score = validation_metrics["balanced_accuracy"]
        improved = score > best_score
        if improved:
            best_score, stale = score, 0
        else:
            stale += 1
        row = {"epoch": epoch, "train_loss": total_loss / seen,
               "val_balanced_accuracy": score, "val_accuracy": validation_metrics["accuracy"],
               "epoch_seconds": time.monotonic() - epoch_started, "best_val_balanced_accuracy": best_score}
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        checkpoint = {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "epoch": epoch, "best_score": best_score, "stale": stale, "history": history,
                      "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        save_checkpoint(latest, checkpoint)
        if improved:
            save_checkpoint(best_path, {"identity": identity, "model": model.state_dict(),
                                        "epoch": epoch, "val_balanced_accuracy": score})
        run.log({f"train/{key}": value for key, value in row.items()})
        print(json.dumps(row), flush=True)
        if time.monotonic() - started >= args.max_hours * 3600:
            stop_reason = "max_hours_after_completed_epoch"
            break
    if not best_path.exists():
        raise ValueError("No completed training epoch/checkpoint")
    best = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    run.summary.update({"best_epoch": best["epoch"], "best_val_balanced_accuracy": best["val_balanced_accuracy"],
                        "stop_reason": stop_reason})
    return {"best_epoch": best["epoch"], "best_val_balanced_accuracy": best["val_balanced_accuracy"],
            "stop_reason": stop_reason, "completed_epochs": len(history)}


def evaluate(args, model, inputs, arrays, manifest, indices, device, stats, run, condition, snr_db=None):
    logits = predict(model, inputs, indices, device, args.batch_size, stats, snr_db)
    result = metrics(arrays["labels"][indices], logits, arrays["subjects"][indices],
                     int(np.max(arrays["labels"])) + 1)
    predictions = manifest.iloc[indices].copy()
    predictions["prediction"] = logits.argmax(-1)
    predictions["correct"] = predictions.prediction == predictions.label
    predictions.to_csv(args.output / f"predictions_{condition}.csv", index=False)
    predictions.groupby("subject_id").agg(trials=("correct", "size"), accuracy=("correct", "mean")).to_csv(
        args.output / f"subjects_{condition}.csv")
    np.savez_compressed(args.output / f"scores_{condition}.npz", logits=logits, indices=indices)
    run.summary.update({f"test/{condition}/{key}": value for key, value in result.items()})
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--model", choices=("reve_linear", "spera_scratch", "spera_finetune"), required=True)
    result.add_argument("--checkpoint-dir", type=Path,
                        help="For spera_finetune only: local pilot self-supervised encoder directory")
    result.add_argument("--pretraining-manifest", type=Path,
                        help="For spera_finetune: the audited local pilot sample_manifest.csv")
    result.add_argument("--spera-source", type=Path,
                        default=Path(os.environ.get("CFEG_SPERA_SOURCE", "/mnt/ssd3/jm020827/cache/califreeEEG/spera/source")))
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--epochs", type=int, default=50)
    result.add_argument("--patience", type=int, default=10)
    result.add_argument("--max-hours", type=float, default=6)
    result.add_argument("--batch-size", type=int, default=32)
    result.add_argument("--linear-batch-size", type=int, default=512)
    result.add_argument("--learning-rate", type=float, default=None)
    result.add_argument("--weight-decay", type=float, default=0.01)
    result.add_argument("--group", default="spera_corpus_subjectheld_20261013")
    result.add_argument("--device", default="cuda")
    result.add_argument("--threads", type=int, default=6)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if min(args.epochs, args.patience, args.batch_size, args.linear_batch_size, args.threads) < 1:
        raise ValueError("Epochs, patience, batch sizes, and threads must be positive")
    if args.max_hours <= 0:
        raise ValueError("max-hours must be positive")
    if args.model == "spera_finetune":
        if args.checkpoint_dir is None or args.pretraining_manifest is None:
            raise ValueError("spera_finetune requires explicit --checkpoint-dir and --pretraining-manifest")
        for name in ("config.json", "pytorch_model.bin"):
            if not (args.checkpoint_dir / name).is_file():
                raise FileNotFoundError(args.checkpoint_dir / name)
    elif args.checkpoint_dir is not None or args.pretraining_manifest is not None:
        raise ValueError("Checkpoint/pretraining manifest arguments require --model spera_finetune")
    if args.learning_rate is None:
        args.learning_rate = 0.001 if args.model == "reve_linear" else 0.0001
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    arrays, metadata, manifest, split, data_identity = load_corpus(args.data)
    n_classes = int(np.max(arrays["labels"])) + 1
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    origins = {"reve_linear": "official_pretrained_REVE_frozen",
               "spera_scratch": "SPERA_Tiny_random_initialization_supervised_scratch_NO_foundation_weights",
               "spera_finetune": "local_pilot_self_supervised_NOT_official_SPERA_foundation_weights"}
    config.update({"data_identity": data_identity,
                   "class_names": metadata.get("class_names", [f"class_{i}" for i in range(n_classes)]),
                   "channel_names": metadata["channel_names"], "sfreq": metadata["sfreq"],
                   "samples_per_trial": arrays["eeg"].shape[-1],
                   "subject_splits": {name: np.unique(arrays["subjects"][indices]).tolist()
                                      for name, indices in zip(("train", "validation", "test"), split)},
                   "model_origin": origins[args.model],
                   "evaluation": "held_subjects_clean_and_fixed_Gaussian_noise_10dB_0dB",
                   "checkpoint_selection": "clean_validation_balanced_accuracy_only",
                   "noise_seed": 731927, "spera_source_revision": SPERA_SOURCE_REVISION,
                   "runner_sha256": sha256_file(__file__)})
    if args.model == "reve_linear":
        hf_cache = Path(os.environ["HF_HUB_CACHE"])
        config["hf_revisions"] = {repo: (hf_cache / f"models--brain-bzh--{repo}/refs/main").read_text().strip()
                                  for repo in ("reve-base", "reve-positions")}
    else:
        model_config_path = (args.checkpoint_dir / "config.json" if args.checkpoint_dir is not None
                             else args.spera_source / "configs/model/spera_tiny_18m.json")
        config["spera_config_sha256"] = sha256_file(model_config_path)
        if args.checkpoint_dir is not None:
            config["local_pretrained_weights_sha256"] = sha256_file(args.checkpoint_dir / "pytorch_model.bin")
            config["local_pretraining_provenance"] = validate_pretraining_provenance(
                args.pretraining_manifest, args.data, arrays)
    identity = {key: config[key] for key in ("model", "seed", "data_identity", "subject_splits", "model_origin",
                                           "spera_source_revision", "runner_sha256", "learning_rate", "weight_decay",
                                           "batch_size", "linear_batch_size", "patience", "noise_seed")}
    identity.update({key: config[key] for key in ("hf_revisions", "spera_config_sha256", "local_pretrained_weights_sha256",
                                                "local_pretraining_provenance")
                     if key in config})
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text())["identity"] != identity:
        raise ValueError("Output already belongs to another data/model/training configuration")
    save_json(config_path, {**config, "identity": identity})
    save_json(args.output / "split.json", config["subject_splits"])
    import wandb
    wandb_state_path = args.output / "wandb.json"
    existing = json.loads(wandb_state_path.read_text()) if wandb_state_path.exists() else {}
    run = wandb.init(entity=os.environ.get("WANDB_ENTITY", "jm020827"),
                     project=os.environ.get("WANDB_PROJECT", "calibration-free-eeg"),
                     dir=os.environ["WANDB_DIR"], mode="online", config=config,
                     name=f"{args.group}_{args.data.name}_{args.model}_seed{args.seed}", group=args.group,
                     tags=["spera-preparation", args.data.name, "subject-held", args.model, f"seed-{args.seed}"],
                     id=existing.get("id"), resume="must" if existing else None)
    save_json(wandb_state_path, {"id": run.id, "url": run.url, "name": run.name})
    print(f"W&B: {run.url}", flush=True)
    try:
        stats, extractor = None, None
        if args.model == "reve_linear":
            extractor = FrozenREVE(metadata["channel_names"], str(hf_cache)).to(device).eval()
            inputs = extract_features(args, extractor, arrays["eeg"], np.arange(len(arrays["eeg"])),
                                      "clean", identity, device, run)
            train_features = np.asarray(inputs[split[0]])
            means, scales = train_features.mean(0), train_features.std(0).clip(1e-6)
            np.savez(args.output / "train_feature_normalization.npz", mean=means, std=scales)
            stats = (torch.tensor(means, device=device), torch.tensor(scales, device=device))
            model = nn.Linear(inputs.shape[1], n_classes)
        else:
            inputs = arrays["eeg"]
            model = SPERAClassifier(args.spera_source, arrays["coords"], n_classes, args.checkpoint_dir)
        run.summary["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        run.summary["pretrained_spera_weights_used"] = False
        run.summary["local_pilot_pretrained_weights_used"] = args.model == "spera_finetune"
        training = fit(args, model, inputs, arrays, split, device, run, identity, stats)
        test = split[2]
        results = {"clean": evaluate(args, model, inputs, arrays, manifest, test, device, stats, run, "clean")}
        for snr in (10, 0):
            condition = f"gaussian_{snr}dB"
            if extractor is None:
                results[condition] = evaluate(args, model, inputs, arrays, manifest, test, device, stats,
                                               run, condition, snr)
            else:
                noisy = extract_features(args, extractor, arrays["eeg"], test, condition, identity, device, run, snr)
                logits = predict(model, noisy, np.arange(len(test)), device, args.linear_batch_size, stats)
                result = metrics(arrays["labels"][test], logits, arrays["subjects"][test], n_classes)
                predictions = manifest.iloc[test].copy()
                predictions["prediction"] = logits.argmax(-1)
                predictions["correct"] = predictions.prediction == predictions.label
                predictions.to_csv(args.output / f"predictions_{condition}.csv", index=False)
                predictions.groupby("subject_id").agg(trials=("correct", "size"), accuracy=("correct", "mean")).to_csv(
                    args.output / f"subjects_{condition}.csv")
                np.savez_compressed(args.output / f"scores_{condition}.npz", logits=logits, indices=test)
                run.summary.update({f"test/{condition}/{key}": value for key, value in result.items()})
                results[condition] = result
        save_json(args.output / "results.json", {"config": config, "training": training,
                                                  "test": results, "wandb_url": run.url,
                                                  "finished_unix": time.time()})
        save_json(args.output / "state.json", {"status": "completed", "heartbeat_unix": time.time()})
        print(json.dumps({"training": training, "test": results}, indent=2), flush=True)
    except BaseException as exc:
        save_json(args.output / "state.json", {"status": "failed", "error": repr(exc),
                                                "heartbeat_unix": time.time()})
        run.finish(exit_code=1)
        raise
    else:
        run.finish()


if __name__ == "__main__":
    main()
