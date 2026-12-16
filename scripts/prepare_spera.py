#!/usr/bin/env python
"""Audit official SPERA assets; optionally run an explicitly random CPU smoke test.

The smoke mode verifies integration only. It never creates, substitutes, or claims
to evaluate an official pretrained checkpoint. The default command exits with 2
while required assets are unavailable. No CUDA device is selected or initialized.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

import numpy as np
import torch

from cfeg.models.backbones.spera import (
    SPERA_SOURCE_REVISION,
    SPERABackbone,
    checkpoint_status,
    montage_coordinates,
    spera_paths,
)


def conditions(batch_size: int, n_channels: int = 64):
    return {
        "sfreq_processed_float": torch.full((batch_size,), 200.0),
        "channel_mask": torch.ones(batch_size, n_channels, dtype=torch.bool),
        "channel_ids": torch.arange(1, n_channels + 1).expand(batch_size, -1),
    }


def runtime_check(model, x, sample_ids):
    start = time.monotonic()
    with torch.inference_mode():
        output = model(x, conditions(len(x)), return_tokens=True)
    expected = (len(x), len(model.channel_ids) * (x.shape[-1] // model.patch_samples), model.d_model)
    if tuple(output.tokens.shape) != expected or tuple(output.h.shape) != (len(x), model.d_model):
        raise ValueError("SPERA runtime output shape differs from the documented token layout")
    return {
        "sample_ids": sample_ids,
        "input_shape": list(x.shape),
        "selected_channel_count": len(model.channel_ids),
        "token_shape": list(output.tokens.shape),
        "pooled_shape": list(output.h.shape),
        "finite": bool(torch.isfinite(output.tokens).all()),
        "seconds": round(time.monotonic() - start, 3),
    }


def cached_samples(cache: Path):
    identity = json.loads((cache / "complete.json").read_text())["identity"]
    sample_ids = identity["sample_ids"]
    array = np.load(cache / "eeg.npy", mmap_mode="r")
    if array.shape != (len(sample_ids), 64, 400):
        raise ValueError("The optional smoke cache must contain canonical 64-channel, 2 s EEG")
    selected = [next(i for i, name in enumerate(sample_ids) if name.startswith(dataset + "_"))
                for dataset in ("wang", "beta")]
    x = torch.from_numpy(np.array(array[selected], dtype=np.float32))
    return x, [sample_ids[i] for i in selected]


def audit(args):
    source, checkpoint = spera_paths({"source_root": args.source, "checkpoint_dir": args.checkpoint})
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source),
        "expected_source_revision": SPERA_SOURCE_REVISION,
        "checkpoint": checkpoint_status(checkpoint),
        "ready_for_pretrained_experiment": False,
        "device": "cpu",
        "evaluation_accuracy_computed": False,
        "runtime_mode": "random_smoke" if args.smoke else "pretrained_asset_audit",
    }
    if not (source / "spera/encoder.py").is_file():
        report["blocker"] = "Official SPERA source is missing"
        return report, 2
    report["source_revision"] = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if report["source_revision"] != SPERA_SOURCE_REVISION:
        report["blocker"] = "SPERA source does not match the audited revision"
        return report, 2
    ids, _, excluded = montage_coordinates()
    report["canonical_channel_ids"] = ids
    report["excluded_channels_without_standard_montage"] = excluded
    if not report["checkpoint"]["ready"]:
        report["blocker"] = "Official pretrained weights are unavailable; no random fallback is permitted"
        if not args.smoke:
            return report, 2
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    model = SPERABackbone({
        "source_root": str(source),
        "checkpoint_dir": str(checkpoint),
        "freeze": True,
        "allow_random_smoke": args.smoke,
    }).cpu().eval()
    report["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    report["encoder_d_model"] = model.d_model
    report["runtime_checks"] = [runtime_check(model, torch.randn(1, 64, 400), ["synthetic_seed42"])]
    if args.real_cache is not None:
        x, sample_ids = cached_samples(args.real_cache)
        report["runtime_checks"].append(runtime_check(model, x, sample_ids))
        report["real_cache"] = str(args.real_cache.resolve())
        report["real_cache_scope"] = "one cached Wang trial and one cached BETA trial; not a source-data audit"
    report["runtime_passed"] = True
    report["random_initialization"] = model.random_smoke
    report["ready_for_pretrained_experiment"] = not model.random_smoke
    if args.smoke:
        report["interpretation"] = "CPU integration verified with random weights; no scientific accuracy result"
    return report, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Pinned official source directory")
    parser.add_argument("--checkpoint", type=Path, help="Official config.json / pytorch_model.bin directory")
    parser.add_argument("--smoke", action="store_true", help="Explicit random Tiny encoder CPU runtime check only")
    parser.add_argument("--real-cache", type=Path, help="Optional existing Wang/BETA EEG cache for two runtime examples")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Save the status report as JSON")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    # Hiding CUDA also prevents future upstream auto-selection from taking a busy GPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        report, code = audit(args)
    except Exception as exc:
        report, code = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "ready_for_pretrained_experiment": False,
            "runtime_passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }, 2
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
