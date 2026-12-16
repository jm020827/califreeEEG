#!/usr/bin/env python3
"""Offline check of the actual CPU release against frozen research predictions."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from cfeg.embodiment.protocol import ROOT, REPO, LINE, sha, save
from cfeg.embodiment.live import OnlineSSVEP
from cfeg.embodiment.reliability import dual_history
from cfeg.embodiment.transfer import context, evidence, encode
from cfeg.embodiment.signal import remove_line
from cfeg.embodiment.streaming import schedule
from evaluate_transfer_v9 import client, predict, input_rows
from evaluate_openbmi_v9 import bank_tokens, lowbank, FREQ
from prepare_transfer_v9 import OUT, schedule_for
from replay_transfer_v9 import windows
from export_embodiment import DEST, V9

ARCHIVE = DEST.with_suffix(".zip")
DOC = REPO / "docs/kr/embodiment_20261215"


def cli_check(folder, scratch):
    """No local import paths or experiment data roots are required by the CLI."""
    env = dict(
        PATH=os.environ["PATH"],
        HOME=str(scratch),
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    data = np.load(ROOT.parent / "prepared/eeg.npy", mmap_mode="r")
    eeg = data[5, 0].reshape(120, 8, 400)
    idx = schedule(10, 104729 * 5 + 481214)
    past, q = idx[:24], idx[48:]
    np.save(scratch / "session.npy", eeg[q])
    np.savez(scratch / "prior.npz", windows=eeg[past], hz=9.25 + 0.5 * (past % 12))
    previous = pd.read_csv(OUT / "cost/zhu_dry/orders.csv")
    for model, k in (("v9", 0), ("v9", 24), ("v10", 0)):
        cmd = [
            sys.executable,
            "scripts/decode_embodiment.py",
            "--bundle",
            f"models/{model}_zhu_dry.pt",
            "--windows",
            str(scratch / "session.npy"),
        ]
        if k:
            cmd.extend(["--prior", str(scratch / "prior.npz")])
        result = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        frame = pd.read_csv(io.StringIO(result.stdout))
        if (
            len(frame) != len(q)
            or not np.array_equal(frame.earlier_unlabeled, np.arange(len(q)))
            or not (frame.prior_labels == k).all()
            or not np.array_equal(frame.frequency_hz, 9.25 + frame.zero_based_candidate * 0.5)
        ):
            raise ValueError("Incorrect CLI format or state")
        if model == "v9":
            expected = previous.query(
                "subject == 6 and order == 0 and method == 'online' and labels == @k"
            )
            observed = (frame.zero_based_candidate == q % 12).mean()
            if not np.isclose(expected.accuracy.item(), observed, atol=1e-12, rtol=0):
                raise ValueError("CLI calibration result differs from frozen score")
    print("Isolated CLI checks passed, including 24 prior examples.")


def examples(sensor):
    if sensor == "lee_low":
        for s in (1, 2):
            for p in range(1, 55):
                with np.load(OUT / "openbmi/windows" / f"p{p}_s{s}.npz") as d:
                    raw = d["test"]
                x, v, t, w = encode(bank_tokens(remove_line(raw), lowbank()))
                yield raw, x, v, evidence(v, t, w), FREQ
    else:
        for p, raw in windows(sensor):
            c = client(sensor, p)
            q = schedule_for(sensor, p, c["blocks"], 0)
            if sensor.startswith("zhu"):
                q = q[48:]
            yield raw[q], *input_rows(c, q), c["freq"]


def verify_model(file):
    torch.set_num_threads(1)
    decoder = OnlineSSVEP.load(file)
    version, sensor = file.stem.split("_", 1)
    n = matches = 0
    max_error = 0.0
    for raw, x, v, feedback, freq in examples(sensor):
        decoder.reset()
        observed = np.stack([decoder.step(a)["scores"] for a in raw])
        if version == "v10":
            hist, gate = dual_history(v, freq, *feedback[:2])
        else:
            hist, gate = context(v, freq, feedback)
        base, expected, _ = predict(decoder.models, x, hist, gate)
        if not np.array_equal(base[0], expected[0]) or decoder.elapsed != len(raw):
            raise ValueError("User state was not cleared")
        matches += int((observed.argmax(-1) == expected.argmax(-1)).sum())
        n += len(raw)
        max_error = max(max_error, float(np.max(np.abs(observed - expected))))
    print(file.stem, matches, "/", n, "max_error", max_error, flush=True)
    if not n or n != matches:
        raise ValueError(f"Decision mismatch for {file.stem}")
    return dict(model=file.stem, matches=matches, n=n, max_score_error=max_error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not LINE:
        raise ValueError("Missing corrected data root")
    archive_hash = sha(ARCHIVE)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        folder = scratch / DEST.name
        with ZipFile(ARCHIVE) as z:
            if z.testzip() is not None or any(
                name.startswith("/")
                or ".." in Path(name).parts
                or not name.startswith(DEST.name + "/")
                for name in z.namelist()
            ):
                raise ValueError("Invalid archive")
            z.extractall(scratch)
            files = len(z.namelist())
        manifest = (folder / "SHA256SUMS").read_text().splitlines()
        if files != len(manifest) + 1:
            raise ValueError("Incorrect manifest")
        for line in manifest:
            digest, path = line.split("  ", 1)
            if digest != sha(folder / path):
                raise ValueError(f"Corrupt release file {path}")
            if path.startswith(("src/", "scripts/", "configs/")) and sha(REPO / path) != digest:
                raise ValueError(f"Release code changed after export {path}")
        names = [f"v9_{s}" for s in V9] + ["v10_zhu_dry"]
        if sorted(f.stem for f in (folder / "models").glob("*.pt")) != sorted(names):
            raise ValueError("Model list differs")
        for name in names:
            file = folder / "models" / f"{name}.pt"
            if sha(file) != json.loads(file.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("Incorrect model digest")
        cli_check(folder, scratch)
        targets = [folder / "models" / f"{name}.pt" for name in names if name != "v9_lee"]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            checked = list(pool.map(verify_model, targets))
        if sum(row["matches"] for row in checked) != 62592 or sha(ARCHIVE) != archive_hash:
            raise ValueError("Unexpected replay count or changed archive")
        save(
            DOC / "bundle.json",
            {
                "name": ARCHIVE.name,
                "sha256": archive_hash,
                "bytes": ARCHIVE.stat().st_size,
                "files": files,
                "model_files": len(names),
                "standalone_cli": ["v9_no_prior", "v9_prior_24", "v10_no_prior"],
                "check": "One replay per session, uncorrected processed EEG windows. Counts are predictions agreeing with the batch decoder, not correct classifications.",
                "comparison_only": ["v9_lee"],
                "decisions": checked,
            },
        )


if __name__ == "__main__":
    main()
