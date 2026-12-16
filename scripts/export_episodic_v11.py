#!/usr/bin/env python3
"""Publish local inference-only artifacts, verify in isolation, never package raw EEG."""

from _bootstrap import add_src_to_path

add_src_to_path()
import io
import json
import os
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch
from cfeg.embodiment.protocol import REPO, ROOT, FREQ, LINE, folds, save, sha
from cfeg.embodiment.session import EpisodicSession
from cfeg.embodiment.transfer import encode
from train_episodic_v11 import ALL, DEVICE, SEEDS, PLAN
from evaluate_episodic_v11 import load, ordered, SMOOTH
from summarize_embodiment import DOC

DEST = REPO / "artifacts/califreeEEG_v11_20261215"


def export():
    models = DEST / "models"
    models.mkdir(parents=True, exist_ok=True)
    files = []
    tensor_count = 0
    for arm in ALL:
        for i, _, _, _, test in folds():
            fold = i if arm in DEVICE else None
            if fold is None and i > 0:
                continue
            nets = load(arm, fold, test)
            name = arm if fold is None else f"{arm}_fold{fold}"
            meta = {
                "format": "cfeg-v11.1",
                "arm": arm,
                "fold": fold,
                "sfreq": 200,
                "n_samples": 400,
                "channel_order": ["POZ", "PO3", "PO4", "PO5", "PO6", "OZ", "O1", "O2"],
                "frequency_hz": FREQ.tolist(),
                "phase_rad": (np.arange(12) % 4 * np.pi / 2).tolist(),
                "plan": sha(PLAN),
                "seeds": list(SEEDS),
            }
            path = models / f"{name}.pt"
            torch.save({**meta, "states": [net.state_dict() for net in nets]}, path)
            save(path.with_suffix(".json"), {**meta, "sha256": sha(path)})
            package = EpisodicSession.load(path)
            if len(nets) != len(package.models):
                raise ValueError("Missing seed")
            for a, b in zip(nets, package.models):
                for k, x in a.state_dict().items():
                    if not torch.equal(x, b.state_dict()[k]):
                        raise ValueError("Model changed during export")
                    tensor_count += 1
            files.extend([path, path.with_suffix(".json")])
    if len(files) != 34:
        raise ValueError("Five models per commissioned arm expected")
    names = [
        "scripts/decode_episodic_v11.py",
        "scripts/_bootstrap.py",
        "src/cfeg/__init__.py",
        "src/cfeg/baselines/__init__.py",
        "src/cfeg/baselines/fbcca.py",
        "configs/experiments/embodiment_v7_20261215.json",
        str(PLAN.relative_to(REPO)),
    ]
    for k in (
        "__init__",
        "live",
        "protocol",
        "signal",
        "tokens",
        "transfer",
        "reliability",
        "episodic",
        "session",
    ):
        names.append(f"src/cfeg/embodiment/{k}.py")
    for name in names:
        target = DEST / name
        target.parent.mkdir(exist_ok=True, parents=True)
        copyfile(REPO / name, target)
        files.append(target)
    copyfile(DOC / "v11_inference.md", DEST / "README.md")
    requirements = "".join(
        k + "==" + version(k).split("+")[0] + "\n" for k in ("numpy", "scipy", "torch")
    )
    (DEST / "requirements.txt").write_text(requirements)
    files.extend((DEST / "requirements.txt", DEST / "README.md"))
    manifest = DEST / "SHA256SUMS"
    manifest.write_text(
        "".join(sha(p) + "  " + str(p.relative_to(DEST)) + "\n" for p in sorted(files))
    )
    archive = DEST.with_suffix(".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for f in [*files, manifest]:
            z.write(f, f.relative_to(DEST.parent))
    return archive, tensor_count


@torch.inference_mode()
def test(archive, scratch):
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt ZIP")
        z.extractall(scratch)
        count = len(z.namelist())
    app = scratch / DEST.name
    manifest = (app / "SHA256SUMS").read_text().splitlines()
    if len(manifest) + 1 != count:
        raise ValueError("Unexpected unlisted file")
    for item in manifest:
        key, rel = item.split("  ", 1)
        if key != sha(app / rel):
            raise ValueError("Extracted file changed")
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(scratch),
        "PYTHONNOUSERSITE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    _, _, _, _, test_ids = next(folds())
    p = int(test_ids[0])
    raw = np.load(ROOT.parent / "prepared/eeg.npy", mmap_mode="r")[p, 0].reshape(120, 8, 400)
    token, orders = ordered(np.load(ROOT / "prepared/token_clean.npy", mmap_mode="r"), p)
    z, v, _, _ = encode(token)
    q = orders[0, 48:]
    np.save(scratch / "eeg.npy", raw[q])
    matched = {}
    for arm, k in (("soft", 0), ("joint", 0), ("joint", 12), ("wet", 48)):
        fold = 0 if arm in DEVICE else None
        name = arm if fold is None else f"{arm}_fold0"
        earlier = orders[0, :k]
        np.savez(scratch / "prior.npz", windows=raw[earlier], hz=FREQ[earlier % 12])
        cmd = [
            sys.executable,
            "scripts/decode_episodic_v11.py",
            "--bundle",
            f"models/{name}.pt",
            "--windows",
            str(scratch / "eeg.npy"),
        ]
        if k:
            cmd.extend(["--prior", str(scratch / "prior.npz")])
        result = subprocess.run(cmd, cwd=app, env=env, capture_output=True, check=False, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        tab = pd.read_csv(io.StringIO(result.stdout))
        idx = np.r_[earlier, q]
        x, a = (torch.from_numpy(b[idx][None]) for b in (z, v))
        known = torch.from_numpy((earlier % 12)[None]) if k else None
        scores = torch.stack(
            [net(x, a, SMOOTH, known)[-1] for net in load(arm, fold, test_ids)]
        ).mean(0)
        pred = scores[0].argmax(-1).numpy()
        if not (
            np.array_equal(tab.zero_based_candidate, pred)
            and np.array_equal(tab.frequency_hz, FREQ[pred])
            and (tab.prior_labels == k).all()
            and np.array_equal(tab.earlier_unlabeled, np.arange(72))
        ):
            raise ValueError("CLI and batch decisions differ")
        matched[f"{arm}_{k}"] = len(q)
    return matched, count


def main():
    if not LINE:
        raise ValueError("Use corrected input root")
    torch.set_num_threads(1)
    path, n = export()
    with tempfile.TemporaryDirectory() as tmp:
        matches, count = test(path, Path(tmp))
    stats = {
        "name": path.name,
        "bytes": path.stat().st_size,
        "files": count,
        "sha256": sha(path),
        "model_files": 17,
        "original_fits": 51,
        "compared_tensors": n,
        "cli_matching_decisions": matches,
    }
    save(DOC / "v11_bundle.json", stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
