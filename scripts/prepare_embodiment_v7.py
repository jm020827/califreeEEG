#!/usr/bin/env python3
"""Build the immutable wearable input, filter bank and exact trial coordinates."""

from _bootstrap import add_src_to_path

add_src_to_path()
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from scipy.io import loadmat
from cfeg.embodiment.protocol import ROOT, OLD, PREP, STUDY, FREQ, REPO, sha, save, folds, progress
from cfeg.embodiment.protocol import LINE
from cfeg.embodiment.signal import basis, transform, scores, remove_line


def prepare():
    PREP.mkdir(parents=True, exist_ok=True)
    if (PREP / "ready.json").exists():
        raise FileExistsError("Use existing prepared input or assign a fresh root")
    if shutil.disk_usage(ROOT).free < 80 * 10**9:
        raise RuntimeError("Insufficient free space on experiment volume")
    prev = OLD / "processed"
    meta = json.loads((prev / "complete.json").read_text())
    if sha(REPO / "configs/data/wearable.yaml") != meta["identity"]["config_sha256"]:
        raise ValueError("Mismatch with verified preprocessing configuration")
    if (
        sha(prev / "complete.json")
        != json.loads((OLD / "features/complete.json").read_text())["source_identity"]
    ):
        raise ValueError("Anchor identity changed")
    frame = pd.read_csv(prev / "manifest.csv")
    frame["row"] = np.arange(len(frame))
    cols = ["subject", "electrode", "block", "label"]
    frame = frame.sort_values(cols).reset_index(drop=True)
    expected = pd.MultiIndex.from_product(
        [range(1, 103), range(2), range(1, 11), range(12)], names=cols
    )
    if not frame.set_index(cols).index.equals(expected) or frame.sample_id.duplicated().any():
        raise ValueError("Missing or duplicated recording")
    if (
        not np.allclose(FREQ[frame.label], frame.frequency_hz)
        or not (frame.electrode_type == np.where(frame.electrode, "wet", "dry")).all()
    ):
        raise ValueError("Invalid electrode or frequency order")
    first = (ROOT.parent if LINE else ROOT) / "references/subjects.mat"
    if hashlib.md5(first.read_bytes()).hexdigest() != "bb5ecd520cbf5f6945e9d39b20e1bca5":
        raise ValueError("Publisher checksum mismatch")
    raw = loadmat(first, simplify_cells=True)["Subjects_Information"]
    if raw[0, -1] != "Headband to wear first" or list(raw[1:, 0]) != [
        f"sub{i}" for i in range(1, 103)
    ]:
        raise ValueError("Headband order is unavailable")
    order = raw[1:, -1] == "Wet"
    if order.sum() != 49 or (raw[1:, -1] == "Dry").sum() != 53:
        raise ValueError("Unexpected headband totals")
    np.save(PREP / "wet_first.npy", order)
    frame["role"] = np.where(frame.block <= 4, "support", "query")
    frame.to_csv(PREP / "records.csv", index=False)
    for legacy in (True, False):
        save(
            PREP / ("legacy.json" if legacy else "folds.json"),
            [
                {
                    "fold": i,
                    "seed": seed,
                    "train": train + 1,
                    "validation": val + 1,
                    "test": test + 1,
                }
                for i, seed, train, val, test in folds(legacy)
            ],
        )
    x = np.load(prev / "eeg.npy", mmap_mode="r")[frame.row.to_numpy()]
    old = np.load(OLD / "features/anchor.npy")[frame.row.to_numpy()]
    if x.shape != (24480, 8, 400) or not np.isfinite(x).all():
        raise ValueError("Unexpected input")
    prefix = (102, 2, 10, 12)

    def line_fraction(a):
        power = abs(np.fft.rfft(a.astype(float), axis=-1)) ** 2
        return power[..., 100] / power.sum(-1).clip(1e-12)

    before = line_fraction(x).reshape(*prefix, 8)
    if LINE:
        for start in range(0, len(x), 240):
            x[start : start + 240] = remove_line(x[start : start + 240])
    after = line_fraction(x).reshape(*prefix, 8)
    np.savez(PREP / "line_power.npz", before=before, after=after)
    save(
        PREP / "line.json",
        {
            "corrected": LINE,
            "audit_subjects_1_to_5": before[:5].mean((0, 2, 3, 4)),
            "pre": before.mean((0, 2, 3, 4)),
            "post": after.mean((0, 2, 3, 4)),
        },
    )
    np.save(PREP / "eeg.npy", x.reshape(*prefix, 8, 400))
    ref = basis()
    files = {}
    for name, dims in {
        "bank": (5, 8, 400),
        "white": (5, 8, 8),
        "rho2": (5, 12),
        "fbcca": (12,),
    }.items():
        files[name] = np.lib.format.open_memmap(
            PREP / f"{name}.npy", mode="w+", dtype="float32", shape=prefix + dims
        )

    def worker(person):
        sl = slice(person * 240, (person + 1) * 240)
        b = transform(x[sl])
        anchor, rr, _, w, _ = scores(b, ref)
        for k, v in zip(files, [b, w, rr, anchor]):
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite " + k)
            files[k][person] = v.reshape(2, 10, 12, *v.shape[1:])
        return float(np.max(np.abs(anchor - old[sl]))), int(
            np.sum(anchor.argmax(-1) != old[sl].argmax(-1))
        )

    progress("prepare", users=0)
    with ThreadPoolExecutor(max_workers=5) as pool:
        errors = []
        for n, item in enumerate(pool.map(worker, range(102)), 1):
            errors.append(item)
            if n % 10 == 0:
                progress("prepare", users=n)
    for v in files.values():
        v.flush()
    match = {
        "max_score_error": max(d for d, _ in errors),
        "changed_predictions": sum(n for _, n in errors),
    }
    if not LINE and (match["changed_predictions"] or match["max_score_error"] > 1e-4):
        save(PREP / "anchor_discrepancy.json", match)
        raise ValueError("Project FBCCA disagreement")
    save(
        PREP / "ready.json",
        {
            "recordings": len(x),
            "wet_first": int(order.sum()),
            "dry_first": int((~order).sum()),
            "protocol": sha(STUDY),
            "source": {f.name: sha(f) for f in [prev / "eeg.npy", prev / "manifest.csv", first]},
            "sorted_shape": prefix,
            "compared_to_original_FBCCA": match,
            "line_rejection": LINE,
        },
    )
    progress("prepare", users=102, done=True, **match)


if __name__ == "__main__":
    prepare()
