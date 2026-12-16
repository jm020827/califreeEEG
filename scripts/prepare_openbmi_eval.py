#!/usr/bin/env python3
"""Re-extract both OpenBMI phases strictly within each two-second interval."""

from _bootstrap import add_src_to_path

add_src_to_path()
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample_poly
import pandas as pd
import time
from cfeg.embodiment.protocol import ROOT, REPO, LINE, save, progress, sha
from embodiment_external import LEGACY
from prepare_transfer_v9 import OUT as BASE

OUT = BASE / "openbmi"
PLAN = REPO / "configs/experiments/embodiment_v9_lee_20261215.json"
CH = ("POZ", "PO3", "PO4", "PO9", "PO10", "OZ", "O1", "O2")
FREQ = np.array([5.45, 6.67, 8.57, 12.0])
PHASES = ("train", "test")


def process(job):
    p, s, path = job
    filename = OUT / "windows" / f"p{p}_s{s}.npz"
    if filename.exists():
        with np.load(filename) as a:
            if str(a["protocol"]) == sha(PLAN):
                return p, s
    buf = {"protocol": sha(PLAN)}
    for part in PHASES:
        name = f"EEG_SSVEP_{part}"
        mat = loadmat(Path(path), variable_names=[name], simplify_cells=True)[name]
        fs = mat["fs"]
        if fs != 1000:
            raise ValueError("Unexpected OpenBMI sample rate")
        ids = {int(k): str(v).lower() for k, v in mat["class"]}
        if ids != {1: "up", 2: "left", 3: "right", 4: "down"}:
            raise ValueError("Class map mismatch")
        t = mat["t"].astype(int).ravel()
        if len(t) != 100 or not np.all(np.diff(t) > 2140):
            raise ValueError(f"Timing issue for {p} session {s}")
        labels = mat["y_dec"].astype(int).ravel()
        if len(labels) != len(t) or (labels < 1).any() or (labels > 4).any():
            raise ValueError("Invalid cues")
        directions = [ids[int(i)] for i in labels]
        if [str(w).lower() for w in mat["y_class"]] != directions:
            raise ValueError("Direction mismatch")
        idx = [list(map(str.upper, mat["chan"])).index(n) for n in CH]
        cut = mat["smt"][140:2140, :, idx].transpose(1, 2, 0)
        raw = mat["x"]
        if cut.shape != (100, 8, 2000) or not np.isfinite(cut).all():
            raise ValueError("Invalid OpenBMI segment")
        for i, onset in enumerate(t):
            if not np.array_equal(raw[onset + 140 : onset + 2140, idx].T, cut[i]):
                raise RuntimeError(f"Segment index mismatch for {p} session {s} {part}")
        ok = cut.std(-1) > 1e-8
        band = sosfiltfilt(butter(4, [3, 90], fs=fs, btype="bandpass", output="sos"), cut, axis=-1)
        x = resample_poly(band, 1, 5, axis=-1)
        scale = x.std(-1, keepdims=True)
        valid = ok & (scale[..., 0] > 1.0e-8)
        x = np.where(
            valid[..., None],
            ((x - x.mean(-1, keepdims=True)) / scale.clip(1e-8)).clip(-15, 15),
            0.0,
        )
        if (~valid.any(-1)).any():
            raise ValueError(f"All channels flat, {p} {s}")
        buf[part] = x.astype(np.float32)
        buf[part + "_t"] = t
        buf[part + "_y"] = 4 - labels
        buf[part + "_valid"] = valid
        del mat, raw, cut
    if np.array_equal(buf["train"], buf["test"]):
        raise ValueError("Duplicate phases")
    tmp = filename.with_suffix(".part.npz")
    np.savez(tmp, **buf)
    tmp.replace(filename)
    return p, s


def main():
    if not LINE:
        raise ValueError("Use corrected data directory")
    (OUT / "windows").mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(LEGACY / "lee2019_ssvep/manifest.csv")
    jobs = [
        (int(p), int(s), group.source_file.unique().item())
        for (p, s), group in manifest.groupby(["subject_id", "session_id"])
    ]
    if {(p, s) for p, s, _ in jobs} != {(p, s) for p in range(1, 55) for s in [1, 2]}:
        raise ValueError("Missing OpenBMI session")
    errors = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(process, job): job for job in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                f.result()
            except Exception as err:
                errors.append([futures[f][:2], repr(err)])
                print(errors[-1], flush=True)
                save(OUT / "issues.json", errors)
            if n % 4 == 0:
                progress(
                    "openbmi",
                    sessions=n,
                    failed=len(errors),
                    seconds=round(time.monotonic() - start),
                )
    if errors:
        raise RuntimeError(f"{len(errors)} issues. See issues.json")
    rows = []
    for p, s, _ in jobs:
        with np.load(OUT / "windows" / f"p{p}_s{s}.npz") as a:
            for phase in PHASES:
                rows.append(
                    {
                        "subject": p,
                        "session": s,
                        "part": phase,
                        "min_spacing_ms": int(np.diff(a[phase + "_t"]).min()),
                        "flat_windows": int((~a[phase + "_valid"].all(-1)).sum()),
                        "fewest_per_class": int(np.bincount(a[phase + "_y"], minlength=4).min()),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "timing_audit.csv", index=False)
    save(
        OUT / "ready.json",
        {
            "trials": 21600,
            "sessions": 108,
            "subjects": 54,
            "protocol": sha(PLAN),
            "test_trials": 10800,
            "within_window_only": True,
            "channels": CH,
            "frequencies": FREQ,
        },
    )


if __name__ == "__main__":
    main()
