#!/usr/bin/env python3
"""Zero-history, no external labels for selection. Whole-corpus estimates are exploratory."""

from _bootstrap import add_src_to_path

add_src_to_path()
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import json
import h5py
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.io import loadmat
import torch
import yaml
from cfeg.embodiment.protocol import ROOT, REPO, LINE, init_run, save, sha, zscore, progress
from cfeg.embodiment.signal import remove_line, transform, basis, scores, unit
from cfeg.embodiment.model import DeviceDecoder, PRIMARY
from cfeg.embodiment.streaming import coordinates
from cfeg.embodiment.tokens import tokens, fbcca_from_tokens

OUT = ROOT / "external"
DATA = Path(os.environ["EEG_DATA_ROOT"])
LEGACY = Path(
    os.environ.get(
        "V7_LEGACY_CACHE",
        Path.home() / "califreeEEG-data/experiments/20261027/calibration_transfer_v4/ssvep/cache",
    )
)
PROTOCOL = REPO / "configs/experiments/embodiment_v7_external_20261215.json"
CHANNELS = ["POZ", "PO3", "PO4", "PO5", "PO6", "OZ", "O1", "O2"]
OLD = ["PZ", "PO3", "PO4", "POZ", "PO7", "O1", "OZ", "O2"]
REFERENCE = ROOT.parent / "references"


def read(name, channels, meta_only=False):
    if name in ("wang", "beta"):
        folder = DATA / "processed" / ("wang_v2" if name == "wang" else "beta_v1")
        frame = pd.read_parquet(folder / "manifest.parquet")
        names = [
            a["name"]
            for a in yaml.safe_load((REPO / "configs/canonical_channels.yaml").read_text())[
                "channels"
            ]
        ]
        freq = frame.groupby("label").stimulus_frequency_hz.first().values
        phi = frame.groupby("label").stimulus_phase_rad.first().values
        if name == "wang":
            info = loadmat(REFERENCE / "Freq_Phase.mat", simplify_cells=True)
            src = info["freqs"].argsort()
            if not np.allclose(phi, info["phases"][src]) or not np.allclose(
                freq, info["freqs"][src]
            ):
                raise ValueError("Raw phase/frequency order differs")
            if names != [
                l.split()[-1].upper()
                for l in (REFERENCE / "64-channels.loc").read_text().splitlines()
                if l.strip()
            ]:
                raise ValueError("Native channel order differs")
            frame["block"] = frame.trial_id.astype(int) % 6
        else:
            info = loadmat(DATA / "raw/beta/S1.mat", simplify_cells=True)["data"]["suppl_info"]
            if not np.allclose(phi, info["phases"][info["freqs"].argsort()]):
                raise ValueError("BETA phases changed")
            phi = phi + 2 * np.pi * freq * (-0.01)
            frame["block"] = frame.trial_id.astype(int) // 40
        if meta_only:
            return frame, freq, phi
        idx = [names.index(c) for c in channels]
        with h5py.File(folder / "signals.h5", "r") as h:
            if not np.array_equal(h["y"][:], frame.label):
                raise ValueError("EEG order mismatch")
            chunks = h["x"].chunks[0]
            x = np.concatenate(
                [h["x"][s : s + chunks][:, idx] for s in range(0, len(frame), chunks)]
            )
    else:
        folder = LEGACY / name
        frame = pd.read_csv(folder / "manifest.csv")
        meta = json.loads((folder / "metadata.json").read_text())
        names = [n.upper() for n in meta["posterior_channels"]]
        freq = np.array(meta["frequencies"])
        phi = (np.arange(len(freq)) % 4) * np.pi / 2
        frame["block"] = frame.trial_id.astype(int)
        if meta_only:
            return frame, freq, phi
        mapped = [{"PO5": "PO7", "PO6": "PO8"}.get(c, c) for c in channels]
        idx = [names.index(c) for c in mapped]
        x = np.load(folder / "clean/eeg.npy", mmap_mode="r")[:, idx]
    if (frame.groupby(["subject_id", "block"]).label.nunique() != len(freq)).any():
        raise ValueError("Invalid block index")
    if frame.duplicated(["subject_id", "block", "label"]).any():
        raise ValueError("Duplicate samples")
    if x.shape != (len(frame), 8, 400) or not np.isfinite(x).all():
        raise ValueError("Invalid signal")
    return x, frame, freq, phi


def fbcca_effect():
    f = LEGACY / "wang"
    old = pd.read_csv(f / "manifest.csv")
    anchor = np.load(f / "clean/anchor.npy")
    x, frame, frequencies, _ = read("wang", OLD)
    orig = np.asarray(np.load(f / "clean/eeg.npy", mmap_mode="r"))
    idx = frame.set_index("sample_id").loc[old.sample_id].h5_index.to_numpy()
    if not np.array_equal(frame.label.to_numpy()[idx], old.label.to_numpy()):
        raise ValueError("Trial mismatch in Wang comparison")
    ref = basis(frequencies)

    def compute(a):
        with ThreadPoolExecutor(4) as ex:
            chunks = [a[s : s + 128] for s in range(0, len(a), 128)]
            return np.concatenate(list(ex.map(lambda v: scores(transform(v), ref)[0], chunks)))

    recalculated = compute(orig)
    if not np.array_equal(recalculated.argmax(1), anchor.argmax(1)):
        raise ValueError("Cannot reproduce archive FBCCA")
    corrected = compute(x[idx])
    audit = old[["sample_id", "subject_id", "label"]].copy()
    audit["before"] = recalculated.argmax(1) == old.label
    audit["corrected"] = corrected.argmax(1) == old.label
    first = pd.read_parquet(DATA / "processed/wang_v1/manifest.parquet").iloc[0]
    orig_names = [s.upper() for s in first.channel_names_original]
    real = [
        l.split()[-1].upper()
        for l in (REFERENCE / "64-channels.loc").read_text().splitlines()
        if l.strip()
    ]
    mapped = {n: real[orig_names.index(n)] for n in OLD}
    by = audit.groupby("subject_id")[["before", "corrected"]].mean()
    by.to_csv(OUT / "wang_remapping.csv")
    result = {
        "users": len(by),
        "trials": len(audit),
        "same_labels": True,
        "intended_vs_actual": mapped,
        "before": float(by.before.mean()),
        "corrected": float(by.corrected.mean()),
        "changed": int((corrected.argmax(1) != anchor.argmax(1)).sum()),
        "subjects_better": int((by.corrected > by.before).sum()),
        "channel_reference_sha256": sha(REFERENCE / "64-channels.loc"),
        "phase_sha256": sha(REFERENCE / "Freq_Phase.mat"),
    }
    save(OUT / "wang_remapping.json", result)
    progress("external", **result)
    return result


def model_set(method):
    nets = []
    for fold in range(5):
        src = ROOT / "neural" / method / f"f{fold}" / "best.pt"
        net = DeviceDecoder(method)
        net.load_state_dict(torch.load(src, map_location="cpu", weights_only=True)["model"])
        nets.append(net.eval())
    return nets


@torch.inference_mode()
def apply_models(nets, x, e):
    out = []
    for s in range(0, len(x), 192):
        z = torch.from_numpy(x[s : s + 192].copy())
        device = torch.full((len(z),), e)
        out.append(torch.stack([net(z, device)[0] for net in nets]).mean(0).numpy())
    return np.concatenate(out)


def external_order(frame, seed=20261215):
    rng = np.random.default_rng(seed)
    for person, records in frame.groupby("subject_id"):
        yield (
            person,
            np.concatenate([rng.permutation(b.index) for _, b in records.groupby("block")]),
        )


def stream(x, logits, freq, frame):
    # An empty, frequency-local template. Public files do not recover exact
    # within-block order. No labels, subject ID or schedule reach inference.
    out = np.empty_like(logits)
    k = np.exp(-0.5 * np.subtract.outer(freq, freq) ** 2).astype(np.float32)
    prob = softmax(logits, axis=-1)
    for _, idx in external_order(frame):
        responses = coordinates(x[idx])
        picked = prob[idx].argmax(-1)
        accepted = (prob[idx].max(-1) >= 0.9).astype(np.float32)
        weight = k[picked] * accepted[:, None]
        past = responses[np.arange(len(idx)), picked]
        history = np.zeros_like(responses)
        np.cumsum(weight[:-1, :, None] * past[:-1, None, :], axis=0, out=history[1:])
        n = np.cumsum(accepted) - accepted
        similarity = (unit(responses) * unit(history)).sum(-1)
        out[idx] = zscore(logits[idx]) + zscore(similarity) * np.minimum(n[:, None] / 3, 1)
    return out


def features(name):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    path = folder / "tokens.npy"
    if path.exists() and (folder / "ready.json").exists():
        frame, freq, phi = read(name, CHANNELS, meta_only=True)
        z = np.load(path, mmap_mode="r")
        if z.shape != (len(frame), len(freq), 165):
            raise ValueError("Stale external data")
        return z, frame, freq
    x, frame, freq, phi = read(name, CHANNELS)
    z = np.lib.format.open_memmap(
        path, mode="w+", shape=(len(frame), len(freq), 165), dtype=np.float32
    )

    def fill(start):
        b = x[start : start + 96]
        z[start : start + len(b)] = tokens(transform(remove_line(b)), freq, phi)

    with ThreadPoolExecutor(4) as ex:
        for i, _ in enumerate(ex.map(fill, range(0, len(frame), 96))):
            if i % 25 == 0:
                progress("external", data=name, processed=min(len(frame), (i + 1) * 96))
    z.flush()
    save(
        folder / "ready.json",
        {
            "sha256": sha(path),
            "frequencies": freq,
            "phase": phi,
            "n": len(frame),
            "protocol": sha(PROTOCOL),
            "channels": CHANNELS,
        },
    )
    return z, frame, freq


def main():
    if not LINE:
        raise ValueError("Use the line corrected root")
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cfg = json.loads(PROTOCOL.read_text())
    cfg["external_sha256"] = sha(PROTOCOL)
    models = {m: model_set(m) for m in (PRIMARY, "bands_only")}
    remap = OUT / "wang_remapping.json"
    with init_run(OUT, "V7 | frozen transfer to four external datasets", cfg, "external") as run:
        audit = json.loads(remap.read_text()) if remap.exists() else fbcca_effect()
        run.summary.update(
            {"wang_old34/before": audit["before"], "wang_old34/corrected": audit["corrected"]}
        )
        rows = []
        for name in ("nakanishi2015", "wang", "beta", "dong2023"):
            e = int(cfg["branches"][name] == "wet")
            x, frame, freq = features(name)
            pred = {"fbcca": fbcca_from_tokens(x)}
            for m, nets in models.items():
                pred[m] = apply_models(nets, x, e)
            pred["stream"] = stream(x, pred[PRIMARY], freq, frame)
            np.savez(OUT / name / "predictions.npz", **pred)
            # Only after all scores are fixed are targets used to compute accuracy.
            res = frame[["subject_id", "block", "label"]].copy()
            for k, z in pred.items():
                res[k] = z.argmax(-1) == frame.label
            by = res.groupby("subject_id")[list(pred)].mean()
            by.to_csv(OUT / name / "participants.csv")
            row = {
                "data": name,
                "n": len(by),
                "trials": len(frame),
                "classes": len(freq),
                **by.mean().to_dict(),
            }
            rows.append(row)
            progress("external", **row)
            run.log({f"external/{name}/{m}": float(row[m]) for m in pred})
            if name == "wang":
                new = by[
                    by.index.astype(str).str.extract(r"(\d+)$", expand=False).astype(int) == 35
                ]
                if len(new) != 1:
                    raise ValueError("S35 not unique")
                rows.append(
                    {
                        "data": "wang_S35",
                        "n": 1,
                        "trials": 240,
                        "classes": len(freq),
                        **new.iloc[0].to_dict(),
                    }
                )
                run.summary.update({f"wang_S35/{m}": float(rows[-1][m]) for m in pred})
            pd.DataFrame(rows).to_csv(OUT / "means.csv", index=False)
    save(OUT / "complete.json", {"datasets": 4, "fitted_on_external": False})


if __name__ == "__main__":
    main()
