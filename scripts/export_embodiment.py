#!/usr/bin/env python3
"""Export the held-out study decoders. Do not include raw EEG in the archive."""

from _bootstrap import add_src_to_path

add_src_to_path()

import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile, ZIP_DEFLATED
from importlib.metadata import version

import numpy as np
import torch
from cfeg.embodiment.protocol import REPO, LINE, ROOT, sha, save
from cfeg.embodiment.live import OnlineSSVEP
from cfeg.embodiment.transfer import encode
from cfeg.embodiment.streaming import schedule
from cfeg.embodiment.reliability import dual_history

SOURCE = ROOT / "generalization"
DEST = REPO / "artifacts/califreeEEG_20261215"
V9 = ("zhu_dry", "zhu_wet", "beta", "wang", "dong2023", "nakanishi2015", "lee", "lee_low")
BUNDLE = DEST / "models"


def export_weights():
    BUNDLE.mkdir(parents=True, exist_ok=True)
    for name in V9:
        path = SOURCE / "incremental" / f"{name}.pt"
        if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Incomplete or changed weight file")
        dest = BUNDLE / f"v9_{name}.pt"
        copyfile(path, dest)
        model = OnlineSSVEP.load(dest)
        save(
            dest.with_suffix(".json"),
            {
                "sha256": sha(dest),
                "channels": model.channel_order,
                "frequency_hz": model.freq,
                "phase_rad": model.phase,
                "bank": "low" if name == "lee_low" else "standard",
            },
        )
    path = BUNDLE / "v9_zhu_dry.pt"
    cp = torch.load(path, map_location="cpu", weights_only=True)
    cp["format"] = "cfeg-v10.1"
    cp["variant"] = "dual_both"
    cp["states"] = []
    for seed in (42, 123, 456):
        state = torch.load(
            SOURCE / "robust/models/dual_both" / f"s{seed}" / "best.pt",
            map_location="cpu",
            weights_only=True,
        )
        if (
            "zhu" in state["sources"]
            or state["held_out"] != "zhu"
            or state["variant"] != cp["variant"]
        ):
            raise RuntimeError("Wrong V10 model")
        cp["states"].append(state["model"])
    dest = BUNDLE / "v10_zhu_dry.pt"
    torch.save(cp, dest)
    save(
        dest.with_suffix(".json"),
        {**{k: v for k, v in cp.items() if k != "states"}, "sha256": sha(dest)},
    )
    return dest


@torch.inference_mode()
def replay(bundle):
    # Rebuild the ten prefix-only evaluations and check each incremental
    # decision of the exported V10 bundle on one order from every participant.
    dec = OnlineSSVEP.load(bundle)
    clean = np.load(ROOT / "prepared/token_clean.npy", mmap_mode="r")
    total = matched = hits = 0
    for p in range(5, 102):
        tok = clean[p, 0, 4:].reshape(72, 12, 165)
        z, v, t, w = encode(tok)
        for rep in range(10):
            ix = schedule(10, 104729 * p + 1931 * rep + 481214)[48:] - 48
            h, g = dual_history(v[ix], dec.freq, t[ix], w[ix])
            tensor = tuple(torch.from_numpy(a) for a in (z[ix], h, g))
            live = torch.stack([net(*tensor)[1] for net in dec.models]).mean(0)
            pred = live.argmax(-1).numpy()
            hits += int((pred == ix % 12).sum())
            if rep == 0:
                dec.reset()
                seq = np.array([dec.step_tokens(tok[i])["candidate"] for i in ix])
                matched += int((seq == pred).sum())
                total += len(ix)
    if matched != total:
        raise ValueError("Incremental V10 discrepancy")
    import pandas as pd

    table = pd.read_csv(SOURCE / "robust/scored/means.csv")
    expected = table[(table.method == "dual_both") & (table.view == "clean")].accuracy.item()
    if not np.isclose(hits / (10 * total), expected, atol=1.0e-9, rtol=0):
        raise ValueError("Exported checkpoint does not reproduce observed accuracy")
    save(
        ROOT / "summary/v10_export.json",
        {"matches": matched, "decisions": total, "accuracy": expected},
    )
    print("V10 step decisions", matched, "/", total, "replay accuracy", expected)


def package():
    paths = [
        "scripts/_bootstrap.py",
        "scripts/decode_embodiment.py",
        "src/cfeg/__init__.py",
        "src/cfeg/baselines/__init__.py",
        "src/cfeg/baselines/fbcca.py",
        "configs/experiments/embodiment_v7_20261215.json",
    ]
    paths.extend(
        f"src/cfeg/embodiment/{name}.py"
        for name in ("__init__", "protocol", "signal", "tokens", "transfer", "reliability", "live")
    )
    for name in paths:
        path = DEST / name
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(REPO / name, path)
    copyfile(REPO / "docs/kr/embodiment_20261215/inference.md", DEST / "README.md")
    with (DEST / "requirements.txt").open("w") as f:
        for name in ("numpy", "scipy", "torch"):
            f.write(name + "==" + version(name).split("+")[0] + "\n")
    files = [DEST / s for s in paths] + [DEST / "README.md", DEST / "requirements.txt"]
    files.extend(sorted(BUNDLE.glob("v*.pt")))
    files.extend(sorted(BUNDLE.glob("v*.json")))
    manifest = DEST / "SHA256SUMS"
    manifest.write_text(
        "".join(sha(file) + "  " + str(file.relative_to(DEST)) + "\n" for file in files)
    )
    archive = DEST.with_suffix(".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for file in files + [manifest]:
            z.write(file, file.relative_to(DEST.parent))
    print(archive, archive.stat().st_size, sha(archive))


def main():
    if not LINE:
        raise ValueError("Expected line data root")
    torch.set_num_threads(1)
    path = export_weights()
    replay(path)
    package()


if __name__ == "__main__":
    main()
