#!/usr/bin/env python3
"""Independent white Gaussian training noise. Never read target evaluators."""

from _bootstrap import add_src_to_path

add_src_to_path()
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from embodiment_external import read, CHANNELS
from prepare_transfer_v9 import OUT as BASE, LABS
from cfeg.embodiment.protocol import REPO, save, progress, sha
from cfeg.embodiment.signal import transform, remove_line
from cfeg.embodiment.tokens import tokens

PLAN = REPO / "configs/experiments/embodiment_v10_reliability_20261215.json"
OUT = BASE / "robust"
SOURCES = tuple(s for s in LABS if s != "zhu")


def main():
    for j, source in enumerate(SOURCES):
        d = OUT / "noisy" / source
        d.mkdir(parents=True, exist_ok=True)
        raw, frame, freq, phi = read(source, CHANNELS)

        def worker(item):
            sid, rows = item
            p = int(str(sid).replace("sub", ""))
            path = d / f"p{p}.npy"
            rng = np.random.default_rng(672331 + 131 * j + p)
            x = remove_line(raw[rows.index])
            noise = rng.standard_normal(size=x.shape)
            noise -= noise.mean(-1, keepdims=True)
            snr = rng.uniform(0.0, 15.0, (len(x), 1, 1))
            x += 10 ** (-snr / 20) * noise / noise.std(-1, keepdims=True) * x.std(-1, keepdims=True)
            x = (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True).clip(1e-8)
            a = tokens(transform(x), freq, phi)
            np.save(path, a)

        with ThreadPoolExecutor(4) as pool:
            for n, _ in enumerate(pool.map(worker, frame.groupby("subject_id")), 1):
                if n % 10 == 0:
                    progress("noise_v10", source=source, subjects=n)
        del raw
    save(OUT / "noise_ready.json", {"protocol": sha(PLAN), "sources": SOURCES})


if __name__ == "__main__":
    main()
