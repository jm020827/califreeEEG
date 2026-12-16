#!/usr/bin/env python3
"""Per-query sufficient statistics for low-rank CCA. Never fit to a test set."""

from _bootstrap import add_src_to_path

add_src_to_path()

from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from cfeg.embodiment.classic import template_wave, REF
from cfeg.embodiment.protocol import ROOT, REPO, LINE, arrays, progress, save, sha
from cfeg.embodiment.signal import transform

OUT = ROOT / "filter"
PLAN = REPO / "configs/experiments/embodiment_v6_filtered_20261215.json"


def check():
    gate = json.loads((ROOT / "classic/gate.json").read_text())
    if not LINE or len(gate) != 10 or not all(t["pass"] and t["pp"] >= 3 for t in gate):
        raise RuntimeError("The corrected-reference gate was not met")


def moments(x):
    # Uniform scaling over channels and time cancels from CCA and LS.
    x = x.astype(float)
    x /= np.linalg.norm(x, axis=(-2, -1), keepdims=True).clip(1e-10)
    return x, x @ x.swapaxes(-1, -2), x @ REF.transpose(1, 0, 2).reshape(400, 120)


def main():
    check()
    OUT.mkdir(exist_ok=True)
    raw = arrays("eeg")
    bank = arrays("bank")
    files = {}
    for key, n in [
        ("cov", 8),
        ("harmonic", 120),
        ("personal", 72),
        ("noise_cov", 8),
        ("noise_harmonic", 120),
        ("noise_personal", 24),
    ]:
        files[key] = np.lib.format.open_memmap(
            OUT / f"{key}.npy", mode="w+", dtype="float32", shape=(102, 2, 72, 5, 8, n)
        )

    def fill(p):
        support = bank[p, :, :4].astype(float)
        profiles = np.array([[template_wave(a[:k].mean(0)) for k in (1, 2, 4)] for a in support])
        ref = profiles.transpose(3, 4, 0, 1, 2).reshape(5, 400, -1)
        ref24 = profiles[:, 1].transpose(2, 3, 0, 1).reshape(5, 400, -1)
        for e in (0, 1):
            x, cov, freq = moments(bank[p, e, 4:].reshape(72, 5, 8, 400))
            files["cov"][p, e] = cov
            files["harmonic"][p, e] = freq
            files["personal"][p, e] = x @ ref
            a = raw[p, e, 4:].reshape(72, 8, 400)
            noise = np.random.default_rng(80001 + p * 2 + e).normal(size=a.shape)
            noise -= noise.mean(-1, keepdims=True)
            noisy = a + noise / noise.std(-1, keepdims=True) * a.std(-1, keepdims=True) * 10 ** (
                -15 / 20
            )
            noisy = (noisy - noisy.mean(-1, keepdims=True)) / noisy.std(-1, keepdims=True).clip(
                1e-9
            )
            x, cov, freq = moments(transform(noisy))
            files["noise_cov"][p, e] = cov
            files["noise_harmonic"][p, e] = freq
            files["noise_personal"][p, e] = x @ ref24

    with ThreadPoolExecutor(4) as pool:
        for count, _ in enumerate(pool.map(fill, range(102)), 1):
            if count % 10 == 0:
                progress("filter_features", people=count)
    for f in files.values():
        f.flush()
    save(
        OUT / "ready.json",
        {"people": 102, "sha256": sha(PLAN), "reference": sha(ROOT / "classic/gate.json")},
    )


if __name__ == "__main__":
    main()
