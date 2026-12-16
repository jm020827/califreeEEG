#!/usr/bin/env python3
"""Make matched episodes for the timing and broadband perturbation study."""

from _bootstrap import add_src_to_path

add_src_to_path()
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from prepare_noise_v10 import BASE, PLAN, OUT, SOURCES
from prepare_transfer_v9 import schedule_for
from evaluate_transfer_v9 import client
from cfeg.embodiment.protocol import progress, save, sha
from cfeg.embodiment.reliability import VIEWS, rotate, dual_history, relative
from cfeg.embodiment.transfer import encode


def make(source, role, view, p):
    c = client(source, p)
    freq = c["freq"]
    if view in ("noise", "both"):
        stat, vec, top, weight = encode(np.load(OUT / "noisy" / source / f"p{p}.npy"))
    else:
        stat, vec, top, weight = (c[key] for key in ("static", "vec", "top", "weight"))
    if view in ("jitter", "both"):
        rng = np.random.default_rng(234461 + p + SOURCES.index(source) * 541)
        delta = rng.uniform(-1, 1, len(vec)) * rng.uniform(0.005, 0.050)
        v = rotate(vec, freq, delta)
        vec = v
    b = c["blocks"]
    y = c["y"]

    def build(idx, known=None):
        earlier = (vec[known], y[known]) if known is not None else None
        h, g = dual_history(vec[idx], freq, top[idx], weight[idx], known=earlier)
        return stat[idx], h, g, y[idx]

    if role == "val":
        return build(schedule_for(source, p, b, 0))
    rng = np.random.default_rng(1231452 + 71 * p)
    ep1 = build(rng.permutation(len(b)))
    ep2 = build(rng.permutation(np.flatnonzero(b != b.min())), np.flatnonzero(b == b.min()))
    return tuple(np.concatenate([u, v]) for u, v in zip(ep1, ep2))


def main():
    if json.loads((OUT / "noise_ready.json").read_text())["protocol"] != sha(PLAN):
        raise ValueError("Missing sources")
    roles = json.loads((BASE / "source_split.json").read_text())
    for s in SOURCES:
        for role in ("train", "val"):
            for view in VIEWS:
                d = OUT / "episodes" / s / role / view
                d.mkdir(parents=True, exist_ok=True)
                # V9 serializes rows in manifest order, including validation
                # people, whose selection array itself has been permuted.
                ordered = [p for p in roles[s]["all"] if p in roles[s][role]]
                with ThreadPoolExecutor(3) as pool:
                    rows = list(pool.map(lambda p: make(s, role, view, p), ordered))
                for name, a in zip(("static", "history", "gate", "label"), zip(*rows)):
                    z = np.concatenate(a)
                    if not np.isfinite(z).all():
                        raise ValueError(f"Nonfinite {name}")
                    if view == "clean":
                        old = np.load(
                            BASE / "source_episodes" / s / role / f"{name}.npy", mmap_mode="r"
                        )
                        match = z[..., :32] if name == "history" else z
                        if not np.allclose(match, old, atol=1e-6):
                            raise ValueError(f"Changed V9 episode {s} {role} {name}")
                    np.save(d / f"{name}.npy", z)
                del rows, a, z
                progress("robust_inputs", source=s, role=role, view=view)
    save(OUT / "ready.json", {"protocol": sha(PLAN), "sources": SOURCES, "views": VIEWS})


if __name__ == "__main__":
    main()
