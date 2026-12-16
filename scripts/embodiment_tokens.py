#!/usr/bin/env python3
"""Build source augmentation and held-out corruption features independently."""

from _bootstrap import add_src_to_path

add_src_to_path()
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from cfeg.embodiment.protocol import PREP, arrays, save, progress
from cfeg.embodiment.signal import stress, transform
from cfeg.embodiment.tokens import tokens, WIDTH


def main():
    if not (PREP / "ready.json").exists():
        raise RuntimeError("Missing input")
    raw, bands, w, rho = [arrays(k) for k in ("eeg", "bank", "white", "rho2")]
    for idx, view in enumerate(("clean", "train", "pink5", "contact")):
        marker = PREP / f"token_{view}.json"
        if marker.exists():
            continue
        x = np.lib.format.open_memmap(
            PREP / f"token_{view}.npy",
            mode="w+",
            dtype="float32",
            shape=(102, 2, 10, 12, 12, WIDTH),
        )

        def worker(p):
            if view == "clean":
                a = tokens(
                    bands[p].reshape(240, 5, 8, 400),
                    rho=rho[p].reshape(240, 5, 12),
                    w=w[p].reshape(240, 5, 8, 8),
                )
            else:
                xx = stress(raw[p].reshape(240, 8, 400), 20261215 + 1000 * idx + p, view)
                a = tokens(transform(xx))
            x[p] = a.reshape(2, 10, 12, 12, WIDTH)

        with ThreadPoolExecutor(max_workers=4) as pool:
            for count, _ in enumerate(pool.map(worker, range(102)), 1):
                if count % 20 == 0:
                    progress("tokens", view=view, users=count)
        x.flush()
        save(marker, {"view": view, "shape": x.shape, "per_record": True})
        progress("tokens", view=view, users=102)
    progress("tokens", complete=True)


if __name__ == "__main__":
    main()
