#!/usr/bin/env python3
"""Decode a single participant and session from a 2-second window sequence."""

from _bootstrap import add_src_to_path

add_src_to_path()

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from cfeg.embodiment.live import OnlineSSVEP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--windows", type=Path, help="Ordered float array, shape [T,8,400]. NPY format."
    )
    parser.add_argument(
        "--prior",
        type=Path,
        help="Optional NPZ of earlier labeled examples, arrays 'windows' and 'hz'.",
    )
    parser.add_argument(
        "--describe", action="store_true", help="Display required channel order and protocol."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    decoder = OnlineSSVEP.load(args.bundle)
    if args.describe:
        print("channels", *decoder.channel_order)
        print("Hz", *decoder.freq)
        print("phase_radians", *decoder.phase)
        print("window 8 x 400, 200 Hz, one person per session")
        return
    if not args.windows:
        parser.error("Specify --windows or --describe")
    known = 0
    if args.prior:
        with np.load(args.prior, allow_pickle=False) as support:
            x = support["windows"]
            y = support["hz"]
            if x.shape != (len(y), 8, 400) or y.ndim != 1:
                parser.error("Inconsistent support examples")
            for window, f in zip(x, y):
                match = np.flatnonzero(np.isclose(decoder.freq, f, atol=1.0e-5, rtol=0))
                if len(match) != 1:
                    parser.error(f"Not a candidate frequency: {f}")
                decoder.add_known_example(window, int(match[0]))
                known += 1
    windows = np.load(args.windows, mmap_mode="r", allow_pickle=False)
    if windows.shape == (8, 400):
        windows = windows[None]
    if windows.ndim != 3 or windows.shape[1:] != (8, 400) or not len(windows):
        parser.error("Expected one [8,400] window or an ordered [T,8,400] session")
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(
        ["window", "prior_labels", "earlier_unlabeled", "frequency_hz", "zero_based_candidate"]
    )
    for i, window in enumerate(windows):
        outcome = decoder.step(window)
        output.writerow(
            [
                i,
                known,
                outcome["earlier_windows"] - known,
                outcome["frequency_hz"],
                outcome["candidate"],
            ]
        )


if __name__ == "__main__":
    main()
