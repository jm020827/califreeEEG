#!/usr/bin/env python3
"""SSVEP streaming client. Start a new process for each new user or session."""

from _bootstrap import add_src_to_path

add_src_to_path()

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from cfeg.embodiment.session import EpisodicSession


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--bundle", type=Path, required=True)
    args.add_argument(
        "--windows", type=Path, help="One user's ordered EEG windows [T,8,400] in NPY format"
    )
    args.add_argument(
        "--prior", type=Path, help="Earlier labeled windows NPZ with arrays 'windows' and 'hz'"
    )
    args.add_argument("--describe", action="store_true")
    opt = args.parse_args()
    torch.set_num_threads(1)
    net = EpisodicSession.load(opt.bundle)
    if opt.describe:
        print("v11", net.arm, net.fold)
        print("channels", *net.channel_order)
        print("Hz", *net.freq)
        print("phase_radians", *net.phase)
        print("window 8 x 400, 200 Hz")
        return
    if opt.windows is None:
        args.error("Specify --windows or --describe")
    if opt.prior is not None:
        with np.load(opt.prior, allow_pickle=False) as a:
            values, hz = a["windows"], a["hz"]
            if hz.ndim != 1 or values.shape != (len(hz), 8, 400):
                args.error("Invalid calibration data")
            for item, target in zip(values, hz):
                ids = np.flatnonzero(np.isclose(target, net.freq, atol=1e-5, rtol=0))
                if len(ids) != 1:
                    args.error("Unknown calibration frequency")
                net.add_known_example(item, ids.item())
    x = np.load(opt.windows, mmap_mode="r", allow_pickle=False)
    if x.shape == (8, 400):
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != (8, 400) or not len(x):
        args.error("Expected [8,400] or [T,8,400]")
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(
        ["window", "prior_labels", "earlier_unlabeled", "frequency_hz", "zero_based_candidate"]
    )
    for i, window in enumerate(x):
        item = net.step(window)
        output.writerow(
            [
                i,
                net.paid,
                item["earlier_windows"] - net.paid,
                item["frequency_hz"],
                item["candidate"],
            ]
        )


if __name__ == "__main__":
    main()
