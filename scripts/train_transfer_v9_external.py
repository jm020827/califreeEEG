#!/usr/bin/env python3
"""A deployment fit with all five development corpora. No access to Lee."""

from train_transfer_v9 import check_episodes, fit, SEEDS
import argparse
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    seed = parser.parse_args().seed
    torch.set_num_threads(2)
    check_episodes()
    fit("lee", seed)


if __name__ == "__main__":
    main()
