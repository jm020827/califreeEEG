#!/usr/bin/env python3
"""Bounded, idle CUDA allocation for an explicitly requested preparation window.

This is a visible preparation process, not an exclusive scheduler reservation.
An occupied GPU is waited for without creating a CUDA context. A ready marker
hands the same process over to an explicitly supplied experiment command.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--hours", type=float, default=4)
    parser.add_argument("--ready", required=True, type=Path)
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.hours <= 0:
        parser.error("A bounded preparation interval and handoff command are required")
    command = args.command[1:] if args.command[0] == "--" else args.command
    uuid = subprocess.check_output([
        "nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"
    ], text=True).strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    args.status.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.hours * 3600
    allocation = None

    def status(state, **extra):
        payload = {"state": state, "pid": os.getpid(), "gpu": args.gpu,
                   "gpu_uuid": uuid, "time": time.time(), **extra}
        args.status.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload), flush=True)

    def stop(signum, frame):
        status("stopped", signal=signum)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    previous = None
    while time.monotonic() < deadline:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"
        ], text=True)
        others = [int(row.split(",")[1]) for row in raw.splitlines()
                  if row.split(",")[0].strip() == uuid
                  and int(row.split(",")[1]) != os.getpid()]
        if others:
            if previous != "waiting_for_gpu":
                status("waiting_for_gpu", other_pids=others)
                previous = "waiting_for_gpu"
            time.sleep(15)
            continue
        if allocation is None:
            import torch
            allocation = torch.zeros(64 * 1024 * 1024, dtype=torch.float32, device="cuda:0")
            torch.cuda.synchronize()
            status("holding_for_preparation", allocated_mib=256)
            previous = "holding_for_preparation"
        if args.ready.is_file():
            status("handoff", command=command)
            # exec destroys this CUDA context before the training process starts.
            os.execvpe(command[0], command, os.environ)
        time.sleep(5)
    status("preparation_timeout_released")


if __name__ == "__main__":
    main()
