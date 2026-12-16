#!/usr/bin/env python3
"""User-authorized GPU5 sharing with a per-process allocator memory ceiling."""
import argparse
import os
from pathlib import Path
import runpy
import sys
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--memory-gb',type=float,default=12)
    p.add_argument('command',nargs=argparse.REMAINDER);args=p.parse_args()
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:raise ValueError('Missing experiment script')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='GPU-a818abb2-72c6-c028-c1c5-d827821348c0' or torch.cuda.device_count()!=1:
        raise RuntimeError('Only explicitly authorized shared GPU5 is allowed')
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.95,args.memory_gb*1024**3/total),0)
    print(f'GPU5 shared mode: PyTorch allocation ceiling {args.memory_gb:g}GiB; existing processes retained',flush=True)
    sys.path.insert(0,str(Path(command[0]).resolve().parent));sys.argv=command
    runpy.run_path(command[0],run_name='__main__')


if __name__=='__main__':main()
