#!/usr/bin/env python3
"""Offline-only Lee54 recovery; immutable original downloads and new output root."""
import argparse
from pathlib import Path
from prepare_additional_ssvep import lee
from prepare_spera_corpus import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--raw-roots', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name, parent in {
        'nakanishi2015': args.raw_roots[-1],
        'dong2023': args.raw_roots[0],
        'kalunga2016': args.raw_roots[0],
    }.items():
        target = parent/'processed'/name
        if not (target/'complete.json').is_file():
            raise FileNotFoundError(target/'complete.json')
        link = args.root/'processed'/name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(target.resolve(), target_is_directory=True)
        elif link.resolve()!=target.resolve():
            raise ValueError(f'Unexpected existing dataset target: {link}')
    try:
        lee(args.root, list(range(1, 55)), 2, reuse_root=args.raw_roots[0],
            extra_reuse_roots=args.raw_roots[1:], flat_policy='zero_and_mask', offline_only=True)
    except BaseException as exc:
        write_json(args.root/'failure.json', {'error': repr(exc)})
        raise
    write_json(args.root/'finished.json', {'lee_subjects': 54, 'downloaded_new_bytes': 0,
                                         'flat_policy': 'zero_and_mask'})


if __name__ == '__main__':
    main()
