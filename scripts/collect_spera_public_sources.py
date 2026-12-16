#!/usr/bin/env python3
"""Resumable public-source expansion; restricted sources remain explicit blockers.

Run independent ``openneuro``, ``extras`` and ``moabb`` lanes in tmux. Every lane
uses the designated archive filesystem and preserves a minimum free-space guard.
No account credentials or dataset agreement acceptance are synthesized here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests
from prepare_spera_corpus import (
    acquire_openneuro,
    acquire_physionet,
    download,
    guard,
    write_json,
)

DEFAULT_ARCHIVE = Path('/mnt/sata1/jm020827/califreeEEG/eeg_data/spera_corpus')


def verify_md5(path, expected):
    if not expected:
        return
    with Path(path).open('rb') as handle:
        actual = hashlib.file_digest(handle, 'md5').hexdigest()
    if actual != expected.removeprefix('md5:'):
        raise RuntimeError(f'Publisher MD5 mismatch: {path}')


def extras(args):
    states = []
    jobs = [('Mumtaz', 'https://api.figshare.com/v2/articles/4244171'),
            ('NMT', 'https://zenodo.org/api/records/10909103')]
    for name, url in jobs:
        try:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            metadata = response.json()
            directory = args.root / 'raw' / name
            write_json(directory / 'publisher_metadata.json', metadata)
            files = metadata['files']
            if name == 'NMT' and metadata['metadata']['title'] != 'NMT':
                raise RuntimeError('Unexpected NMT publisher record title')
            results = []
            for item in files:
                filename = item.get('name', item.get('key'))
                if Path(filename).name != filename:
                    raise ValueError(f'Unsafe publisher filename {filename}')
                remote = item.get('download_url') or item['links']['self']
                result = download(remote, directory / filename, minimum_gb=args.minimum_free_gb)
                verify_md5(directory / filename, item.get('computed_md5', item.get('checksum')))
                result['publisher_md5_verified'] = bool(item.get('computed_md5', item.get('checksum')))
                results.append(result)
            state = {'dataset': name, 'status': 'raw_downloaded', 'files': results,
                     'bytes': sum(r['bytes'] for r in results)}
            write_json(directory / 'acquisition.json', state)
        except (OSError, ValueError, RuntimeError, KeyError, requests.RequestException) as exc:
            state = {'dataset': name, 'status': 'acquisition_error', 'error': str(exc)}
        states.append(state)
        write_json(args.root / 'public_extras_status.json', states)
        print(json.dumps({k:v for k,v in state.items() if k != 'files'}), flush=True)
    try:
        result = acquire_physionet(args.root, 'siena', args.workers, args.minimum_free_gb)
        states.append({'dataset': 'Siena', 'status': 'raw_downloaded', 'bytes': result['bytes']})
    except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
        states.append({'dataset': 'Siena', 'status': 'acquisition_error', 'error': str(exc)})
    write_json(args.root / 'public_extras_status.json', states)


def moabb_one(args):
    import inspect

    from moabb import datasets

    aliases = {'Lee2019ERP': 'Lee2019_ERP', 'Lee2019MI': 'Lee2019_MI', 'Lee2019SSVEP': 'Lee2019_SSVEP'}
    klass = getattr(datasets, args.dataset, None) or getattr(datasets, aliases.get(args.dataset, ''), None)
    if klass is None:
        raise RuntimeError(f'Dataset class unavailable in installed MOABB: {args.dataset}')
    dataset = klass()
    # These datasets request explicit agreement acceptance. Let the user provide
    # that authority after reviewing the publisher's terms, not a code default.
    if 'accept' in inspect.signature(dataset.data_path).parameters:
        raise RuntimeError('Publisher agreement acceptance required; automatic acceptance disabled')
    directory = args.root / 'raw' / 'moabb' / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    status = {'dataset': args.dataset, 'doi': dataset.doi, 'subjects': [], 'errors': []}
    for subject in dataset.subject_list:
        guard(args.root, args.minimum_free_gb)
        try:
            paths = dataset.data_path(subject, path=str(directory), update_path=False,
                                      force_update=False, verbose='ERROR')
            status['subjects'].append({'subject': int(subject), 'paths': [str(p) for p in paths]})
        except (OSError, ValueError, RuntimeError, KeyError, requests.RequestException) as exc:
            status['errors'].append({'subject': int(subject), 'error': str(exc)})
        write_json(directory / 'acquisition.json', status)
    status['status'] = 'raw_downloaded' if not status['errors'] else 'partial_or_blocked'
    write_json(directory / 'acquisition.json', status)
    if status['errors']:
        raise RuntimeError(f'{len(status["errors"])} subject acquisition errors')


def moabb(args):
    catalog = json.loads(args.catalog.read_text())
    rows = [r for r in catalog['datasets'] if r['repository'] == 'MOABB']
    # Public downstream BCIC-IV-2a is the BNCI2014_001 dataset.
    rows.append({'name': 'BNCI2014_001', 'paper_hours': 10})
    states = []
    for row in sorted(rows, key=lambda r: r.get('paper_hours', 0)):
        guard(args.root, args.minimum_free_gb)
        name = row['name']
        directory = args.root / 'raw' / 'moabb' / name
        directory.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--lane', 'moabb-one',
                   '--root', str(args.root), '--dataset', name, '--minimum-free-gb', str(args.minimum_free_gb)]
        with (directory / 'download.log').open('a') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            error = None
            while process.poll() is None:
                try:
                    guard(args.root, args.minimum_free_gb)
                except RuntimeError as exc:
                    error = str(exc)
                    os.killpg(process.pid, signal.SIGTERM)
                    break
                time.sleep(5)
            code = process.wait()
        states.append({'dataset': name, 'status': 'raw_downloaded' if code == 0 else 'partial_or_blocked',
                       'return_code': code, 'error': error, 'details': str(directory / 'download.log')})
        write_json(args.root / 'moabb_status.json', states)
        print(json.dumps(states[-1]), flush=True)
        if error:
            raise RuntimeError(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--catalog', type=Path, default=Path('configs/data/spera_corpus_catalog.json'))
    parser.add_argument('--lane', required=True, choices=['openneuro', 'extras', 'moabb', 'moabb-one'])
    parser.add_argument('--dataset')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--minimum-free-gb', type=float, default=500)
    # Collection is deliberately opt-in after the user's small-subset decision.
    parser.add_argument('--openneuro-budget-gb', type=float, default=0)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    guard(args.root, args.minimum_free_gb)
    if args.lane == 'openneuro':
        acquire_openneuro(args.root, json.loads(args.catalog.read_text()), args.openneuro_budget_gb,
                          args.minimum_free_gb, args.workers)
    elif args.lane == 'extras':
        extras(args)
    elif args.lane == 'moabb':
        moabb(args)
    else:
        moabb_one(args)


if __name__ == '__main__':
    main()
