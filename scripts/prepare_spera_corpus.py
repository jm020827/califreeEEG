#!/usr/bin/env python3
"""Collect SPERA source datasets and publish reproducible, subject-held benchmarks.

Downloads remain outside Git. Public PhysioNet files are verified against the
publisher's SHA256SUMS. No login, agreement acceptance, or restricted-data bypass
is attempted. ``complete.json`` is written last and is the training hand-off.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mne
import numpy as np
import requests
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

DEFAULT_ROOT = Path('/mnt/ssd3/jm020827/califreeEEG/eeg_data/spera_corpus')
PAPER = 'https://arxiv.org/html/2610.10571v1'
S3 = 'https://physionet-open.s3.amazonaws.com'
SPLIT_SEED = 20261013


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def guard(root, minimum_gb):
    free = shutil.disk_usage(root).free
    if free < minimum_gb * 1024**3:
        raise RuntimeError(f'Storage guard: only {free / 1024**3:.1f} GiB free; need {minimum_gb} GiB')


def download(url, path, expected=None, minimum_gb=100):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_suffix(path.suffix + '.download.json')
    if path.exists() and (expected is not None or receipt.exists()):
        actual = digest(path)
        if actual == (expected or json.loads(receipt.read_text())['sha256']):
            return {'path': str(path), 'sha256': actual, 'bytes': path.stat().st_size, 'url': url}
        raise RuntimeError(f'Existing file checksum mismatch; preserving file: {path}')
    partial = path.with_suffix(path.suffix + '.part')
    # A killed process may have received the entire object but not renamed it.
    # Recognize that valid state instead of sending an invalid EOF Range request.
    if expected is not None and partial.exists() and digest(partial) == expected:
        partial.replace(path)
        result = {'path': str(path), 'sha256': expected, 'bytes': path.stat().st_size,
                  'url': url, 'publisher_checksum_verified': True}
        write_json(receipt, result)
        return result
    last = None
    for attempt in range(4):
        try:
            guard(path.parent, minimum_gb)
            offset = partial.stat().st_size if partial.exists() else 0
            with requests.get(url, stream=True, timeout=(15, 90),
                              headers={'Range': f'bytes={offset}-'} if offset else {}) as response:
                response.raise_for_status()
                append = offset > 0 and response.status_code == 206
                with partial.open('ab' if append else 'wb') as output:
                    for block in response.iter_content(1024**2):
                        guard(path.parent, minimum_gb)
                        output.write(block)
            actual = digest(partial)
            if expected is not None and actual != expected:
                raise RuntimeError(f'Publisher SHA256 mismatch: {path}')
            partial.replace(path)
            result = {'path': str(path), 'sha256': actual, 'bytes': path.stat().st_size,
                      'url': url, 'publisher_checksum_verified': expected is not None}
            write_json(receipt, result)
            return result
        except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
            last = exc
            if attempt < 3:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f'Download failed: {url}: {last}')


def acquire_physionet(root, dataset, workers, minimum_gb):
    source = {'physionet_mi': 'eegmmidb', 'mental_arithmetic': 'eegmat',
              'siena': 'siena-scalp-eeg'}[dataset]
    raw = root / 'raw' / dataset
    base = f'{S3}/{source}/1.0.0'
    sums_path = raw / 'SHA256SUMS.txt'
    download(f'{base}/SHA256SUMS.txt', sums_path, minimum_gb=minimum_gb)
    checksums = {}
    for line in sums_path.read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        name = name.lstrip('* ')
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError(f'Unsafe publisher filename: {name}')
        checksums[name] = checksum
    # Full original EDF recordings, annotation files, and all publisher metadata.
    jobs = [(name, sha) for name, sha in checksums.items()
            if not name.endswith(('.zip', '.tar', '.tar.gz'))]
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download, f'{base}/{name}', raw / name, sha, minimum_gb): name
                   for name, sha in jobs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results.append(future.result())
            except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
                errors.append({'name': name, 'error': str(exc)})
            if (len(results) + len(errors)) % 100 == 0:
                print(f'{dataset}: {len(results)}/{len(jobs)} files verified, {len(errors)} errors', flush=True)
    state = {'dataset': dataset, 'source': base, 'files': results, 'errors': errors,
             'complete': not errors, 'bytes': sum(r['bytes'] for r in results)}
    write_json(raw / 'acquisition.json', state)
    if errors:
        raise RuntimeError(f'{dataset}: {len(errors)} download errors; see acquisition.json')
    print(f'{dataset}: raw complete ({state["bytes"] / 1024**3:.2f} GiB)', flush=True)
    return state


def montage_names(raw, dataset):
    positions = mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
    lookup = {name.upper(): name for name in positions}
    names, picks = [], []
    for i, name in enumerate(raw.ch_names):
        clean = re.sub(r'^EEG\s*', '', name, flags=re.IGNORECASE).strip().strip('.')
        # MAT's A2-A1 is a bipolar reference derivation, not an A2 scalp sensor.
        if '-' in clean:
            continue
        if clean.upper() in lookup:
            names.append(lookup[clean.upper()])
            picks.append(i)
    expected = 64 if dataset == 'physionet_mi' else 19
    if len(names) != expected or len(set(names)) != len(names):
        raise ValueError(f'{dataset}: expected {expected} distinct scalp EEG channels, got {names}')
    return names, np.asarray([positions[n] for n in names], dtype=np.float32), picks


def processed_signal(raw, picks, mains):
    native = float(raw.info['sfreq'])
    signal = raw.get_data(picks=picks)
    if mains < native / 2:
        b, a = iirnotch(mains, 30, fs=native)
        signal = filtfilt(b, a, signal, axis=-1)
    high = min(75.0, native / 2 - 1.0)
    signal = sosfiltfilt(butter(4, [0.5, high], btype='bandpass', fs=native, output='sos'), signal, axis=-1)
    rate = round(native)
    if not np.isclose(native, rate):
        raise ValueError(f'Noninteger sampling rate requires explicit policy: {native}')
    divisor = math.gcd(rate, 200)
    return resample_poly(signal, 200 // divisor, rate // divisor, axis=-1)


def subject_partition(subjects):
    subjects = np.asarray(sorted(set(subjects)), dtype=np.int64)
    shuffled = np.random.default_rng(SPLIT_SEED).permutation(subjects)
    train_end, val_end = int(len(subjects) * .6), int(len(subjects) * .8)
    groups = [shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]]
    return {int(s): i for i, group in enumerate(groups) for s in group}, [sorted(g.tolist()) for g in groups]


def preprocess(root, dataset, minimum_gb):
    raw_dir, out = root / 'raw' / dataset, root / 'processed' / dataset
    marker = out / 'complete.json'
    if marker.exists():
        print(f'{dataset}: processed complete marker already exists', flush=True)
        return
    acquisition = json.loads((raw_dir / 'acquisition.json').read_text())
    if not acquisition['complete']:
        raise RuntimeError('Cannot preprocess incomplete acquisition')
    out.mkdir(parents=True, exist_ok=True)
    chunks, records, rejected = [], [], []
    common_names = None
    files = sorted(raw_dir.glob('S*/S*R*.edf')) if dataset == 'physionet_mi' else sorted(raw_dir.glob('Subject*.edf'))
    for file in files:
        if dataset == 'physionet_mi':
            match = re.fullmatch(r'S(\d+)R(\d+)\.edf', file.name)
            subject, run = map(int, match.groups())
            if run not in {4, 6, 8, 10, 12, 14}:
                continue
        else:
            match = re.fullmatch(r'Subject(\d+)_(\d)\.edf', file.name)
            subject, run = map(int, match.groups())
        raw = mne.io.read_raw_edf(file, preload=True, verbose='ERROR')
        names, coords, picks = montage_names(raw, dataset)
        if common_names is None:
            common_names = names
            np.save(out / 'coords.npy', coords)
        elif names != common_names:
            raise ValueError(f'Channel order changed in {file}')
        signal = processed_signal(raw, picks, 60 if dataset == 'physionet_mi' else 50)
        candidates = []
        if dataset == 'physionet_mi':
            for i, ann in enumerate(raw.annotations):
                if ann['description'] not in {'T1', 'T2'}:
                    continue
                if ann['duration'] < 4.0 - 1 / raw.info['sfreq']:
                    rejected.append({'file': str(file), 'annotation': i, 'reason': 'cue_shorter_than_four_seconds', 'duration': ann['duration']})
                    continue
                label = {'T1': 0, 'T2': 1}[ann['description']] + (2 if run in {6, 10, 14} else 0)
                candidates.append((i, float(ann['onset']), label))
        else:
            candidates = [(i, float(4 * i), run - 1) for i in range(signal.shape[-1] // 800)]
        windows, chunk_records = [], []
        for i, onset, label in candidates:
            start = round(onset * 200)
            window = signal[:, start:start + 800]
            if window.shape[-1] != 800:
                rejected.append({'file': str(file), 'annotation': i, 'reason': 'incomplete_window'})
                continue
            scale = window.std(-1, keepdims=True)
            if not np.isfinite(window).all() or (scale < 1e-12).any():
                rejected.append({'file': str(file), 'annotation': i, 'reason': 'nonfinite_or_flat_channel'})
                continue
            window = np.clip((window - window.mean(-1, keepdims=True)) / scale, -15, 15).astype(np.float32)
            windows.append(window)
            chunk_records.append({'sample_id': f'{dataset}:{subject:03d}:{run:02d}:{i:03d}',
                                  'subject_id': subject, 'run': run, 'label': label,
                                  'onset_seconds': onset, 'source_file': str(file.relative_to(root))})
        if windows:
            guard(root, minimum_gb)
            chunk = out / 'chunks' / f'{file.stem}.npy'
            chunk.parent.mkdir(exist_ok=True)
            np.save(chunk, np.stack(windows))
            chunks.append(chunk)
            records.extend(chunk_records)
        if len(chunks) % 50 == 0:
            print(f'{dataset}: processed {len(chunks)} runs, {len(records)} windows', flush=True)
    if not records:
        raise RuntimeError(f'{dataset}: no valid windows')
    mapping, groups = subject_partition([r['subject_id'] for r in records])
    guard(root, minimum_gb + len(records) * len(common_names) * 800 * 4 / 1024**3)
    eeg = np.lib.format.open_memmap(out / 'eeg.npy', mode='w+', dtype=np.float32,
                                  shape=(len(records), len(common_names), 800))
    offset = 0
    for chunk in chunks:
        values = np.load(chunk, mmap_mode='r')
        eeg[offset:offset + len(values)] = values
        offset += len(values)
    eeg.flush()
    del eeg
    for record in records:
        record['split'] = mapping[record['subject_id']]
    np.save(out / 'labels.npy', np.asarray([r['label'] for r in records], dtype=np.int64))
    np.save(out / 'subjects.npy', np.asarray([r['subject_id'] for r in records], dtype=np.int64))
    np.save(out / 'split.npy', np.asarray([r['split'] for r in records], dtype=np.uint8))
    with (out / 'manifest.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {'dataset': dataset, 'sfreq': 200, 'window_seconds': 4,
                'channel_names': common_names, 'channel_count': len(common_names), 'shape': [len(records), len(common_names), 800],
                'class_names': ['imagined_left_fist', 'imagined_right_fist', 'imagined_both_fists', 'imagined_both_feet'] if dataset == 'physionet_mi' else ['rest', 'mental_arithmetic'],
                'normalization': 'per-window per-channel zscore; clip +/-15; no population statistics',
                'preprocessing': 'continuous notch60(MI)/50(MAT)Hz Q30; Butterworth4 0.5-min(75,Nyquist-1)Hz zero-phase; polyphase200Hz; nonoverlapping4s windows',
                'source': acquisition['source'], 'source_urls': [acquisition['source']],
                'subject_split_seed': SPLIT_SEED, 'subject_splits': dict(zip(['train', 'val', 'test'], groups)),
                'split_codes': {'train': 0, 'val': 1, 'test': 2},
                'protocol_note': 'New fixed subject-held split and 4-second crops; not a reproduction of paper numerical results.' +
                                 (' MAT raw EDF has 21 channels: 19 scalp EEG electrodes, the bipolar A2-A1 reference derivation, and ECG. This benchmark uses only the 19 scalp electrodes, excluding both A2-A1 and ECG; it differs from the paper\'s 20-channel, 5-second MAT protocol.' if dataset == 'mental_arithmetic' else ''),
                'excluded_windows': rejected, 'n_samples': len(records)}
    write_json(out / 'metadata.json', metadata)
    checks = {name: digest(out / name) for name in ['eeg.npy', 'labels.npy', 'subjects.npy', 'split.npy', 'coords.npy', 'manifest.csv', 'metadata.json']}
    write_json(marker, {'complete': True, 'dataset': dataset, 'n_samples': len(records),
                        'shape': metadata['shape'], 'sha256': checks, 'created_unix': time.time()})
    print(f'{dataset}: READY {metadata["shape"]}; subject split {[len(g) for g in groups]}', flush=True)


def list_openneuro(dataset):
    endpoint = 'https://s3.amazonaws.com/openneuro.org/'
    params = {'list-type': '2', 'prefix': dataset + '/'}
    result = []
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    while True:
        response = requests.get(endpoint, params=params, timeout=45)
        response.raise_for_status()
        tree = ET.fromstring(response.content)
        for node in tree.findall('s3:Contents', ns):
            key = node.findtext('s3:Key', namespaces=ns)
            size = int(node.findtext('s3:Size', namespaces=ns))
            # EEG and BIDS metadata; avoid derived duplicated data or other modalities.
            relative = key[len(dataset) + 1:]
            if '..' in Path(relative).parts or Path(relative).is_absolute():
                raise ValueError(f'Unsafe remote object key: {key}')
            if relative and not relative.startswith(('derivatives/', 'sourcedata/', '.')) and ('/eeg/' in key or '/' not in relative or relative.endswith(('_scans.tsv', '_sessions.tsv'))):
                result.append({'key': key, 'bytes': size, 'etag': node.findtext('s3:ETag', namespaces=ns)})
        if tree.findtext('s3:IsTruncated', namespaces=ns) != 'true':
            break
        params['continuation-token'] = tree.findtext('s3:NextContinuationToken', namespaces=ns)
    return result


def acquire_openneuro(root, catalog, budget_gb, minimum_gb, workers):
    inventory, state, consumed = [], [], 0
    for item in catalog['datasets']:
        if item.get('repository') != 'OpenNeuro':
            continue
        try:
            files = list_openneuro(item['name'])
            inventory.append((sum(f['bytes'] for f in files), item['name'], files))
        except (OSError, ValueError, RuntimeError, ET.ParseError, requests.RequestException) as exc:
            state.append({'dataset': item['name'], 'status': 'inventory_error', 'error': str(exc)})
    write_json(root / 'openneuro_inventory.json', [{'dataset': name, 'bytes': size, 'files': files} for size, name, files in inventory])
    for size, name, files in sorted(inventory):
        if consumed + size > budget_gb * 1024**3:
            state.append({'dataset': name, 'status': 'deferred_storage_budget', 'bytes': size})
            write_json(root / 'openneuro_status.json', state)
            continue
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(download, 'https://s3.amazonaws.com/openneuro.org/' + f['key'], root / 'raw' / 'openneuro' / f['key'], None, minimum_gb): f for f in files if f['bytes']}
            for future in as_completed(futures):
                try:
                    future.result()
                except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
                    failures.append(str(exc))
        consumed += size
        state.append({'dataset': name, 'status': 'raw_eeg_downloaded' if not failures else 'download_errors',
                      'bytes': size, 'errors': failures, 'scope': 'EEG raw and BIDS metadata only',
                      'version_note': 'Current public S3 objects with captured ETag; paper snapshot unspecified'})
        write_json(root / 'openneuro_status.json', state)
        print(f'OpenNeuro {name}: {state[-1]["status"]}, cumulative {consumed / 1024**3:.1f} GiB', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--datasets', default='physionet_mi,mental_arithmetic')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--minimum-free-gb', type=float, default=100)
    parser.add_argument('--openneuro-budget-gb', type=float, default=0)
    parser.add_argument('--catalog', type=Path, default=Path('configs/data/spera_corpus_catalog.json'))
    parser.add_argument('--preprocess-only', action='store_true')
    parser.add_argument('--download-only', action='store_true')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for dataset in filter(None, args.datasets.split(',')):
        if not args.preprocess_only:
            acquire_physionet(args.root, dataset, args.workers, args.minimum_free_gb)
        if not args.download_only:
            preprocess(args.root, dataset, args.minimum_free_gb)
    if args.openneuro_budget_gb > 0:
        acquire_openneuro(args.root, json.loads(args.catalog.read_text()), args.openneuro_budget_gb,
                          args.minimum_free_gb, args.workers)


if __name__ == '__main__':
    main()
