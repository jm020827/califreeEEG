#!/usr/bin/env python3
"""Frozen pretrained REVE and FBCCA from matched clean/noisy EEG inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from _bootstrap import add_src_to_path
add_src_to_path()
import numpy as np
import pandas as pd
import torch
import wandb
from run_channel_evidence_study import audit_inputs, now
from run_decoder_diagnostics import batches, save_json
from run_spera_benchmark import deterministic_noise
from cfeg.channel_evidence import FilterBankEvidence, quality_features
from cfeg.data.datasets import EEGProcessedDataset, ssvep_directory
from cfeg.decoder_diagnostics import OCCIPITAL_IDS
from cfeg.models.backbones.reve import REVEBackbone, extract_reve_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-cache', type=Path, required=True)
    parser.add_argument('--clean-cache', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one allocated GPU is required')
    torch.set_num_threads(4)
    args.root.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    cache = args.root/'cache'
    cache.mkdir(exist_ok=True)
    dataset = EEGProcessedDataset([Path(os.environ['EEG_DATA_ROOT'])/'processed'/ssvep_directory(d) for d in ('wang','beta')])
    manifest = pd.DataFrame([entry[2] for entry in dataset.entries])
    prior = json.loads((args.source_cache/'complete.json').read_text())['identity']
    if manifest.sample_id.tolist() != prior['sample_ids']:
        raise ValueError('Source manifest order changed')
    signature = hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()
    if json.loads((args.clean_cache/'complete.json').read_text())['source_signature'] != signature:
        raise ValueError('Existing clean evidence does not match the EEG source')
    projection = np.load(args.clean_cache/'reve_projection.npy')
    identity = {'sample_ids': prior['sample_ids'], 'source_signature': signature,
                'source_identity': prior, 'noise_seed': 731927, 'snrs_db': [10, 0],
                'projection_sha256': hashlib.sha256(projection.tobytes()).hexdigest(),
                'noise_location': 'raw preprocessed EEG before both REVE and FBCCA',
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    identity_path = cache/'index_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Input/noise identity changed; use a new study root')
    save_json(identity_path, identity)
    manifest.to_csv(args.root/'manifest.csv', index=False)
    identity_hash = hashlib.sha256(identity_path.read_bytes()).hexdigest()
    shapes = {'fbcca': (40,), 'evidence': (8,40), 'reve64': (64,), 'quality': (64,)}
    record = cache/'wandb.json'
    previous = json.loads(record.read_text()) if record.exists() else {}
    run = wandb.init(entity=os.environ['WANDB_ENTITY'], project=os.environ['WANDB_PROJECT'],
        dir=os.environ['WANDB_DIR'], mode='online', group=args.root.name,
        name='N0_pretrained_REVE_FBCCA_matched_raw_noise_features',
        tags=['calibration-free','frozen-REVE','adapter-noise','feature-extraction'],
        config={k:v for k,v in identity.items() if k not in ('sample_ids','source_identity')},
        id=previous.get('id'), resume='must' if previous else None)
    save_json(record, {'id':run.id, 'url':run.url})
    print(f'W&B {run.url}', flush=True)
    try:
        arrays, frequencies, _ = audit_inputs(args, dataset, manifest, device)
        clean = cache/'clean'
        clean.mkdir(exist_ok=True)
        for field, shape in shapes.items():
            path = args.clean_cache/f'{field}.npy'
            if np.load(path, mmap_mode='r').shape != (len(manifest), *shape):
                raise ValueError(f'Unexpected existing clean shape: {field}')
            target = clean/f'{field}.npy'
            if target.is_symlink() and target.resolve() != path.resolve():
                raise ValueError('Wrong clean-cache link')
            if not target.exists():
                target.symlink_to(path.resolve())
        save_json(clean/'complete.json', {'index_identity_sha256':identity_hash, 'source_signature':signature,
                                         'view':'clean','source':str(args.clean_cache)})
        backbone = REVEBackbone({'hf_model':'brain-bzh/reve-base', 'hf_positions':'brain-bzh/reve-positions',
                                 'local_files_only':True, 'freeze':True}).to(device).eval()
        names = [backbone.canonical_map.id_to_name[i] for i in range(1,65)]
        keep, positions, _ = backbone._resolve_positions(names)
        positions = positions.to(device)
        occ = [[i+1 for i in keep].index(i) for i in OCCIPITAL_IDS]
        projection_tensor = torch.from_numpy(projection).to(device)
        scorer = FilterBankEvidence(frequencies).to(device).eval()
        for view, snr in [('noise10',10),('noise0',0)]:
            root = cache/view
            root.mkdir(exist_ok=True)
            if (root/'complete.json').exists():
                if json.loads((root/'complete.json').read_text())['index_identity_sha256'] != identity_hash:
                    raise ValueError('Noise cache identity mismatch')
                continue
            progress_file = root/'progress.json'
            offset = json.loads(progress_file.read_text())['offset'] if progress_file.exists() else 0
            outputs = {}
            for field, shape in shapes.items():
                path = root/f'{field}.npy'
                if offset and not path.exists():
                    raise ValueError('Progress marker exists without feature array')
                outputs[field] = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+',
                    dtype='float32', shape=(len(manifest),*shape))
            started = time.monotonic()
            for number, indices in enumerate(batches(np.arange(offset,len(manifest)),args.batch_size)):
                noisy = deterministic_noise(arrays['eeg'][indices], indices, snr)
                x = torch.from_numpy(noisy).to(device)
                score, evidence = scorer(x[:,[i-1 for i in OCCIPITAL_IDS]])
                with torch.inference_mode(), torch.amp.autocast('cuda',dtype=torch.float16):
                    encoded = backbone._forward_reve(x[:,keep],positions.unsqueeze(0).expand(len(x),-1,-1))
                tokens = extract_reve_tokens(encoded).float().reshape(len(x),len(keep),-1,backbone.d_model)
                values = {'fbcca':score,'evidence':evidence,'quality':quality_features(evidence),
                          'reve64':tokens[:,occ].mean(2).flatten(1) @ projection_tensor}
                for field,value in values.items():
                    if not torch.isfinite(value).all():
                        raise ValueError(f'Nonfinite noisy feature: {field}')
                    outputs[field][indices] = value.cpu().numpy()
                    outputs[field].flush()
                save_json(progress_file, {'offset':int(indices[-1])+1,'index_identity_sha256':identity_hash})
                if number % 10 == 0:
                    status={'stage':'noise_features','view':view,'trials':int(indices[-1])+1,
                            'total':len(manifest),'elapsed_seconds':time.monotonic()-started,'at':now()}
                    save_json(args.root/'progress.json',status)
                    run.log({f'cache/{view}/trials':status['trials'],f'cache/{view}/elapsed_seconds':status['elapsed_seconds']})
                    print(json.dumps(status),flush=True)
            save_json(root/'complete.json', {'index_identity_sha256':identity_hash,'source_signature':signature,
                                             'view':view,'snr_db':snr,'finished_at':now()})
        save_json(cache/'complete.json', {'index_identity_sha256':identity_hash,'views':['clean','noise10','noise0']})
    except BaseException as exc:
        save_json(cache/'failure.json', {'error':repr(exc),'at':now()})
        run.finish(exit_code=1)
        raise
    else:
        run.finish()


if __name__ == '__main__':
    main()
