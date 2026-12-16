#!/usr/bin/env python3
"""Reuse verified raw views; extract matched eight-channel REVE features on GPU5."""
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
from cfeg.restart_study import noise_view
from cfeg.models.backbones.reve import REVEBackbone, extract_reve_tokens
from cfeg.multidataset_calibration import AdaptiveFilterEvidence, posterior_indices
from run_decoder_diagnostics import batches

DATASETS = ['wang', 'beta']
VIEWS = ['clean', 'gaussian', 'channel', 'pink5']


def save_json(path,value):
    """Process-specific atomic publication for concurrent CPU/GPU phases."""
    path=Path(path)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(cache, paired=None):
    marker = json.loads((cache/'complete.json').read_text())
    output = {}
    for name in DATASETS:
        folder = cache/name
        metadata = json.loads((folder/'metadata.json').read_text())
        manifest = pd.read_csv(folder/'manifest.csv', dtype={'subject_id':str})
        if manifest.sample_id.duplicated().any(): raise ValueError('Duplicate sample IDs')
        np.testing.assert_allclose(manifest.stimulus_frequency_hz, 8 + .2 * manifest.label)
        if metadata['source_signature'] != marker['signature']: raise ValueError('Cache identity mismatch')
        if metadata['posterior_channels'] != ['PZ','PO3','PO4','POZ','PO7','O1','OZ','O2']:
            raise ValueError('This paired study requires the same eight posterior electrodes')
        d = {'metadata':metadata, 'manifest':manifest, 'labels':manifest.label.to_numpy(np.int64),
             'subjects':manifest.subject_id.to_numpy(str)}
        for view in VIEWS:
            if view == 'pink5':
                if paired is None: continue
                path = paired/name/view
                if not (path/'complete.json').exists(): raise ValueError('Missing held-out noise view')
            else:
                path = folder/view
                if json.loads((path/'complete.json').read_text())['signature'] != marker['signature']:
                    raise ValueError('Mismatched view')
            d[view] = {field:np.load(path/f'{field}.npy', mmap_mode='r')
                       for field in ['reve_full','eeg','anchor']}
            if paired is not None:
                feature_path=paired/name/view
                if not (feature_path/'complete.json').exists():raise ValueError('Incomplete paired feature extraction')
                d[view]['reve_full']=np.load(feature_path/'reve_full.npy',mmap_mode='r')
            if any(len(a)!=len(manifest) for a in d[view].values()): raise ValueError('Trial count changed')
        output[name] = d
    return output


def audit(args):
    data = load_data(args.cache)
    identity = {'v4_identity_sha256':digest(args.cache/'identity.json'),
                'v4_completion_sha256':digest(args.cache/'complete.json'),
                'datasets':{}, 'new_raw_downloads':False}
    for name,d in data.items():
        files = {}
        for view in ['clean','gaussian','channel']:
            for field in ['reve_full','eeg','anchor']:
                p=args.cache/name/view/f'{field}.npy';a=d[view][field]
                if not np.isfinite(a).all(): raise ValueError('Nonfinite reused cache')
                files[f'{view}/{field}']={'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'shape':list(a.shape)}
        identity['datasets'][name]={'manifest_sha256':digest(args.cache/name/'manifest.csv'),
            'metadata_sha256':digest(args.cache/name/'metadata.json'),'trials':len(d['labels']),
            'subjects':len(np.unique(d['subjects'])),'files':files}
    save_json(args.root/'input_audit.json',identity)
    return data,identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--source-cache',type=Path,required=True)
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--batch-size',type=int,default=48)
    args=p.parse_args();args.root.mkdir(parents=True,exist_ok=True)
    data,identity=audit(args)
    root=args.root/'paired_cache';root.mkdir(exist_ok=True)
    signature={'inputs':identity,'method_code':digest('src/cfeg/restart_study.py'),
        'extractor_code':digest(__file__), 'views':VIEWS,
        'context':'Same eight posterior EEG channels for both backbones, fresh features',
        'heldout_view':'pink5','heldout_training_or_selection_allowed':False,
        'hf_revisions':json.loads((args.cache/'identity.json').read_text())['hf_revisions']}
    if (root/'identity.json').exists() and json.loads((root/'identity.json').read_text())!=signature:
        raise ValueError('Pink feature identity changed')
    save_json(root/'identity.json',signature)
    if args.audit_only:
        print(json.dumps({'stage':'input_audit_complete','trials':19360,'datasets':DATASETS}),flush=True);return
    if torch.cuda.device_count()!=1: raise RuntimeError('Exactly one assigned GPU required')
    import wandb
    torch.set_num_threads(4)
    if (root/'complete.json').exists():return
    previous=json.loads((root/'wandb.json').read_text()) if (root/'wandb.json').exists() else {}
    run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],
        dir=os.environ['WANDB_DIR'],mode='online',group=os.environ['CFEG_WANDB_GROUP'],
        name='V5_F0_matched_8channel_REVE_features_and_unseen_noise',config=signature,
        id=previous.get('id'),resume='must' if previous else None)
    save_json(root/'wandb.json',{'id':run.id,'url':run.url})
    try:
        backbone=REVEBackbone({'hf_model':'brain-bzh/reve-base','hf_positions':'brain-bzh/reve-positions',
            'local_files_only':True,'freeze':True}).to('cuda').eval().requires_grad_(False)
        for name,d in data.items():
            n=len(d['manifest']);names=d['metadata']['posterior_channels']
            keep,positions,missing=backbone._resolve_positions(names);positions=positions.to('cuda')
            if len(keep)!=8:raise ValueError(f'Missing posterior coordinates: {missing}')
            scorer=AdaptiveFilterEvidence(d['metadata']['frequencies']).to('cuda').eval()
            for view in VIEWS:
                folder=root/name/view;folder.mkdir(parents=True,exist_ok=True)
                if (folder/'complete.json').exists():continue
                state=folder/'progress.json';offset=json.loads(state.read_text())['offset'] if state.exists() else 0
                arrays={}
                fields=[('reve_full',(8,512))]
                if view=='pink5':fields += [('eeg',(8,400)),('anchor',(40,))]
                for field,shape in fields:
                    path=folder/f'{field}.npy'
                    if offset and not path.exists():raise ValueError('Missing resumable cache array')
                    arrays[field]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',
                        dtype='float32',shape=(n,*shape))
                for batch in batches(np.arange(offset,n),args.batch_size):
                    x=(noise_view(d['clean']['eeg'][batch],batch,seed=20261208+(0 if name=='wang' else 100000))
                       if view=='pink5' else np.asarray(d[view]['eeg'][batch]))
                    xt=torch.as_tensor(np.array(x),device='cuda')
                    with torch.inference_mode():
                        with torch.amp.autocast('cuda',dtype=torch.float16):
                            result=backbone._forward_reve(xt,positions[None].expand(len(xt),-1,-1))
                        features=extract_reve_tokens(result).float().reshape(len(xt),8,-1,512).mean(2)
                        values={'reve_full':features,'eeg':xt}
                        if view=='pink5':values['anchor']=scorer(xt)[0]
                    for field,array in arrays.items():
                        value=values[field].cpu().numpy()
                        if not np.isfinite(value).all():raise ValueError('Nonfinite feature')
                        array[batch]=value;array.flush()
                    save_json(state,{'offset':int(batch[-1])+1})
                    progress={'stage':'matched_8channel_feature_extraction','dataset':name,'view':view,
                              'completed':int(batch[-1])+1,'total':n,'time':time.time()}
                    save_json(args.root/'progress.json',progress)
                    if int(batch[0])%480==0:print(json.dumps(progress),flush=True)
                    run.log({f'features/{name}/{view}/completed':int(batch[-1])+1})
                save_json(folder/'complete.json',{'rows':n,'source_signature':identity['v4_completion_sha256']})
        save_json(root/'complete.json',{'datasets':DATASETS,'time':time.time()})
    except BaseException as exc:
        save_json(root/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
    else:run.finish()


if __name__=='__main__':main()
