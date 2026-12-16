#!/usr/bin/env python3
"""Frozen REVE channel features with explicit variable-frequency candidate banks."""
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
from cfeg.data.datasets import EEGProcessedDataset, ssvep_directory
from cfeg.data.preprocess import CanonicalChannelMap
from cfeg.models.backbones.reve import REVEBackbone,extract_reve_tokens
from cfeg.multidataset_calibration import AdaptiveFilterEvidence,local_quality,matched_noise,posterior_indices
from cfeg.storage_budget import guard_new_storage
from run_decoder_diagnostics import save_json,batches

VIEWS=['clean','gaussian','channel']


def sources(args):
    marker=json.loads((args.source_cache/'complete.json').read_text())['identity']
    for path,old in marker['assets'].items():
        stat=Path(path).stat()
        if old!={'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}: raise ValueError(f'Old data changed: {path}')
    dataset=EEGProcessedDataset([Path(os.environ['EEG_DATA_ROOT'])/'processed'/ssvep_directory(d) for d in ['wang','beta']])
    manifest=pd.DataFrame([e[2] for e in dataset.entries])
    if manifest.sample_id.tolist()!=marker['sample_ids']: raise ValueError('Old cache sample order changed')
    eeg=np.load(args.source_cache/'eeg.npy',mmap_mode='r')
    channel_map=CanonicalChannelMap.from_yaml()
    names=[channel_map.id_to_name[i] for i in range(1,65)]
    result={}
    for name in ['wang','beta']:
        indices=np.flatnonzero(manifest.dataset_id.eq(name))
        frame=manifest.iloc[indices].copy().reset_index(drop=True)
        frame['session_id']=1
        root=Path(os.environ['EEG_DATA_ROOT'])/'processed'/ssvep_directory(name)
        classes=json.loads((root/'class_map.json').read_text())
        frequencies=[classes[str(i)]['stimulus_frequency_hz'] for i in range(40)]
        result[name]={'manifest':frame,'names':names,'frequencies':frequencies,'eeg':eeg,
                      'indices':indices,'source':{'marker':marker,'source_cache':str(args.source_cache)}}
    for name in args.new_datasets:
        root=args.additional/'processed'/name
        if not (root/'complete.json').exists() and args.fallback_additional is not None:
            root=args.fallback_additional/'processed'/name
        complete=json.loads((root/'complete.json').read_text())
        for file,old_hash in complete['sha256'].items():
            h=hashlib.sha256()
            with (root/file).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024**2),b''): h.update(block)
            if h.hexdigest()!=old_hash: raise ValueError(f'New processed source changed: {file}')
        metadata=json.loads((root/'metadata.json').read_text())
        frame=pd.read_csv(root/'manifest.csv')
        x=np.load(root/'eeg.npy',mmap_mode='r')
        np.testing.assert_array_equal(frame.label,np.load(root/'labels.npy'))
        np.testing.assert_allclose(np.asarray(metadata['frequencies'])[frame.label],frame.frequency_hz)
        result[name]={'manifest':frame,'names':metadata['channel_names'],'frequencies':metadata['frequencies'],
                      'eeg':x,'indices':np.arange(len(x)),'source':complete}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source-cache',type=Path,required=True)
    parser.add_argument('--additional',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--new-datasets',nargs='+',choices=['nakanishi2015','lee2019_ssvep','dong2023','kalunga2016'],default=['nakanishi2015','lee2019_ssvep'])
    parser.add_argument('--fallback-additional',type=Path)
    parser.add_argument('--keep-full-reve',action='store_true')
    args=parser.parse_args()
    if torch.cuda.device_count()!=1: raise RuntimeError('Exactly one selected GPU required')
    torch.set_num_threads(4); device=torch.device('cuda:0')
    cache=args.root/'cache'; cache.mkdir(parents=True,exist_ok=True)
    datasets=sources(args)
    projection=np.random.default_rng(20261013).normal(size=(512,32)).astype(np.float32)/np.sqrt(512)
    projection=projection.astype(np.float32); np.save(cache/'reve_projection.npy',projection)
    identity={'keep_full_reve':args.keep_full_reve,'datasets':{name:hashlib.sha256(json.dumps(data['source'],sort_keys=True).encode()).hexdigest()
                          for name,data in datasets.items()},'projection_seed':20261013,'views':VIEWS,
        'hf_revisions':{name:(Path(os.environ['HF_HUB_CACHE'])/f'models--brain-bzh--{name}/refs/main').read_text().strip()
                         for name in ['reve-base','reve-positions']},
        'code_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__),Path('src/cfeg/multidataset_calibration.py'),Path('src/cfeg/channel_evidence.py')]}}
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (cache/'identity.json').exists() and json.loads((cache/'identity.json').read_text())!=identity:
        raise ValueError('Feature inputs/code changed; use new root')
    save_json(cache/'identity.json',identity)
    if (cache/'complete.json').exists(): return
    prior=json.loads((cache/'wandb.json').read_text()) if (cache/'wandb.json').exists() else {}
    group=os.environ.get('CFEG_WANDB_GROUP',args.root.name)
    run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],
        mode='online',name=f'F0_{group}_REVE_features',group=group,
        config={'identity':identity,'backbone_frozen':True,'posterior_rule':'canonical8 if available; otherwise native posterior electrodes'},
        id=prior.get('id'),resume='must' if prior else None)
    save_json(cache/'wandb.json',{'id':run.id,'url':run.url})
    try:
        backbone=REVEBackbone({'hf_model':'brain-bzh/reve-base','hf_positions':'brain-bzh/reve-positions',
                               'local_files_only':True,'freeze':True}).to(device).eval()
        if backbone.d_model!=512: raise ValueError('Unexpected REVE embedding size')
        rp=torch.from_numpy(projection).to(device)
        for name,data in datasets.items():
            guard_new_storage()
            root=cache/name; root.mkdir(exist_ok=True)
            frame=data['manifest']; frame.subject_id=frame.subject_id.astype(str)
            n=len(frame); selected=posterior_indices(data['names']); c=len(selected); m=len(data['frequencies'])
            keep,positions,missing=backbone._resolve_positions(data['names']); positions=positions.to(device)
            if any(i not in keep for i in selected): raise ValueError(f'Missing posterior positions: {missing}')
            kept_selected=[keep.index(i) for i in selected]
            frame.to_csv(root/'manifest.csv',index=False)
            metadata={'dataset':name,'sfreq':200,'frequencies':data['frequencies'],
                      'posterior_channels':[data['names'][i] for i in selected],'shape':[n,c,400],
                      'source_signature':signature,'noise_seed':20261013+int(hashlib.sha256(name.encode()).hexdigest()[:6],16),
                      'after_noise_normalization':'per-window per-channel zscore and clip15, same deployment scale',
                      'channel_noise':'one posterior channel -5dB; others20dB; no channel removal'}
            save_json(root/'metadata.json',metadata)
            raw_path=root/'eeg_posterior.npy'
            if (root/'clean/complete.json').exists() and not raw_path.exists():
                raise ValueError('Completed clean features lack their raw posterior input')
            raw=np.lib.format.open_memmap(raw_path,mode='r+' if raw_path.exists() else 'w+',dtype='float32',shape=(n,c,400))
            scorer=AdaptiveFilterEvidence(data['frequencies']).to(device).eval()
            if max(data['frequencies'])*5>=100:
                from cfeg.decoder_diagnostics import ReferenceCCA
                harmonics=int(90//max(data['frequencies']))
                scorer.cca=ReferenceCCA(data['frequencies'],200,400,harmonics=harmonics).to(device)
                metadata['reference_harmonics']=harmonics
                save_json(root/'metadata.json',metadata)
            for view in VIEWS:
                out=root/view; out.mkdir(exist_ok=True)
                if (out/'complete.json').exists():
                    if json.loads((out/'complete.json').read_text())['signature']!=signature: raise ValueError('View identity changed')
                    continue
                offset=json.loads((out/'progress.json').read_text())['offset'] if (out/'progress.json').exists() else 0
                if not 0<=offset<=n: raise ValueError('Invalid cache progress')
                outputs={}
                fields=[('anchor',(m,)),('evidence',(c,m)),('features',(c,40)),('eeg',(c,400))]
                if args.keep_full_reve:fields.append(('reve_full',(c,512)))
                for field,shape in fields:
                    p=out/f'{field}.npy'
                    if offset and not p.exists(): raise ValueError('Progress exists without arrays')
                    outputs[field]=np.lib.format.open_memmap(p,mode='r+' if p.exists() else 'w+',dtype='float32',shape=(n,*shape))
                started=time.monotonic()
                for number,indices in enumerate(batches(np.arange(offset,n),args.batch_size)):
                    guard_new_storage()
                    clean=np.asarray(data['eeg'][data['indices'][indices]],np.float32)
                    if view=='clean': raw[indices]=clean[:,selected]; raw.flush()
                    x=torch.from_numpy(matched_noise(clean,indices,selected,view,metadata['noise_seed'])).to(device)
                    anchor,evidence=scorer(x[:,selected])
                    with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.float16):
                        encoded=backbone._forward_reve(x[:,keep],positions[None].expand(len(x),-1,-1))
                    tokens=extract_reve_tokens(encoded).float().reshape(len(x),len(keep),-1,512)
                    features=torch.cat([tokens[:,kept_selected].mean(2)@rp,local_quality(evidence)],dim=-1)
                    for field,value in [('anchor',anchor),('evidence',evidence),('features',features),('eeg',x[:,selected])]:
                        if not torch.isfinite(value).all(): raise ValueError(f'Nonfinite {name}/{view}/{field}')
                        outputs[field][indices]=value.cpu().numpy(); outputs[field].flush()
                    if args.keep_full_reve:
                        value=tokens[:,kept_selected].mean(2)
                        if not torch.isfinite(value).all():raise ValueError('Nonfinite full REVE features')
                        outputs['reve_full'][indices]=value.cpu().numpy();outputs['reve_full'].flush()
                    save_json(out/'progress.json',{'offset':int(indices[-1])+1})
                    if number%20==0:
                        progress={'stage':'features','dataset':name,'view':view,'trials':int(indices[-1])+1,'total':n,
                                  'elapsed_sec':time.monotonic()-started,'heartbeat_unix':time.time()}
                        save_json(args.root/'progress.json',progress); print(json.dumps(progress),flush=True)
                        run.log({f'features/{name}/{view}/trials':progress['trials']})
                save_json(out/'complete.json',{'signature':signature,'finished_unix':time.time()})
        save_json(cache/'complete.json',{'signature':signature,'datasets':list(datasets),'finished_unix':time.time()})
    except BaseException as exc:
        save_json(cache/'failure.json',{'error':repr(exc)}); run.finish(exit_code=1); raise
    else: run.finish()


if __name__=='__main__': main()
