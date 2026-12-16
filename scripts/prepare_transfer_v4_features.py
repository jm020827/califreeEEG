#!/usr/bin/env python3
"""Fresh matched-input caches; absent electrodes never enter REVE/CCA context."""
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
import torch
import wandb
from cfeg.models.backbones.reve import REVEBackbone, extract_reve_tokens
from cfeg.multidataset_calibration import AdaptiveFilterEvidence, local_quality, matched_noise, posterior_indices
from cfeg.storage_budget import guard_new_storage
from prepare_multidataset_features import sources, VIEWS
from run_decoder_diagnostics import save_json, batches


@torch.inference_mode()
def masked_batch(backbone, scorer, x, keep, positions, posterior, projection):
    """Batch by actual valid montage, preserving padded output electrode axes."""
    n, c = len(x), len(posterior)
    m = scorer.cca.reference_q.shape[0]
    valid=x.std(-1,unbiased=False)>=1e-12
    anchor=torch.zeros(n,m,device=x.device)
    evidence=torch.zeros(n,c,m,device=x.device)
    reve=torch.zeros(n,c,512,device=x.device)
    mask=valid[:,posterior]
    patterns,inverse=torch.unique(valid,dim=0,return_inverse=True)
    for group, pattern in enumerate(patterns):
        rows=torch.where(inverse==group)[0]
        spectral=[j for j,i in enumerate(posterior) if bool(pattern[i])]
        if spectral:
            value,individual=scorer(x[rows][:,[posterior[j] for j in spectral]])
            anchor[rows]=value
            for j,column in enumerate(spectral):evidence[rows,column]=individual[:,j]
        available=[j for j,i in enumerate(keep) if bool(pattern[i])]
        if not available:continue
        native=[keep[j] for j in available]
        with torch.amp.autocast('cuda',dtype=torch.float16,enabled=x.device.type=='cuda'):
            encoded=backbone._forward_reve(x[rows][:,native],positions[available][None].expand(len(rows),-1,-1))
        tokens=extract_reve_tokens(encoded).float().reshape(len(rows),len(native),-1,512).mean(2)
        for column,index in enumerate(posterior):
            if index in native:reve[rows,column]=tokens[:,native.index(index)]
    features=torch.cat([reve@projection,local_quality(evidence)],-1)
    features=features*mask[...,None]
    return {'anchor':anchor,'evidence':evidence,'features':features,'reve_full':reve,
            'eeg':x[:,posterior],'channel_valid':mask}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source-cache',type=Path,required=True)
    p.add_argument('--additional',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=64)
    args=p.parse_args()
    args.new_datasets=['nakanishi2015','lee2019_ssvep','dong2023','kalunga2016']
    args.fallback_additional=None
    if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one assigned GPU required')
    torch.set_num_threads(4)
    device=torch.device('cuda:0')
    cache=args.root/'cache';cache.mkdir(parents=True,exist_ok=True)
    data=sources(args)
    identity={'version':4,'datasets':{name:hashlib.sha256(json.dumps(d['source'],sort_keys=True).encode()).hexdigest() for name,d in data.items()},
              'hf_revisions':{name:(Path(os.environ['HF_HUB_CACHE'])/f'models--brain-bzh--{name}/refs/main').read_text().strip()
                              for name in ['reve-base','reve-positions']},
              'code':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
                      [__file__,'scripts/prepare_multidataset_features.py','src/cfeg/multidataset_calibration.py']},
              'mask_policy':'Exclude zero-variance channels from REVE context and FBCCA; retain explicit posterior validity mask',
              'views':VIEWS}
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (cache/'identity.json').exists() and json.loads((cache/'identity.json').read_text())!=identity:
        raise ValueError('Inputs or code changed; use a new cache root')
    save_json(cache/'identity.json',identity)
    if (cache/'complete.json').exists():return
    previous=json.loads((cache/'wandb.json').read_text()) if (cache/'wandb.json').exists() else {}
    run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],mode='online',
                   group=os.environ['CFEG_WANDB_GROUP'],name='F0_v4_Lee54_masked_REVE_features',config=identity,
                   id=previous.get('id'),resume='must' if previous else None)
    save_json(cache/'wandb.json',{'id':run.id,'url':run.url})
    try:
        backbone=REVEBackbone({'hf_model':'brain-bzh/reve-base','hf_positions':'brain-bzh/reve-positions',
                               'local_files_only':True,'freeze':True}).to(device).eval()
        backbone.requires_grad_(False)
        projection=np.random.default_rng(20261013).normal(size=(512,32)).astype(np.float32)/np.sqrt(512)
        rp=torch.as_tensor(projection.astype(np.float32),device=device)
        for name,d in data.items():
            guard_new_storage()
            folder=cache/name;folder.mkdir(exist_ok=True)
            frame=d['manifest'].copy();frame.subject_id=frame.subject_id.astype(str)
            frame.to_csv(folder/'manifest.csv',index=False)
            posterior=posterior_indices(d['names']);n=len(frame);c=len(posterior);m=len(d['frequencies'])
            keep,positions,missing=backbone._resolve_positions(d['names']);positions=positions.to(device)
            if any(i not in keep for i in posterior):raise ValueError(f'Missing posterior coordinates: {missing}')
            scorer=AdaptiveFilterEvidence(d['frequencies']).to(device).eval()
            if max(d['frequencies'])*5>=100:
                from cfeg.decoder_diagnostics import ReferenceCCA
                scorer.cca=ReferenceCCA(d['frequencies'],200,400,harmonics=int(90//max(d['frequencies']))).to(device)
            metadata={'dataset':name,'sfreq':200,'frequencies':d['frequencies'],
                      'posterior_channels':[d['names'][i] for i in posterior],'shape':[n,c,400],
                      'source_signature':signature,'noise_seed':20261013+int(hashlib.sha256(name.encode()).hexdigest()[:6],16),
                      'missing_channel_policy':identity['mask_policy'],'after_noise_normalization':'per-channel zscore clip15'}
            save_json(folder/'metadata.json',metadata)
            rawpath=folder/'eeg_posterior.npy'
            raw=np.lib.format.open_memmap(rawpath,mode='r+' if rawpath.exists() else 'w+',dtype='float32',shape=(n,c,400))
            for view in VIEWS:
                out=folder/view;out.mkdir(exist_ok=True)
                if (out/'complete.json').exists():continue
                offset=json.loads((out/'progress.json').read_text())['offset'] if (out/'progress.json').exists() else 0
                arrays={}
                for field,shape in [('anchor',(m,)),('evidence',(c,m)),('features',(c,40)),('reve_full',(c,512)),
                                    ('eeg',(c,400)),('channel_valid',(c,))]:
                    path=out/f'{field}.npy'
                    if offset and not path.exists():raise ValueError('Progress without array')
                    arrays[field]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',
                        dtype='bool' if field=='channel_valid' else 'float32',shape=(n,*shape))
                for batchno,indices in enumerate(batches(np.arange(offset,n),args.batch_size)):
                    clean=np.asarray(d['eeg'][d['indices'][indices]],np.float32)
                    if view=='clean':raw[indices]=clean[:,posterior];raw.flush()
                    x=torch.from_numpy(matched_noise(clean,indices,posterior,view,metadata['noise_seed'])).to(device)
                    values=masked_batch(backbone,scorer,x,keep,positions,posterior,rp)
                    for field,value in values.items():
                        if not torch.isfinite(value).all():raise ValueError(f'Nonfinite {name}/{view}/{field}')
                        arrays[field][indices]=value.cpu().numpy();arrays[field].flush()
                    save_json(out/'progress.json',{'offset':int(indices[-1])+1})
                    if batchno%10==0:
                        guard_new_storage()
                        status={'stage':'ssvep_features','dataset':name,'view':view,'completed':int(indices[-1])+1,'total':n,'time':time.time()}
                        save_json(args.root/'progress.json',status);print(json.dumps(status),flush=True)
                        run.log({f'features/{name}/{view}/trials':status['completed']})
                save_json(out/'complete.json',{'signature':signature})
        save_json(cache/'complete.json',{'signature':signature,'datasets':list(data),'time':time.time()})
    except BaseException as exc:
        save_json(cache/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
    else:run.finish()


if __name__=='__main__':main()
