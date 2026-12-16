#!/usr/bin/env python3
"""Finish real B0/B1 scientific evaluations while the requested GPU is busy.

Reuses immutable source-training checkpoints and the same held-out noise
definition as the GPU queue. Does not replace or modify the planned REVE views.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
from _bootstrap import add_src_to_path
add_src_to_path()
import numpy as np
import torch
import wandb
from cfeg.multidataset_calibration import AdaptiveFilterEvidence,subject_split
from cfeg.restart_study import noise_view,make_model
from prepare_restart_v5 import load_data,digest,save_json
from run_decoder_diagnostics import batches
from run_restart_v5 import evaluate,summarize,statistics


def pink(data,root):
    folder=root/'raw_pink_cpu';folder.mkdir(exist_ok=True)
    signature={'input_audit_sha256':digest(root/'input_audit.json'),
               'definition_code':digest('src/cfeg/restart_study.py'),
               'scorer_code':digest('src/cfeg/channel_evidence.py'),'device':'cpu'}
    if (folder/'identity.json').exists() and json.loads((folder/'identity.json').read_text())!=signature:
        raise ValueError('CPU held-out-noise definition changed')
    save_json(folder/'identity.json',signature)
    for name,d in data.items():
        output=folder/name;output.mkdir(exist_ok=True);n=len(d['labels'])
        if not (output/'complete.json').exists():
            scorer=AdaptiveFilterEvidence(d['metadata']['frequencies']).eval()
            state=output/'progress.json';offset=json.loads(state.read_text())['offset'] if state.exists() else 0
            arrays={key:np.lib.format.open_memmap(output/f'{key}.npy',
                    mode='r+' if (output/f'{key}.npy').exists() else 'w+',dtype='float32',shape=shape)
                    for key,shape in [('eeg',(n,8,400)),('anchor',(n,40))]}
            for part in batches(np.arange(offset,n),128):
                raw=noise_view(d['clean']['eeg'][part],part,seed=20261208+(0 if name=='wang' else 100000))
                with torch.inference_mode():anchor=scorer(torch.from_numpy(raw))[0].numpy()
                arrays['eeg'][part]=raw;arrays['anchor'][part]=anchor
                for array in arrays.values():array.flush()
                save_json(state,{'offset':int(part[-1])+1})
                if int(part[0])%1024==0:print('CPU heldout noise',name,int(part[-1])+1,n,flush=True)
            save_json(output/'complete.json',{'rows':n,'time':time.time()})
        d['pink5']={key:np.load(output/f'{key}.npy',mmap_mode='r') for key in ['eeg','anchor']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    args=p.parse_args();args.device='cpu';torch.set_num_threads(4)
    data=load_data(args.cache);pink(data,args.root)
    seed=42;splits={name:subject_split(d['subjects'],seed) for name,d in data.items()}
    stats=statistics(data,splits)
    for method in ['B0_raw_supervised','B1_raw_episodic']:
        directory=args.root/f'{method}_s{seed}'
        until=time.monotonic()+3600
        while not (directory/'training_complete.json').exists():
            if time.monotonic()>until:raise RuntimeError('Source-training wait expired')
            if (directory/'failure.json').exists():raise RuntimeError('Source training failed')
            time.sleep(5)
        with (directory/'optimizer.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            if (directory/'complete.json').exists():continue
            state=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
            model=make_model(method);model.load_state_dict(state['model'])
            link=json.loads((directory/'wandb.json').read_text())
            run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],
                dir=os.environ['WANDB_DIR'],mode='online',group=os.environ['CFEG_WANDB_GROUP'],
                name=f'V5_{method}_s{seed}',id=link['id'],resume='must')
            try:
                run.summary['execution/evaluation_device']='cpu'
                results,personal=evaluate(args,model,data,splits,stats,method,seed,directory,run,state['epoch'])
                save_json(directory/'complete.json',{'identity':state['identity'],'results':results,'personal':personal,
                    'wandb_url':run.url,'evaluation_device':'cpu','evaluator_code':digest(__file__)})
                run.summary['execution/scientific_test_complete']=True
            except BaseException as exc:
                save_json(directory/'evaluation_failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
            else:run.finish();summarize(args.root)
    save_json(args.root/'raw_cpu_finished.json',{'complete':True,'fits':2,'seed':42,'device':'cpu','time':time.time()})


if __name__=='__main__':main()
