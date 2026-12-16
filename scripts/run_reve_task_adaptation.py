#!/usr/bin/env python3
"""Separate MI/arithmetic tasks: frozen REVE, matched adapters and label budgets."""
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
from torch import nn
from torch.nn import functional as F
import wandb
from cfeg.multidataset_calibration import matched_noise
from cfeg.personal_adaptation import fixed_partition, accuracy, supervised_curve, select_steps
from cfeg.storage_budget import guard_new_storage
from run_spera_benchmark import load_corpus, FrozenREVE, sha256_file, save_checkpoint
from run_decoder_diagnostics import save_json,batches

METHODS=['linear_clean','adapter_clean','adapter_noise']
VIEWS=['clean','gaussian','channel']


class FeatureClassifier(nn.Module):
    """An external residual adapter, not LoRA or backbone fine-tuning."""
    def __init__(self,n_classes,use_adapter=True,dimension=512):
        super().__init__()
        self.head=nn.Linear(dimension,n_classes)  # Same seeded head in all arms.
        self.adapter=nn.Sequential(nn.Linear(dimension,64),nn.GELU(),nn.Linear(64,dimension))
        nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)
        self.use_adapter=use_adapter
        if not use_adapter:self.adapter.requires_grad_(False)

    def forward(self,x):
        return self.head(x+self.adapter(x) if self.use_adapter else x)


def extract(args,name,root,arrays,metadata,data_identity):
    cache=args.root/'features'/name;cache.mkdir(parents=True,exist_ok=True)
    completion=json.loads((root/'complete.json').read_text())
    for filename,expected in completion['sha256'].items():
        if sha256_file(root/filename)!=expected:raise ValueError(f'Processed source checksum mismatch: {root/filename}')
    identity={'data':data_identity,'code':sha256_file(Path(__file__)),
              'hf_revisions':{repo:(Path(os.environ['HF_HUB_CACHE'])/f'models--brain-bzh--{repo}/refs/main').read_text().strip()
                              for repo in ['reve-base','reve-positions']},
              'views':VIEWS,'noise_seed':731927+int(hashlib.sha256(name.encode()).hexdigest()[:6],16)}
    if (cache/'identity.json').exists() and json.loads((cache/'identity.json').read_text())!=identity:raise ValueError('Feature identity changed')
    save_json(cache/'identity.json',identity)
    if not (cache/'complete.json').exists():
        previous=json.loads((cache/'wandb.json').read_text()) if (cache/'wandb.json').exists() else {}
        run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],mode='online',
                       name=f'M0_v4_{name}_frozen_REVE_features',group=os.environ['CFEG_WANDB_GROUP'],config=identity,
                       id=previous.get('id'),resume='must' if previous else None)
        save_json(cache/'wandb.json',{'id':run.id,'url':run.url})
        try:
            extractor=FrozenREVE(metadata['channel_names'],os.environ['HF_HUB_CACHE']).to(args.device).eval()
            if extractor.d_model!=512:raise ValueError('Expected REVE512-dimensional features')
            n=len(arrays['labels']);channels=arrays['eeg'].shape[1]
            for view in VIEWS:
                path=cache/f'{view}.npy';statepath=cache/f'{view}.json'
                state=json.loads(statepath.read_text()) if statepath.exists() else {'offset':0}
                offset=state['offset']
                if not 0<=offset<=n or (offset and not path.exists()):raise ValueError('Invalid feature progress')
                output=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',shape=(n,512))
                with torch.inference_mode():
                    for batchno,idx in enumerate(batches(np.arange(offset,n),args.feature_batch_size)):
                        x=matched_noise(arrays['eeg'][idx],idx,list(range(channels)),view,identity['noise_seed'])
                        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                            result=extractor(torch.from_numpy(x).to(args.device)).float()
                        if not torch.isfinite(result).all():raise ValueError('Nonfinite task features')
                        output[idx]=result.cpu().numpy();output.flush()
                        save_json(statepath,{'offset':int(idx[-1])+1})
                        if batchno%10==0:
                            guard_new_storage()
                            status={'stage':'task_features','dataset':name,'condition':view,'completed':int(idx[-1])+1,'total':n,'time':time.time()}
                            save_json(args.root/'progress.json',status);print(json.dumps(status),flush=True)
                            run.log({f'features/{view}/trials':int(idx[-1])+1})
                save_json(statepath,{'offset':n,'complete':True})
            save_json(cache/'complete.json',{'identity':identity,'time':time.time()})
        except BaseException as exc:
            save_json(cache/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
        else:run.finish()
        del extractor;torch.cuda.empty_cache()
    return {view:np.load(cache/f'{view}.npy',mmap_mode='r') for view in VIEWS},identity


def input_tensor(features,view,idx,stats,device):
    values=(np.asarray(features[view][idx])-stats[0])/stats[1]
    return torch.as_tensor(values,device=device,dtype=torch.float32)


@torch.no_grad()
def predict(model,features,view,idx,stats,device):
    model.eval()
    return np.concatenate([model(input_tensor(features,view,part,stats,device)).cpu().numpy() for part in batches(idx,1024)])


def fit(args,model,features,arrays,split,stats,directory,method,seed,run,identity):
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
    latest=directory/'latest.pt';bestpath=directory/'best.pt';history=[];first=1;stale=0;best=-1.
    if latest.exists():
        saved=torch.load(latest,map_location=args.device,weights_only=True)
        if saved['identity']!=identity:raise ValueError('Task checkpoint identity changed')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history=saved['history'];first=saved['epoch']+1;stale=saved['stale'];best=saved['best']
    for epoch in range(first,args.epochs+1):
        if stale>=args.patience:break
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]));total=0.;model.train()
        for _ in range(args.steps_per_epoch):
            idx=rng.choice(split[0],args.batch_size,replace=True);view=VIEWS[int(rng.integers(1,3))]
            y=torch.tensor(np.asarray(arrays['labels'][idx]),device=args.device)
            optimizer.zero_grad(set_to_none=True);clean=model(input_tensor(features,'clean',idx,stats,args.device))
            loss=F.cross_entropy(clean,y)
            if method=='adapter_noise':
                noisy=model(input_tensor(features,view,idx,stats,args.device))
                loss=.5*(loss+F.cross_entropy(noisy,y))+.05*F.kl_div(F.log_softmax(noisy,1),F.softmax(clean.detach(),1),reduction='batchmean')
            if not torch.isfinite(loss):raise ValueError('Nonfinite task training loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite task gradient')
            optimizer.step();total+=float(loss.detach())
        val=np.mean([accuracy(arrays['labels'][split[1]],predict(model,features,view,split[1],stats,args.device))['balanced_accuracy'] for view in VIEWS])
        if val>best+1e-9:
            best=float(val);stale=0
            save_checkpoint(bestpath,{'identity':identity,'model':model.state_dict(),'epoch':epoch})
        else:stale+=1
        row={'epoch':epoch,'train/loss':total/args.steps_per_epoch,'validation/balanced_accuracy':float(val)}
        history.append(row);run.log(row);pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
        save_checkpoint(latest,{'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                               'epoch':epoch,'history':history,'best':best,'stale':stale})
        save_json(args.root/'progress.json',{'stage':'task_optimizer','run':directory.name,**row,'time':time.time()})
        if epoch==1 or epoch%5==0:print(directory.name,json.dumps(row),flush=True)
    chosen=torch.load(bestpath,map_location=args.device,weights_only=True);model.load_state_dict(chosen['model'])
    run.summary.update({'best_epoch':chosen['epoch'],'epochs_completed':len(history),
                        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)})
    return chosen['epoch']


def person_partition(name,manifest,arrays,indices,subject,seed):
    idx=indices[arrays['subjects'][indices]==subject]
    labels=np.asarray(arrays['labels'][idx]);sessions=np.ones(len(idx),int)
    if 'session_id' in manifest and name=='bnci2014_001':
        sessions=pd.factorize(manifest.iloc[idx].session_id,sort=True)[0]
    if len(np.unique(labels))!=len(np.unique(arrays['labels'])):raise ValueError('Personal subject missing a class')
    local_seed=seed+int(hashlib.sha256(f'{name}:{subject}'.encode()).hexdigest()[:6],16)
    support,query=fixed_partition(labels,sessions,local_seed,temporal=name=='mental_arithmetic',
        onsets=manifest.iloc[idx].onset_seconds.to_numpy() if name=='mental_arithmetic' else None)
    return idx[support],idx[query]


def personal_rows(model,name,features,arrays,manifest,indices,stats,seed,device,part,steps=None):
    rows=[];assignments=[];excluded=[]
    for subject in np.unique(arrays['subjects'][indices]):
        try:support,query=person_partition(name,manifest,arrays,indices,subject,seed)
        except ValueError as exc:
            excluded.append({'dataset':name,'subject':int(subject),'reason':str(exc),'criterion':'budget feasibility, not performance'})
            continue
        for view in VIEWS:
            scores=predict(model,features,view,query,stats,device)
            common={'dataset':name,'subject':int(subject),'part':part,'condition':view,'query_trials':len(query)}
            rows.append({**common,'k':0,'steps':0,'support_trials':0,**accuracy(arrays['labels'][query],scores)})
            for k in [1,2]:
                planned=[0,5,20] if steps is None else [steps[k]]
                curve=supervised_curve(model,
                    lambda adapted,idx:adapted(input_tensor(features,view,idx,stats,device)),
                    lambda adapted,idx:predict(adapted,features,view,idx,stats,device),
                    arrays['labels'],support[:k].ravel(),query,planned)
                for step,value in curve.items():rows.append({**common,'k':k,'steps':step,'support_trials':support[:k].size,**accuracy(arrays['labels'][query],value)})
        for i in query:assignments.append({'sample_id':manifest.iloc[i].sample_id,'role':part+'_query'})
        for k,chosen in enumerate(support,1):
            for i in chosen:assignments.append({'sample_id':manifest.iloc[i].sample_id,'role':part+f'_support{k}'})
    if not rows:raise ValueError('No feasible personal calibration subjects')
    return pd.DataFrame(rows),pd.DataFrame(assignments),excluded


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--bnci',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=['physionet_mi','bnci2014_001','mental_arithmetic'],default=['physionet_mi','bnci2014_001','mental_arithmetic'])
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS);p.add_argument('--seeds',type=int,nargs='+',default=[42,123,456])
    p.add_argument('--feature-batch-size',type=int,default=64);p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--patience',type=int,default=10);p.add_argument('--steps-per-epoch',type=int,default=32)
    p.add_argument('--batch-size',type=int,default=128);p.add_argument('--device',default='cuda:0');args=p.parse_args()
    if min(args.feature_batch_size,args.epochs,args.patience,args.steps_per_epoch,args.batch_size)<1:raise ValueError('Positive limits required')
    if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one assigned GPU required')
    torch.set_num_threads(4);args.root.mkdir(parents=True,exist_ok=True);all_results=[];all_personal=[]
    for name in args.datasets:
        root=args.bnci if name=='bnci2014_001' else args.corpus/'processed'/name
        arrays,metadata,manifest,split,data_identity=load_corpus(root)
        features,feature_identity=extract(args,name,root,arrays,metadata,data_identity)
        training_features=np.asarray(features['clean'][split[0]])
        stats=(training_features.mean(0),training_features.std(0).clip(1e-4))
        for seed in args.seeds:
            for method in args.methods:
                directory=args.root/f'{name}_{method}_s{seed}';directory.mkdir(exist_ok=True)
                if (directory/'complete.json').exists():
                    old=json.loads((directory/'complete.json').read_text());all_results+=old['results'];all_personal+=old['personal'];continue
                torch.manual_seed(seed);np.random.seed(seed)
                model=FeatureClassifier(len(np.unique(arrays['labels'])),method!='linear_clean').to(args.device)
                identity={'features':feature_identity,'method':method,'seed':seed,
                          'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                          'personal_code':sha256_file(Path('src/cfeg/personal_adaptation.py')),
                          'backbone_frozen':True,'new_subject_splits':False}
                previous=json.loads((directory/'wandb.json').read_text()) if (directory/'wandb.json').exists() else {}
                run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],mode='online',
                               name=f'M4_{directory.name}',group=os.environ['CFEG_WANDB_GROUP'],config=identity,
                               id=previous.get('id'),resume='must' if previous else None)
                save_json(directory/'wandb.json',{'id':run.id,'url':run.url})
                manifest.to_csv(directory/'split.csv',index=False);np.savez(directory/'training_feature_statistics.npz',mean=stats[0],std=stats[1])
                try:
                    epoch=fit(args,model,features,arrays,split,stats,directory,method,seed,run,identity)
                    current=[]
                    for view in VIEWS:
                        idx=split[2];logits=predict(model,features,view,idx,stats,args.device)
                        row={'dataset':name,'method':method,'seed':seed,'condition':view,'best_epoch':epoch,
                             'trials':len(idx),'subjects':len(np.unique(arrays['subjects'][idx])),**accuracy(arrays['labels'][idx],logits)}
                        frame=manifest.iloc[idx].copy();frame['prediction']=logits.argmax(1);frame['correct']=frame.prediction.eq(frame.label)
                        row['subject_mean_accuracy']=float(frame.groupby('subject_id').correct.mean().mean())
                        frame.to_csv(directory/f'predictions_{view}.csv',index=False);current.append(row)
                        run.summary[f'test/{view}/balanced_accuracy']=row['balanced_accuracy']
                    val,va,ve=personal_rows(model,name,features,arrays,manifest,split[1],stats,seed,args.device,'validation')
                    selected=select_steps(val[val.k.gt(0)])
                    test,ta,te=personal_rows(model,name,features,arrays,manifest,split[2],stats,seed,args.device,'test',selected)
                    save_json(directory/'personal_selection.json',{'source_validation_only':True,'steps':selected,'excluded':ve+te,
                              'personal_partition':'BNCI session1->2; arithmetic early->later temporal gap; PhysioNet disjoint within-recording cohort'})
                    val.to_csv(directory/'personal_validation.csv',index=False);test.to_csv(directory/'personal_test.csv',index=False)
                    assignments=pd.concat([va,ta],ignore_index=True)
                    if assignments.sample_id.duplicated().any():raise ValueError('Personal support/query overlap')
                    assignments.to_csv(directory/'personal_assignments.csv',index=False)
                    curves=test.groupby(['dataset','condition','k','steps','support_trials']).agg(
                        accuracy=('accuracy','mean'),balanced_accuracy=('balanced_accuracy','mean'),subjects=('subject','nunique')).reset_index()
                    personal=[{'method':method,'seed':seed,**r} for r in curves.to_dict('records')]
                    for row in personal:run.summary[f"personal/{row['condition']}/k{row['k']}/balanced_accuracy"]=row['balanced_accuracy']
                    save_json(directory/'complete.json',{'results':current,'personal':personal,'wandb_url':run.url})
                    all_results+=current;all_personal+=personal
                    pd.DataFrame(all_results).to_csv(args.root/'summary.csv',index=False)
                    pd.DataFrame(all_personal).to_csv(args.root/'personal_summary.csv',index=False)
                except BaseException as exc:
                    save_json(directory/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
                else:run.finish()
    save_json(args.root/'finished.json',{'fits':len(args.datasets)*len(args.seeds)*len(args.methods),'time':time.time()})


if __name__=='__main__':main()
