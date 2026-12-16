#!/usr/bin/env python3
"""Predeclared, validation-selected candidate/harmonic adapter ablations."""
from __future__ import annotations
import argparse
import copy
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
from torch.nn import functional as F
import wandb
from cfeg.channel_evidence import standardize_scores
from cfeg.frequency_adapter import FrequencyAdapter,HarmonicFeatures,source_moments,optimistic_gate_bound
from cfeg.multidataset_calibration import LocalChannelAdapter,subject_split
from cfeg.storage_budget import guard_new_storage
from run_decoder_diagnostics import batches,save_json
from run_multidataset_calibration import load_cache,draw_subject_balanced,checkpoint,calibration_bundle

METHODS=['reve_candidate','spectral_candidate','legacy_gate','reve_reduced','reve_clean','reve_aug_only','reve_groupdro']
VIEWS=['clean','gaussian','channel']


def harmonic_cache(root,data,device):
    code=hashlib.sha256(Path('src/cfeg/frequency_adapter.py').read_bytes()).hexdigest()
    for name,d in data.items():
        guard_new_storage()
        path=root/'cache'/name
        extractor=HarmonicFeatures(d['metadata']['frequencies']).to(device)
        for view in VIEWS:
            folder=path/view;output=folder/'harmonics.npy';marker=folder/'harmonics_complete.json'
            identity={'code':code,'source':d['metadata']['source_signature'],'shape':[len(d['labels']),d[view]['eeg'].shape[1],len(d['metadata']['frequencies']),20]}
            if marker.exists():
                if json.loads(marker.read_text())!=identity:raise ValueError('Harmonic cache changed')
            else:
                array=np.lib.format.open_memmap(output,mode='w+',dtype='float32',shape=tuple(identity['shape']))
                for indices in batches(np.arange(len(d['labels'])),256):
                    x=torch.tensor(np.asarray(d[view]['eeg'][indices]),device=device)
                    values=extractor(x)
                    if not torch.isfinite(values).all():raise ValueError('Nonfinite harmonic features')
                    array[indices]=values.cpu().numpy()
                array.flush();save_json(marker,identity)
            d[view]['harmonics']=np.load(output,mmap_mode='r')
            d[view]['reve_full']=np.load(folder/'reve_full.npy',mmap_mode='r')
        print('HARMONICS READY',name,flush=True)


def statistics(data,splits,sources,directory):
    stats={}
    for field in ['harmonics','reve_full','features']:
        arrays=[data[name]['clean'][field][splits[name][0]] for name in sources]
        mean,std=source_moments(arrays);stats[field]=(mean,std)
        if field=='harmonics':
            # Binary validity is a mask, not a population-normalized feature.
            # An unseen invalid harmonic must not become an artificial1000-sigma cue.
            mean[3::4]=0.;std[3::4]=1.
    np.savez(directory/'source_training_statistics.npz',**{f'{k}_{n}':v for k,pair in stats.items() for n,v in zip(['mean','std'],pair)})
    return stats


def inputs(d,view,indices,stats,device,method):
    v=d[view]
    def tensor(field,normalize=False):
        a=np.array(v[field][indices],copy=True)
        if normalize:
            valid=np.repeat(a[...,3::4].copy(),4,axis=-1) if field=='harmonics' else None
            a=(a-stats[field][0])/stats[field][1]
            if valid is not None:a*=valid
        return torch.as_tensor(a,device=device,dtype=torch.float32)
    anchor=tensor('anchor');evidence=tensor('evidence')
    if method=='legacy_gate':return anchor,evidence,tensor('features',True)
    harmonic=tensor('harmonics',True)
    if method=='reve_reduced':
        reduced=tensor('features',True)[...,:32]
        reve=F.pad(reduced,(0,480))
    elif method=='spectral_candidate':
        reve=torch.zeros((len(indices),evidence.shape[1],512),device=device)
    else:reve=tensor('reve_full',True)
    return anchor,evidence,harmonic,reve


@torch.no_grad()
def predict(model,d,view,indices,stats,device,method):
    model.eval()
    return np.concatenate([model(*inputs(d,view,i,stats,device,method)).cpu().numpy() for i in batches(indices,256)])


def validation(model,data,splits,stats,device,method):
    rows=[]
    for name in ['wang','beta']:
        for view in VIEWS:
            d=data[name];idx=splits[name][1]
            logits=predict(model,d,view,idx,stats,device,method)
            rows.append({'dataset':name,'view':view,'accuracy':float(np.mean(logits.argmax(1)==d['labels'][idx])),
                'ce':float(F.cross_entropy(torch.tensor(logits),torch.tensor(d['labels'][idx])))})
    return float(np.mean([r['accuracy'] for r in rows])),float(np.mean([r['ce'] for r in rows]))


def fit(args,model,data,splits,sources,stats,directory,method,seed,run,identity):
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    latest=directory/'latest.pt';best_path=directory/'best.pt'
    risk=np.zeros(len(sources),np.float64);history=[];first=1;stale=0
    if latest.exists():
        state=torch.load(latest,map_location=device_of(model),weights_only=True)
        if state['identity']!=identity:raise ValueError('Resume identity changed')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        first=state['epoch']+1;history=state['history'];best=state['best'];best_ce=state['best_ce'];stale=state['stale']
        risk=np.asarray(state['risk'])
    else:
        best,best_ce=validation(model,data,splits,stats,args.device,method)
        checkpoint(best_path,{'model':model.state_dict(),'epoch':0,'val_accuracy':best,'val_ce':best_ce,'identity':identity})
    for epoch in range(first,args.epochs+1):
        guard_new_storage()
        if stale>=args.patience:break
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
        order=np.resize(np.arange(len(sources)),args.steps_per_epoch);rng.shuffle(order)
        total=0.;delta=0.;gradient=0.;updates=0;model.train()
        for source in order:
            name=sources[source];d=data[name];idx=draw_subject_balanced(d,splits[name][0],rng,args.batch_size)
            y=torch.as_tensor(d['labels'][idx],device=args.device)
            # Draw even in the clean-only arm so all methods see identical clean batches.
            view=VIEWS[int(rng.integers(1,3))]
            optimizer.zero_grad(set_to_none=True)
            clean=model(*inputs(d,'clean',idx,stats,args.device,method))
            ce=F.cross_entropy(clean,y)/np.log(clean.shape[1])
            if method!='reve_clean':
                noisy=model(*inputs(d,view,idx,stats,args.device,method))
                ce=.5*(ce+F.cross_entropy(noisy,y)/np.log(clean.shape[1]))
                consistency=F.kl_div(F.log_softmax(noisy,1),F.softmax(clean.detach(),1),reduction='batchmean')
                loss=ce+(.0 if method=='reve_aug_only' else .05)*consistency
            else:loss=ce
            risk[source]=.9*risk[source]+.1*float(ce.detach())
            if method=='reve_groupdro':
                weights=np.exp((risk-risk.max())/.2);weights/=weights.sum()
                loss=loss*float(len(sources)*weights[source])
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
            optimizer.step();updates+=1;total+=float(loss.detach());gradient+=float(norm)
            delta+=float((clean-standardize_scores(torch.as_tensor(np.asarray(d['clean']['anchor'][idx]),device=args.device))).abs().mean().detach())
        accuracy,ce=validation(model,data,splits,stats,args.device,method)
        row={'epoch':epoch,'train/loss':total/updates,'train/gradient_norm':gradient/updates,
            'train/mean_logit_change_from_fbcca':delta/updates,'val/accuracy':accuracy,'val/ce':ce}
        history.append(row);run.log(row)
        better=accuracy>best+1e-9 or (abs(accuracy-best)<1e-9 and ce<best_ce)
        if better:
            best,best_ce,stale=accuracy,ce,0
            checkpoint(best_path,{'model':model.state_dict(),'epoch':epoch,'val_accuracy':best,'val_ce':best_ce,'identity':identity})
        else:stale+=1
        checkpoint(latest,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
            'history':history,'best':best,'best_ce':best_ce,'stale':stale,'risk':risk.tolist(),'identity':identity})
        pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
        save_json(args.root/'progress.json',{'stage':'optimizer_training','run':directory.name,**row,'time':time.time()})
        if epoch==1 or epoch%5==0:print(directory.name,json.dumps(row),flush=True)
    chosen=torch.load(best_path,map_location=args.device,weights_only=True);model.load_state_dict(chosen['model'])
    run.summary.update({'best_epoch':chosen['epoch'],'best_val_accuracy':chosen['val_accuracy'],
        'epochs_completed':len(history),'optimizer_steps':len(history)*args.steps_per_epoch})
    return chosen


def device_of(model):return next(model.parameters()).device


def calibration(model,data,splits,stats,method,seed,device,directory,run):
    """Fixed query; source-validation selects template mixing, not test subjects."""
    choices=[0.,.25,.5,1.];rows=[];assignments=[]
    for part,names in [('val',['wang','beta']),('test',list(data))]:
        current=[]
        for name in names:
            d=data[name];indices=splits[name][1 if part=='val' else 2]
            for subject in np.unique(d['subjects'][indices]):
                for view in VIEWS:
                    bundle=calibration_bundle(name,d,subject,indices,view,seed,device)
                    q=bundle['query'];y=d['labels'][q]
                    learned=torch.tensor(predict(model,d,view,q,stats,device,method),device=device)
                    anchor=standardize_scores(torch.tensor(np.asarray(d[view]['anchor'][q]),device=device))
                    if view=='clean':
                        for i in q:assignments.append({'dataset':name,'sample_id':d['manifest'].iloc[i].sample_id,'role':part+'_query'})
                        for k,chosen in enumerate(bundle['support'],1):
                            for i in chosen:assignments.append({'dataset':name,'sample_id':d['manifest'].iloc[i].sample_id,'role':part+f'_support{k}'})
                    for k in [0,1,2]:
                        template=standardize_scores(torch.tensor(bundle['template'][k],device=device)) if k else torch.zeros_like(anchor)
                        weights=([0.] if k==0 else choices) if part=='val' else ([0.] if k==0 else sorted({selected[k]['model'],selected[k]['reference']}))
                        for weight in weights:
                            lp=(learned+weight*template).argmax(1).cpu().numpy()
                            rp=(anchor+weight*template).argmax(1).cpu().numpy()
                            current.append({'dataset':name,'subject':subject,'condition':view,'k':k,'lambda':weight,
                                'accuracy':float(np.mean(lp==y)),'reference_accuracy':float(np.mean(rp==y)),
                                'fbcca_accuracy':float(np.mean(anchor.argmax(1).cpu().numpy()==y)),
                                'support_trials':k*len(d['metadata']['frequencies']),'query_trials':len(q)})
        frame=pd.DataFrame(current)
        if part=='val':
            selected={k:{'model':float(frame[frame.k.eq(k)].groupby('lambda').accuracy.mean().idxmax()),
                'reference':float(frame[frame.k.eq(k)].groupby('lambda').reference_accuracy.mean().idxmax())} for k in [1,2]}
            save_json(directory/'calibration_selection.json',{'source_validation_only':True,'weights':selected,
                'personal_adapter_gradient_steps':0,'method':'empirical support-template CCA score fusion'})
            frame.to_csv(directory/'calibration_validation.csv',index=False)
        else:
            result=[]
            for key,group in frame.groupby(['dataset','subject','condition','k']):
                k=int(key[-1]);mw=0. if k==0 else selected[k]['model'];rw=0. if k==0 else selected[k]['reference']
                modelrow=group[group['lambda'].eq(mw)].iloc[0].to_dict()
                modelrow.update(reference_accuracy=float(group[group['lambda'].eq(rw)].reference_accuracy.iloc[0]),
                    reference_lambda=rw,model_lambda=mw)
                result.append(modelrow)
            result=pd.DataFrame(result);result.to_csv(directory/'calibration_test.csv',index=False)
            rows=result.groupby(['dataset','condition','k'],as_index=False).agg(accuracy=('accuracy','mean'),
                reference_accuracy=('reference_accuracy','mean'),fbcca_accuracy=('fbcca_accuracy','mean'),
                support_trials=('support_trials','first'),model_lambda=('model_lambda','first'),reference_lambda=('reference_lambda','first')).to_dict('records')
            for row in rows:run.summary[f"calibration/{row['dataset']}/{row['condition']}/k{row['k']}"]=row['accuracy']
    assignment=pd.DataFrame(assignments)
    if assignment.sample_id.duplicated().any():raise ValueError('Calibration query/support overlap')
    assignment.to_csv(directory/'calibration_assignments.csv',index=False)
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,123,456])
    parser.add_argument('--protocols',nargs='+',choices=['wb','multi'],default=['multi','wb'])
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    parser.add_argument('--epochs',type=int,default=40);parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--steps-per-epoch',type=int,default=32);parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--device',default='cuda:0');args=parser.parse_args()
    if min(args.epochs,args.patience,args.steps_per_epoch,args.batch_size)<1:raise ValueError('Positive limits required')
    if torch.cuda.device_count()!=1:raise RuntimeError('One selected GPU required')
    torch.set_num_threads(4);data,signature=load_cache(args.root);harmonic_cache(args.root,data,args.device)
    identity={'source_signature':signature,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'held_out_dataset':'kalunga2016: no fitting, statistics, checkpoint or template-lambda selection',
        'backbone':'official pretrained REVE frozen; no SPERA scratch/random fallback',
        'validation':'Wang+BETA validation subjects only; allmethods same splits, no test-based selection',
        'sources':{n:{'subjects':len(np.unique(d['subjects'])),'trials':len(d['labels'])} for n,d in data.items()},
        'code_hashes':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [__file__,'src/cfeg/frequency_adapter.py','src/cfeg/multidataset_calibration.py']}}
    marker=args.root/'study_v3.json'
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError('Study identity changed')
    save_json(marker,identity);results=[];calibrations=[]
    for seed in args.seeds:
        splits={n:subject_split(d['subjects'],seed) for n,d in data.items()}
        if 'kalunga2016' in data:
            splits['kalunga2016']=[np.array([],int),np.array([],int),np.arange(len(data['kalunga2016']['labels']))]
        for protocol in args.protocols:
            sources=['wang','beta'] if protocol=='wb' else [n for n in data if n!='kalunga2016']
            stats_dir=args.root/f'stats_{protocol}_s{seed}';stats_dir.mkdir(exist_ok=True)
            stats=statistics(data,splits,sources,stats_dir)
            for method in args.methods:
                name=f'{protocol}_{method}_s{seed}';directory=args.root/name;directory.mkdir(exist_ok=True)
                complete=directory/'complete.json'
                if complete.exists():
                    old=json.loads(complete.read_text());results+=old['results'];calibrations+=old['calibration'];continue
                torch.manual_seed(seed);np.random.seed(seed)
                model=(LocalChannelAdapter() if method=='legacy_gate' else FrequencyAdapter(method!='spectral_candidate')).to(args.device)
                config={**identity,'seed':seed,'protocol':protocol,'method':method,'training_datasets':sources,
                    'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                    'personal_calibration':'template fusion0/1/2 examples per class, fixed query; no personal gradient steps'}
                previous=json.loads((directory/'wandb.json').read_text()) if (directory/'wandb.json').exists() else {}
                run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],mode='online',
                    group=os.environ.get('CFEG_WANDB_GROUP',args.root.name),name=f'20261021_{args.root.parent.name}_{args.root.name}_{name}',config=config,
                    tags=['calibration-free','candidate-conditioned','REVE-frozen',method,protocol],id=previous.get('id'),resume='must' if previous else None)
                save_json(directory/'wandb.json',{'id':run.id,'url':run.url,'name':run.name})
                assignment=[]
                for n,d in data.items():
                    frame=d['manifest'][['sample_id','subject_id','label']].copy();frame['dataset']=n;frame['split']='unused'
                    for part,idx in zip(['train','val','test'],splits[n]):
                        if part=='train' and n not in sources:continue
                        if part=='val' and n not in ['wang','beta']:continue
                        frame.loc[idx,'split']=part
                    assignment.append(frame)
                pd.concat(assignment).to_csv(directory/'split.csv',index=False)
                try:
                    chosen=fit(args,model,data,splits,sources,stats,directory,method,seed,run,config)
                    current=[]
                    for n,d in data.items():
                        for view in VIEWS:
                            idx=splits[n][2];scores=predict(model,d,view,idx,stats,args.device,method)
                            frame=d['manifest'].iloc[idx][['sample_id','subject_id','label']].copy()
                            frame['prediction']=scores.argmax(1)
                            frame['predicted_frequency_hz']=[d['metadata']['frequencies'][i] for i in frame.prediction]
                            frame['target_frequency_hz']=[d['metadata']['frequencies'][i] for i in frame.label]
                            frame['correct']=frame.prediction.eq(frame.label);frame.to_csv(directory/f'predictions_{n}_{view}.csv',index=False)
                            row={'seed':seed,'protocol':protocol,'method':method,'dataset':n,'condition':view,
                                'accuracy':float(frame.groupby('subject_id').correct.mean().mean()),
                                'fbcca_accuracy':float(np.mean(d[view]['anchor'][idx].argmax(1)==d['labels'][idx])),
                                'subjects':frame.subject_id.nunique(),'trials':len(frame),'best_epoch':chosen['epoch']}
                            current.append(row);run.summary[f'test/{n}/{view}/accuracy']=row['accuracy']
                    curves=calibration(model,data,splits,stats,method,seed,args.device,directory,run)
                    curves=[{'seed':seed,'protocol':protocol,'method':method,**r} for r in curves]
                    save_json(complete,{'results':current,'calibration':curves,'wandb_url':run.url,'time':time.time()})
                    results+=current;calibrations+=curves
                    pd.DataFrame(results).to_csv(args.root/'summary.csv',index=False)
                    pd.DataFrame(calibrations).to_csv(args.root/'calibration_summary.csv',index=False)
                except BaseException as exc:
                    save_json(directory/'failure.json',{'error':repr(exc),'time':time.time()});run.finish(exit_code=1);raise
                else:run.finish()
    save_json(args.root/'finished.json',{'fits':len(args.seeds)*len(args.protocols)*len(args.methods),'time':time.time()})
    save_json(args.root/'progress.json',{'stage':'finished','time':time.time()})


if __name__=='__main__':main()
