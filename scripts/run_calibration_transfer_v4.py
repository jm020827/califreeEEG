#!/usr/bin/env python3
"""Paired Lee source expansion and genuine personal candidate-adapter updates."""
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
from torch.nn import functional as F
import wandb
from cfeg.frequency_adapter import FrequencyAdapter, source_moments
from cfeg.multidataset_calibration import subject_split
from cfeg.channel_evidence import standardize_scores
from cfeg.personal_adaptation import accuracy, supervised_curve, select_steps
from cfeg.storage_budget import guard_new_storage
from run_decoder_diagnostics import save_json, batches
from run_multidataset_calibration import load_cache, draw_subject_balanced, checkpoint, calibration_bundle, REFERENCE
from run_frequency_transfer import harmonic_cache

VIEWS=['clean','gaussian','channel']
METHODS=['reve_candidate','spectral_candidate','reve_clean']


def paired_splits(data,seed,arm):
    splits={name:subject_split(d['subjects'],seed) for name,d in data.items()}
    if 'kalunga2016' in data:
        splits['kalunga2016']=[np.array([],int),np.array([],int),np.arange(len(data['kalunga2016']['labels']))]
    if arm=='lee6':
        d=data['lee2019_ssvep'];training=splits['lee2019_ssvep'][0]
        people=np.unique(d['subjects'][training])
        if len(people)<6:raise ValueError('Need six Lee source-training users')
        chosen=np.random.default_rng(np.random.SeedSequence([seed,20261027])).choice(people,6,replace=False)
        splits['lee2019_ssvep'][0]=training[np.isin(d['subjects'][training],chosen)]
    elif arm!='lee_all':raise ValueError('Unknown data arm')
    return splits


def statistics(data,splits,sources,directory):
    result={}
    for field in ['harmonics','reve_full']:
        arrays=[]
        for name in sources:
            d=data[name];idx=splits[name][0];values=np.asarray(d['clean'][field][idx])
            arrays.append(values[np.asarray(d['clean']['channel_valid'][idx])])
        mean,std=source_moments(arrays)
        if field=='harmonics':mean[3::4]=0.;std[3::4]=1.
        result[field]=(mean,std)
    np.savez(directory/'source_statistics.npz',**{f'{field}_{name}':value for field,pair in result.items() for name,value in zip(['mean','std'],pair)})
    return result


def inputs(d,view,idx,stats,device,method):
    v=d[view]
    def tensor(field):return torch.as_tensor(np.array(v[field][idx],copy=True),device=device)
    harmonic=tensor('harmonics').float()
    valid_harmonics=harmonic[...,3::4].repeat_interleave(4,-1)
    harmonic=(harmonic-torch.as_tensor(stats['harmonics'][0],device=device))/torch.as_tensor(stats['harmonics'][1],device=device)
    harmonic*=valid_harmonics
    reve=tensor('reve_full').float()
    reve=(reve-torch.as_tensor(stats['reve_full'][0],device=device))/torch.as_tensor(stats['reve_full'][1],device=device)
    if method=='spectral_candidate':reve.zero_()
    valid=tensor('channel_valid').bool()
    harmonic*=valid[:,:,None,None];reve*=valid[:,:,None]
    return tensor('anchor').float(),tensor('evidence').float(),harmonic,reve,valid


@torch.no_grad()
def predict(model,d,view,idx,stats,device,method):
    model.eval()
    return np.concatenate([model(*inputs(d,view,i,stats,device,method)).cpu().numpy() for i in batches(idx,256)])


def validation(model,data,splits,stats,device,method):
    rows=[]
    for name in ['wang','beta']:
        for view in VIEWS:
            d=data[name];idx=splits[name][1]
            logits=predict(model,d,view,idx,stats,device,method)
            rows.append((accuracy(d['labels'][idx],logits)['accuracy'],
                         float(F.cross_entropy(torch.tensor(logits),torch.tensor(d['labels'][idx])))))
    return np.mean([r[0] for r in rows]),np.mean([r[1] for r in rows])


def fit(args,model,data,splits,sources,stats,directory,method,seed,run,identity):
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    latest=directory/'latest.pt';best_path=directory/'best.pt';history=[];first=1;stale=0
    if latest.exists():
        saved=torch.load(latest,map_location=args.device,weights_only=True)
        if saved['identity']!=identity:raise ValueError('Resume identity changed')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        first=saved['epoch']+1;history=saved['history'];stale=saved['stale'];best=saved['best'];best_ce=saved['best_ce']
    else:
        best,best_ce=validation(model,data,splits,stats,args.device,method)
        checkpoint(best_path,{'model':model.state_dict(),'epoch':0,'identity':identity})
    for epoch in range(first,args.epochs+1):
        if stale>=args.patience:break
        guard_new_storage();rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
        order=np.resize(np.arange(len(sources)),args.steps_per_epoch);rng.shuffle(order)
        model.train();loss_total=0.
        for source in order:
            name=sources[source];d=data[name];idx=draw_subject_balanced(d,splits[name][0],rng,args.batch_size)
            view=VIEWS[int(rng.integers(1,3))];y=torch.tensor(d['labels'][idx],device=args.device)
            optimizer.zero_grad(set_to_none=True)
            clean=model(*inputs(d,'clean',idx,stats,args.device,method))
            loss=F.cross_entropy(clean,y)/np.log(clean.shape[1])
            if method!='reve_clean':
                noisy=model(*inputs(d,view,idx,stats,args.device,method))
                loss=.5*(loss+F.cross_entropy(noisy,y)/np.log(clean.shape[1]))
                loss+=.05*F.kl_div(F.log_softmax(noisy,1),F.softmax(clean.detach(),1),reduction='batchmean')
            if not torch.isfinite(loss):raise ValueError('Nonfinite source training loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite source gradient')
            optimizer.step();loss_total+=float(loss.detach())
        score,ce=validation(model,data,splits,stats,args.device,method)
        improved=score>best+1e-9 or (abs(score-best)<1e-9 and ce<best_ce)
        if improved:
            best,best_ce,stale=float(score),float(ce),0
            checkpoint(best_path,{'model':model.state_dict(),'epoch':epoch,'identity':identity})
        else:stale+=1
        row={'epoch':epoch,'train/loss':loss_total/len(order),'validation/accuracy':float(score),'validation/ce':float(ce)}
        history.append(row);run.log(row);pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
        checkpoint(latest,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'identity':identity,
                          'epoch':epoch,'history':history,'stale':stale,'best':float(best),'best_ce':float(best_ce)})
        save_json(args.root/'progress.json',{'stage':'ssvep_optimizer','run':directory.name,**row,'time':time.time()})
        if epoch==1 or epoch%5==0:print(directory.name,json.dumps(row),flush=True)
    selected=torch.load(best_path,map_location=args.device,weights_only=True);model.load_state_dict(selected['model'])
    run.summary.update({'best_epoch':selected['epoch'],'epochs_completed':len(history),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)})
    return selected['epoch']


def personal_rows(model,data,splits,stats,method,seed,device,part,selected=None):
    rows=[];assignments=[]
    names=['wang','beta'] if part=='validation' else list(data)
    for name in names:
        d=data[name];indices=splits[name][1 if part=='validation' else 2]
        for subject in np.unique(d['subjects'][indices]):
            for view in VIEWS:
                bundle=calibration_bundle(name,d,subject,indices,view,seed,device)
                query=bundle['query'];support=bundle['support'];labels=d['labels'][query]
                scores=predict(model,d,view,query,stats,device,method)
                anchor=standardize_scores(torch.as_tensor(np.asarray(d[view]['anchor'][query]))).numpy()
                common={'part':part,'dataset':name,'subject':subject,'condition':view,'query_trials':len(query)}
                for strategy,value in [('model',scores),('fbcca',anchor)]:
                    rows.append({**common,'k':0,'strategy':strategy,'steps':0,'lambda':0.,'support_trials':0,**accuracy(labels,value)})
                if view=='clean':
                    for i in query:assignments.append({'dataset':name,'sample_id':d['manifest'].iloc[i].sample_id,'role':part+'_query'})
                    for k,chosen in enumerate(support,1):
                        for i in chosen:assignments.append({'dataset':name,'sample_id':d['manifest'].iloc[i].sample_id,'role':part+f'_support{k}'})
                for k in [1,2]:
                    template=standardize_scores(torch.as_tensor(bundle['template'][k])).numpy()
                    options=[0.,.25,.5,1.] if part=='validation' else sorted(set([selected[str(k)]['model_lambda'],selected[str(k)]['reference_lambda']]))
                    for weight in options:
                        for strategy,base in [('model_template',scores),('fbcca_template',anchor)]:
                            if part!='validation' and weight!=selected[str(k)]['model_lambda' if strategy=='model_template' else 'reference_lambda']:continue
                            rows.append({**common,'k':k,'strategy':strategy,'steps':0,'lambda':weight,'support_trials':support[:k].size,
                                         **accuracy(labels,base+weight*template)})
                    steps=[0,5,20] if part=='validation' else [int(selected[str(k)]['steps'])]
                    curve=supervised_curve(model,
                        lambda adapted,idx:adapted(*inputs(d,view,idx,stats,device,method)),
                        lambda adapted,idx:predict(adapted,d,view,idx,stats,device,method),
                        d['labels'],support[:k].ravel(),query,steps)
                    for step,value in curve.items():
                        rows.append({**common,'k':k,'strategy':'model_gradient','steps':step,'lambda':0.,
                                     'support_trials':support[:k].size,**accuracy(labels,value)})
    return pd.DataFrame(rows),pd.DataFrame(assignments)


def personal(model,data,splits,stats,method,seed,device,directory,run):
    val,va=personal_rows(model,data,splits,stats,method,seed,device,'validation')
    selected_steps=select_steps(val[val.strategy.eq('model_gradient')])
    selected={}
    for k in [1,2]:
        item={'steps':selected_steps[k]}
        for strategy,key in [('model_template','model_lambda'),('fbcca_template','reference_lambda')]:
            scores=val[val.k.eq(k)&val.strategy.eq(strategy)].groupby(['lambda','dataset','condition']).balanced_accuracy.mean().groupby('lambda').mean()
            item[key]=float(scores.idxmax())
        selected[str(k)]=item
    save_json(directory/'personal_selection.json',{'source_validation_only':True,'selected':selected,'learning_rate':.0003,
        'proximity':.01,'query_labels_never_used_for_updates_or_selection':True})
    val.to_csv(directory/'personal_validation.csv',index=False)
    test,ta=personal_rows(model,data,splits,stats,method,seed,device,'test',selected)
    assignments=pd.concat([va,ta],ignore_index=True)
    if assignments.sample_id.duplicated().any():raise ValueError('Personal support/query overlap')
    assignments.to_csv(directory/'personal_assignments.csv',index=False)
    test.to_csv(directory/'personal_test.csv',index=False)
    groups=['dataset','condition','strategy','k','steps','lambda','support_trials']
    summary=test.groupby(groups,dropna=False).agg(accuracy=('accuracy','mean'),balanced_accuracy=('balanced_accuracy','mean'),subjects=('subject','nunique')).reset_index()
    for row in summary.to_dict('records'):
        run.summary[f"personal/{row['dataset']}/{row['condition']}/{row['strategy']}/k{row['k']}"]=row['accuracy']
    return summary.to_dict('records')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[42,123,456])
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--arms',nargs='+',choices=['lee6','lee_all'],default=['lee6','lee_all'])
    p.add_argument('--epochs',type=int,default=40);p.add_argument('--patience',type=int,default=10)
    p.add_argument('--steps-per-epoch',type=int,default=32);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--device',default='cuda:0');args=p.parse_args()
    if min(args.epochs,args.patience,args.steps_per_epoch,args.batch_size)<1:raise ValueError('Positive limits required')
    if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one assigned GPU required')
    torch.set_num_threads(4);data,signature=load_cache(args.root)
    if len(np.unique(data['lee2019_ssvep']['subjects']))!=54:raise ValueError('Full Lee54 required, no silent subset fallback')
    for name,d in data.items():
        for view in VIEWS:d[view]['channel_valid']=np.load(args.root/'cache'/name/view/'channel_valid.npy',mmap_mode='r')
    harmonic_cache(args.root,data,args.device)
    identity={'signature':signature,'code':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
              [__file__,'src/cfeg/frequency_adapter.py','src/cfeg/personal_adaptation.py','scripts/run_frequency_transfer.py','scripts/run_multidataset_calibration.py']},
              'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}
    if (args.root/'study_v4.json').exists() and json.loads((args.root/'study_v4.json').read_text())!=identity:raise ValueError('Study changed')
    save_json(args.root/'study_v4.json',identity);all_results=[];all_personal=[]
    for seed in args.seeds:
        REFERENCE.clear()
        for arm in args.arms:
            splits=paired_splits(data,seed,arm);sources=[name for name in data if name!='kalunga2016']
            stats_dir=args.root/f'stats_{arm}_s{seed}';stats_dir.mkdir(exist_ok=True)
            stats=statistics(data,splits,sources,stats_dir)
            for method in args.methods:
                name=f'{arm}_{method}_s{seed}';directory=args.root/name;directory.mkdir(exist_ok=True)
                complete=directory/'complete.json'
                if complete.exists():
                    old=json.loads(complete.read_text());all_results+=old['results'];all_personal+=old['personal'];continue
                torch.manual_seed(seed);np.random.seed(seed)
                model=FrequencyAdapter(method!='spectral_candidate').to(args.device)
                config={**identity,'seed':seed,'data_arm':arm,'method':method,'backbone':'pretrained REVE frozen',
                        'lee_training_users':np.unique(data['lee2019_ssvep']['subjects'][splits['lee2019_ssvep'][0]]).tolist()}
                previous=json.loads((directory/'wandb.json').read_text()) if (directory/'wandb.json').exists() else {}
                run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],mode='online',
                               group=os.environ['CFEG_WANDB_GROUP'],name=f'S4_{name}',config=config,
                               id=previous.get('id'),resume='must' if previous else None)
                save_json(directory/'wandb.json',{'id':run.id,'url':run.url})
                assignments=[]
                for dataset,d in data.items():
                    frame=d['manifest'][['sample_id','subject_id','label']].copy();frame['dataset']=dataset;frame['split']='unused'
                    for part,idx in zip(['train','validation','test'],splits[dataset]):frame.loc[idx,'split']=part
                    assignments.append(frame)
                pd.concat(assignments).to_csv(directory/'split.csv',index=False)
                try:
                    epoch=fit(args,model,data,splits,sources,stats,directory,method,seed,run,config)
                    current=[]
                    for dataset,d in data.items():
                        for view in VIEWS:
                            idx=splits[dataset][2];scores=predict(model,d,view,idx,stats,args.device,method)
                            frame=d['manifest'].iloc[idx][['sample_id','subject_id','label']].copy();frame['prediction']=scores.argmax(1)
                            frame['correct']=frame.prediction.eq(frame.label);frame.to_csv(directory/f'predictions_{dataset}_{view}.csv',index=False)
                            row={'seed':seed,'arm':arm,'method':method,'dataset':dataset,'condition':view,
                                'accuracy':float(frame.groupby('subject_id').correct.mean().mean()),
                                'fbcca_accuracy':float(np.mean(d[view]['anchor'][idx].argmax(1)==d['labels'][idx])),
                                'best_epoch':epoch,'trials':len(idx)}
                            current.append(row);run.summary[f'test/{dataset}/{view}/accuracy']=row['accuracy']
                    curves=personal(model,data,splits,stats,method,seed,args.device,directory,run)
                    curves=[{'seed':seed,'arm':arm,'method':method,**r} for r in curves]
                    save_json(complete,{'results':current,'personal':curves,'wandb_url':run.url})
                    all_results+=current;all_personal+=curves
                    pd.DataFrame(all_results).to_csv(args.root/'summary.csv',index=False)
                    pd.DataFrame(all_personal).to_csv(args.root/'personal_summary.csv',index=False)
                except BaseException as exc:
                    save_json(directory/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
                else:run.finish()
    save_json(args.root/'finished.json',{'fits':len(args.seeds)*len(args.arms)*len(args.methods),'time':time.time()})


if __name__=='__main__':main()
