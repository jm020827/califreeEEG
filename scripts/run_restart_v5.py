#!/usr/bin/env python3
"""Actual paired REVE controls and a subject-episodic raw-EEG departure.

All source selection uses validation users. Held-out pink noise and all target
test users are excluded from training/statistics/selection. These previously
inspected public cohorts still make this an exploratory follow-up.
"""
from __future__ import annotations
import argparse
import fcntl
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
from cfeg.multidataset_calibration import subject_split
from cfeg.personal_adaptation import supervised_curve
from cfeg.restart_study import (METHODS, TRAIN_VIEWS, BUDGETS, make_model,
    episode_indices, personal_partition, prototype_logits, adapted_prototypes,
    select_calibration)
from cfeg.storage_budget import guard_new_storage
from run_decoder_diagnostics import batches
from run_multidataset_calibration import checkpoint
from run_multidataset_calibration import template_scores
from cfeg.channel_evidence import standardize_scores
from prepare_restart_v5 import load_data,digest,VIEWS,save_json


def statistics(data,splits):
    means=[];squares=[]
    for name,d in data.items():
        x=np.asarray(d['clean']['reve_full'][splits[name][0]],dtype=np.float64)
        means.append(x.mean(0));squares.append((x*x).mean(0))
    mean=np.mean(means,0);std=np.sqrt(np.maximum(np.mean(squares,0)-mean**2,1e-8))
    return mean.astype('float32'),std.astype('float32')


def tensor(d,view,indices,stats,device,method):
    field='eeg' if method.startswith('B') else 'reve_full'
    x=np.array(d[view][field][indices],copy=True)
    if field=='reve_full':x=(x-stats[0])/stats[1]
    return torch.as_tensor(x,dtype=torch.float32,device=device)


@torch.no_grad()
def predict(model,d,view,indices,stats,device,method,embedding=False):
    model.eval()
    f=model.encode if embedding else model
    return np.concatenate([f(tensor(d,view,part,stats,device,method)).cpu().numpy()
                           for part in batches(indices,256)])


def validation(model,data,splits,stats,device,method):
    scores=[];losses=[];metrics={}
    for name,d in data.items():
        indices=splits[name][1];labels=d['labels'][indices]
        for view in TRAIN_VIEWS:
            output=predict(model,d,view,indices,stats,device,method)
            value=float(np.mean(output.argmax(1)==labels));scores.append(value)
            metrics[f'validation/{name}/{view}/accuracy']=value
            losses.append(float(F.cross_entropy(torch.from_numpy(output),torch.from_numpy(labels))))
    return float(np.mean(scores)),float(np.mean(losses)),metrics


def fit(args,model,data,splits,stats,method,seed,directory,run,identity):
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
    bestpath=directory/'best.pt';latest=directory/'latest.pt'
    history=[];stale=0;first=1
    if latest.exists():
        saved=torch.load(latest,map_location=args.device,weights_only=True)
        if saved['identity']!=identity:raise ValueError('Training identity changed')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history=saved['history'];stale=saved['stale'];first=saved['epoch']+1
        best=saved['best'];best_ce=saved['best_ce']
    else:
        best,best_ce,metrics=validation(model,data,splits,stats,args.device,method)
        checkpoint(bestpath,{'model':model.state_dict(),'epoch':0,'identity':identity})
        run.log({'epoch':0,'validation/accuracy':best,**metrics})
    for epoch in range(first,args.epochs+1):
        if stale>=args.patience:break
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]));total=0.;episode_total=0.
        names=np.resize(np.asarray(list(data)),args.steps_per_epoch);rng.shuffle(names)
        model.train();started=time.time()
        support_total=0
        for step,name in enumerate(names):
            d=data[name];support,query=episode_indices(d['labels'],d['subjects'],splits[name][0],rng)
            indices=np.r_[support,query];view=TRAIN_VIEWS[int(rng.integers(1,3))]
            if method in ['R0_reve_linear','R1_reve_adapter']:view='clean'
            clean=tensor(d,'clean',indices,stats,args.device,method)
            noisy=tensor(d,view,indices,stats,args.device,method)
            labels=torch.as_tensor(d['labels'][indices],device=args.device)
            optimizer.zero_grad(set_to_none=True)
            if method.startswith('B'):
                ec=model.encode(clean);en=model.encode(noisy)
                a=model.classify(ec);b=model.classify(en)
            else:a=model(clean);b=model(noisy)
            loss=.5*(F.cross_entropy(a,labels)+F.cross_entropy(b,labels))
            if method in ['R3_reve_noise_consistency','B0_raw_supervised','B1_raw_episodic']:
                loss+=.05*F.kl_div(F.log_softmax(b,1),F.softmax(a.detach(),1),reduction='batchmean')
            episodic=torch.zeros((),device=args.device)
            if method=='B1_raw_episodic':
                # Independent RNG keeps B0/B1 source users, trials and noise identical.
                prng=np.random.default_rng(np.random.SeedSequence([seed,epoch,step,20261208]))
                count=int(prng.choice([5,10,20,40]));support_total+=count
                chosen=torch.as_tensor(prng.permutation(40)[:count],device=args.device)
                centers=adapted_prototypes(F.normalize(model.head.weight,dim=-1),ec[chosen],labels[chosen],2.)
                scores=model.log_scale.clamp(0,4).exp()*F.normalize(en[40:],dim=-1)@centers.T
                episodic=F.cross_entropy(scores,labels[40:]);loss+=.5*episodic
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
            optimizer.step();total+=float(loss.detach());episode_total+=float(episodic.detach())
        score,ce,metrics=validation(model,data,splits,stats,args.device,method)
        if score>best+1e-9 or (abs(score-best)<1e-9 and ce<best_ce):
            best,best_ce,stale=score,ce,0
            checkpoint(bestpath,{'model':model.state_dict(),'epoch':epoch,'identity':identity})
        else:stale+=1
        row={'epoch':epoch,'train/loss':total/len(names),'train/prototype_loss':episode_total/len(names),
             'train/episode_support_count':support_total/len(names),
             'validation/accuracy':score,'validation/ce':ce,'epoch_seconds':time.time()-started,'execution_device':args.device,**metrics}
        history.append(row);run.log(row);pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
        checkpoint(latest,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'identity':identity,
                          'epoch':epoch,'history':history,'stale':stale,'best':best,'best_ce':best_ce})
        save_json(args.root/'progress.json',{'stage':'optimizer','run':directory.name,**row,'time':time.time()})
        if epoch==1 or epoch%5==0:print(directory.name,json.dumps(row),flush=True)
    chosen=torch.load(bestpath,map_location=args.device,weights_only=True)
    model.load_state_dict(chosen['model'])
    run.summary.update({'best_epoch':chosen['epoch'],'epochs_completed':len(history),
                       'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)})
    return chosen['epoch']


def source_prototypes(model,data,splits,stats,args,method):
    if method.startswith('B'):
        return F.normalize(model.head.weight.detach().clone(),dim=-1)
    means=[]
    for name,d in data.items():
        indices=splits[name][0]
        e=predict(model,d,'clean',indices,stats,args.device,method,embedding=True)
        e=e/np.linalg.norm(e,axis=1,keepdims=True).clip(1e-8)
        means.append(np.stack([e[d['labels'][indices]==k].mean(0) for k in range(40)]))
    return F.normalize(torch.as_tensor(np.mean(means,0),device=args.device),dim=-1)


def person_indices(name,d,eligible,person,seed):
    group=eligible[d['subjects'][eligible]==person]
    number=int(hashlib.sha256(f'{name}:{person}:{seed}'.encode()).hexdigest()[:8],16)
    a,b=personal_partition(d['labels'][group],np.random.default_rng(number))
    return group[a],group[b]


def reference_calibration(args,data,splits,seed):
    """Strong source-validated FBCCA+personal-template reference at40/80 labels.

    Fewer than40 cannot provide one template for every class, so that comparator
    explicitly falls back to no calibration, rather than pretending TRCA works.
    """
    folder=args.root/f'F1_reference_s{seed}';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return
    previous=json.loads((folder/'wandb.json').read_text()) if (folder/'wandb.json').exists() else {}
    run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],
        mode='online',group=os.environ['CFEG_WANDB_GROUP'],name=f'V5_F1_FBCCA_personal_template_s{seed}',
        config={'seed':seed,'training':False,'template_budgets':[40,80],'support_view':'clean'},
        id=previous.get('id'),resume='must' if previous else None)
    save_json(folder/'wandb.json',{'id':run.id,'url':run.url})
    all_rows=[];selected={}
    try:
        for part in ['validation','test']:
            rows=[];views=TRAIN_VIEWS if part=='validation' else VIEWS
            for name,d in data.items():
                eligible=splits[name][1 if part=='validation' else 2]
                for person in np.unique(d['subjects'][eligible]):
                    support,query=person_indices(name,d,eligible,person,seed)
                    y=d['labels'][query]
                    for view in views:
                        anchor=standardize_scores(torch.as_tensor(np.array(d[view]['anchor'][query]))).numpy()
                        for budget in BUDGETS:
                            choices=[0.] if budget<40 else ([0.,.25,.5,1.] if part=='validation' else [selected[budget]])
                            ts=None
                            if any(choices):
                                labels=d['labels'][support[:budget]]
                                templates=np.stack([np.asarray(d['clean']['eeg'][support[:budget][labels==k]]).mean(0) for k in range(40)])
                                ts=standardize_scores(torch.tensor(template_scores(d[view]['eeg'][query],templates,args.device))).numpy()
                            for weight in choices:
                                scores=anchor if weight==0 else anchor+weight*ts
                                rows.append({'part':part,'dataset':name,'subject':person,'condition':view,
                                    'budget':budget,'labels_used':budget if weight else 0,'template_weight':weight,
                                    'accuracy':float(np.mean(scores.argmax(1)==y)),'query_trials':len(query)})
                    save_json(args.root/'progress.json',{'stage':'reference_'+part,'dataset':name,
                              'subject':person,'seed':seed,'time':time.time()})
            frame=pd.DataFrame(rows)
            if part=='validation':
                for budget,group in frame.groupby('budget'):
                    score=group.groupby(['template_weight','dataset','condition']).accuracy.mean().groupby('template_weight').mean()
                    selected[int(budget)]=float(score.idxmax())
                save_json(folder/'selection.json',{'source_validation_only':True,'selected':selected})
            frame.to_csv(folder/f'{part}.csv',index=False);all_rows+=rows
            run.log({f'{part}/mean_accuracy':float(frame.accuracy.mean())})
        save_json(folder/'complete.json',{'seed':seed,'selected':selected,'wandb_url':run.url})
    except BaseException as exc:
        save_json(folder/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
    else:run.finish()


def calibration(model,data,splits,stats,args,method,seed,centers,part,selected=None):
    """Clean personal support; same fixed query, with source-only option choice."""
    rows=[];assignments=[];views=TRAIN_VIEWS if part=='validation' else VIEWS
    for name,d in data.items():
        eligible=splits[name][1 if part=='validation' else 2]
        for person in np.unique(d['subjects'][eligible]):
            support,query=person_indices(name,d,eligible,person,seed);y=d['labels'][query]
            for rank,index in enumerate(support):
                assignments.append({'sample_id':d['manifest'].iloc[index].sample_id,'dataset':name,
                    'subject':person,'part':part,'role':'support','rank':rank+1})
            for index in query:
                assignments.append({'sample_id':d['manifest'].iloc[index].sample_id,'dataset':name,
                    'subject':person,'part':part,'role':'query','rank':0})
            base={v:predict(model,d,v,query,stats,args.device,method) for v in views}
            embedding={v:torch.as_tensor(predict(model,d,v,query,stats,args.device,method,True),device=args.device) for v in views}
            se=torch.as_tensor(predict(model,d,'clean',support,stats,args.device,method,True),device=args.device)
            sy=torch.as_tensor(d['labels'][support],device=args.device)
            for budget in BUDGETS:
                options=[('none',0)]
                if part=='validation':
                    options += [('prototype',prior) for prior in ([2.] if budget==0 else [.5,2.,8.])]
                    if budget:options += [('gradient',step) for step in [3,10]]
                else:options=[(selected[budget]['strategy'],selected[budget]['setting'])]
                steps=[int(value) for strategy,value in options if strategy=='gradient']
                curves={}
                if steps:
                    def support_forward(adapted,indices):
                        return adapted(tensor(d,'clean',indices,stats,args.device,method))
                    def query_predict(adapted,indices):
                        return np.concatenate([predict(adapted,d,v,indices,stats,args.device,method) for v in views])
                    curves=supervised_curve(model,support_forward,query_predict,d['labels'],support[:budget],query,
                                             steps=steps,learning_rate=.0003,proximity=.01)
                for strategy,setting in options:
                    if strategy=='prototype':
                        prototypes=adapted_prototypes(centers,se[:budget],sy[:budget],setting)
                        scores={v:(F.normalize(embedding[v],dim=-1)@prototypes.T).cpu().numpy() for v in views}
                    elif strategy=='gradient':
                        scores={v:curves[int(setting)][i*len(query):(i+1)*len(query)] for i,v in enumerate(views)}
                    else:scores=base
                    for view,value in scores.items():
                        row={'part':part,'dataset':name,'subject':person,'condition':view,'budget':budget,
                             'labels_used':budget if strategy!='none' else 0,'strategy':strategy,'setting':setting,
                             'query_trials':len(query),'accuracy':float(np.mean(value.argmax(1)==y))}
                        rows.append(row)
            save_json(args.root/'progress.json',{'stage':'personal_'+part,'run':f'{method}_s{seed}',
                       'dataset':name,'subject':person,'rows':len(rows),'time':time.time()})
    return rows,assignments


def evaluate(args,model,data,splits,stats,method,seed,directory,run,epoch):
    full=[]
    for name,d in data.items():
        indices=splits[name][2];y=d['labels'][indices]
        for view in VIEWS:
            logits=predict(model,d,view,indices,stats,args.device,method)
            frame=d['manifest'].iloc[indices][['sample_id','subject_id','label']].copy()
            frame['prediction']=logits.argmax(1);frame['correct']=frame.prediction.eq(frame.label)
            frame['fbcca_correct']=np.asarray(d[view]['anchor'][indices]).argmax(1)==y
            frame.to_csv(directory/f'predictions_{name}_{view}.csv',index=False)
            row={'method':method,'seed':seed,'dataset':name,'condition':view,'best_epoch':epoch,
                 'accuracy':float(frame.correct.mean()),'subject_mean_accuracy':float(frame.groupby('subject_id').correct.mean().mean()),
                 'fbcca_accuracy':float(frame.fbcca_correct.mean()),'trials':len(indices),'subjects':frame.subject_id.nunique()}
            full.append(row);run.summary[f'test/{name}/{view}/accuracy']=row['accuracy']
    centers=source_prototypes(model,data,splits,stats,args,method)
    val,va=calibration(model,data,splits,stats,args,method,seed,centers,'validation')
    selected=select_calibration(val)
    save_json(directory/'personal_selection.json',{'validation_only':True,'selected':selected,
              'support_view':'clean','query_fixed':True,'heldout_pink_excluded_from_selection':True})
    pd.DataFrame(val).to_csv(directory/'personal_validation.csv',index=False)
    test,ta=calibration(model,data,splits,stats,args,method,seed,centers,'test',selected)
    assignments=pd.DataFrame(va+ta)
    if assignments.sample_id.duplicated().any():raise ValueError('Personal sample overlap')
    assignments.to_csv(directory/'personal_assignments.csv',index=False)
    tf=pd.DataFrame(test);tf.to_csv(directory/'personal_test.csv',index=False)
    personal=tf.groupby(['dataset','condition','budget','strategy','setting']).agg(
        accuracy=('accuracy','mean'),subjects=('subject','nunique'),labels_used=('labels_used','mean')).reset_index()
    for row in personal.to_dict('records'):
        run.summary[f"personal/{row['dataset']}/{row['condition']}/budget{row['budget']}/accuracy"]=row['accuracy']
    pd.DataFrame(full).to_csv(directory/'test_summary.csv',index=False)
    personal.to_csv(directory/'personal_summary.csv',index=False)
    return full,[{'method':method,'seed':seed,**r} for r in personal.to_dict('records')]


def summarize(root):
    results=[];personal=[]
    for path in root.glob('*_s*/complete.json'):
        value=json.loads(path.read_text())
        if 'results' not in value:continue
        results.extend(value['results']);personal.extend(value['personal'])
    if not results:return
    pd.DataFrame(results).to_csv(root/'summary.csv',index=False)
    pd.DataFrame(personal).to_csv(root/'personal_summary.csv',index=False)
    for name,frame,keys in [('mean_summary',pd.DataFrame(results),['method','dataset','condition']),
                            ('mean_personal',pd.DataFrame(personal),['method','dataset','condition','budget'])]:
        frame.groupby(keys).accuracy.agg(['mean','std','count']).reset_index().to_csv(root/f'{name}.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,456])
    p.add_argument('--epochs',type=int,default=45);p.add_argument('--patience',type=int,default=10)
    p.add_argument('--steps-per-epoch',type=int,default=32);p.add_argument('--device',default='cuda:0')
    p.add_argument('--train-only',action='store_true',help='Train raw controls while GPU5 is busy; evaluation follows on the assigned GPU')
    args=p.parse_args();torch.set_num_threads(4);args.root.mkdir(parents=True,exist_ok=True)
    if args.device.startswith('cuda') and torch.cuda.device_count()!=1:raise ValueError('Exactly one GPU required')
    if args.train_only and any(not m.startswith('B') for m in args.methods):
        raise ValueError('Training before matched feature completion is restricted to raw models')
    data=load_data(args.cache,None if args.train_only else args.root/'paired_cache')
    codes={name:digest(name) for name in ['scripts/run_restart_v5.py','scripts/prepare_restart_v5.py',
        'src/cfeg/restart_study.py','src/cfeg/personal_adaptation.py','configs/experiments/restart_v5_20261208.json']}
    study={'codes':codes,'input_audit_sha256':digest(args.root/'input_audit.json'),
           'paired_cache_sha256':digest(args.root/'paired_cache/identity.json'),
           'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                        if k not in ['device','train_only','methods','seeds']}}
    if (args.root/'study.json').exists() and json.loads((args.root/'study.json').read_text())!=study:
        raise ValueError('Study inputs/configuration changed')
    save_json(args.root/'study.json',study)
    for seed in args.seeds:
        splits={name:subject_split(d['subjects'],seed) for name,d in data.items()}
        stats=statistics(data,splits)
        for name,d in data.items():
            groups=[set(d['subjects'][i]) for i in splits[name]]
            if any(groups[a]&groups[b] for a,b in [(0,1),(0,2),(1,2)]):raise ValueError('Subject leakage')
        if not args.train_only:reference_calibration(args,data,splits,seed)
        for method in args.methods:
            guard_new_storage();directory=args.root/f'{method}_s{seed}';directory.mkdir(exist_ok=True)
            lease=(directory/'optimizer.lock').open('a')
            fcntl.flock(lease,fcntl.LOCK_EX)
            identity={'study':study,'seed':seed,'method':method}
            if (directory/'complete.json').exists():
                if json.loads((directory/'complete.json').read_text())['identity']!=identity:raise ValueError('Completed identity mismatch')
                lease.close()
                continue
            torch.manual_seed(seed);np.random.seed(seed)
            model=make_model(method).to(args.device)
            previous=json.loads((directory/'wandb.json').read_text()) if (directory/'wandb.json').exists() else {}
            run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],
                mode='online',group=os.environ['CFEG_WANDB_GROUP'],name=f'V5_{method}_s{seed}',
                tags=['restart-v5','raw-episodic' if method.startswith('B') else 'frozen-REVE','no-spectral-logit-fusion'],
                config={'method':method,'seed':seed,'study':study,'backbone':'raw_EEG_compact' if method.startswith('B') else 'frozen_REVE',
                        'parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)},
                id=previous.get('id'),resume='must' if previous else None)
            save_json(directory/'wandb.json',{'id':run.id,'url':run.url})
            for name,d in data.items():
                frame=d['manifest'][['sample_id','subject_id','label']].copy();frame['split']='unused'
                for role,idx in zip(['train','validation','test'],splits[name]):frame.loc[idx,'split']=role
                frame.to_csv(directory/f'split_{name}.csv',index=False)
            np.savez(directory/'source_stats.npz',mean=stats[0],std=stats[1])
            try:
                if (directory/'training_complete.json').exists():
                    trained=json.loads((directory/'training_complete.json').read_text())
                    if trained['identity']!=identity:raise ValueError('Completed training identity mismatch')
                    state=torch.load(directory/'best.pt',map_location=args.device,weights_only=True)
                    model.load_state_dict(state['model']);epoch=state['epoch']
                else:
                    run.summary['execution/source_training_device']=args.device
                    epoch=fit(args,model,data,splits,stats,method,seed,directory,run,identity)
                    save_json(directory/'training_complete.json',{'identity':identity,'source_training_device':args.device,
                        'best_epoch':epoch,'scientific_test_complete':False,'time':time.time()})
                if not args.train_only:
                    run.summary['execution/evaluation_device']=args.device
                    results,personal=evaluate(args,model,data,splits,stats,method,seed,directory,run,epoch)
                    save_json(directory/'complete.json',{'identity':identity,'results':results,'personal':personal,'wandb_url':run.url})
                else:run.summary['execution/scientific_test_complete']=False
            except BaseException as exc:
                save_json(directory/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
            else:
                run.finish()
                if not args.train_only:summarize(args.root)
            finally:lease.close()
    save_json(args.root/('raw_training_finished.json' if args.train_only else 'finished.json'),
              {'complete':not args.train_only,'fits':len(args.seeds)*len(args.methods),'time':time.time()})
    summarize(args.root)


if __name__=='__main__':main()
