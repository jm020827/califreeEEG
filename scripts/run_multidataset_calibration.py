#!/usr/bin/env python3
"""Shared frozen-REVE adapters: new datasets, noise consistency, calibration budget."""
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
from cfeg.multidataset_calibration import LocalChannelAdapter,subject_split,calibration_partition
from cfeg.channel_evidence import standardize_scores
from run_decoder_diagnostics import save_json,batches

VIEWS=['clean','gaussian','channel']
METHODS=['quality_aug','reve_aug','reve_consistency']
REFERENCE={}


def load_cache(root):
    marker=json.loads((root/'cache/complete.json').read_text())
    result={}
    for name in marker['datasets']:
        path=root/'cache'/name
        metadata=json.loads((path/'metadata.json').read_text())
        if metadata['source_signature']!=marker['signature']: raise ValueError('Cache source changed')
        frame=pd.read_csv(path/'manifest.csv',dtype={'subject_id':str})
        if frame.sample_id.duplicated().any(): raise ValueError('Duplicate samples')
        result[name]={'manifest':frame,'metadata':metadata,'labels':frame.label.to_numpy(np.int64),
                      'subjects':frame.subject_id.to_numpy(str),'sessions':frame.session_id.to_numpy(int)}
        if not np.array_equal(np.unique(result[name]['labels']),np.arange(len(metadata['frequencies']))):
            raise ValueError('Missing frequency classes')
        for view in VIEWS:
            if json.loads((path/view/'complete.json').read_text())['signature']!=marker['signature']:
                raise ValueError('View source mismatch')
            result[name][view]={field:np.load(path/view/f'{field}.npy',mmap_mode='r')
                                for field in ['anchor','evidence','features','eeg']}
            for field,array in result[name][view].items():
                if len(array)!=len(frame) or not np.isfinite(array).all(): raise ValueError(f'Invalid {field}')
    return result,marker['signature']


def features_for_protocol(data,splits,source_names,directory):
    moments=[]
    for name in source_names:
        values=np.asarray(data[name]['clean']['features'][splits[name][0]]).reshape(-1,40)
        moments.append((values.mean(0),np.mean(values**2,0)))
    mean=np.mean([m[0] for m in moments],0); std=np.sqrt(np.maximum(np.mean([m[1] for m in moments],0)-mean**2,1e-8))
    np.savez(directory/'feature_stats.npz',mean=mean,std=std)
    return {name:{view:((np.asarray(d[view]['features'])-mean)/std).astype(np.float32) for view in VIEWS}
            for name,d in data.items()}


def inputs(data,features,view,indices,device,method):
    values=np.array(features[view][indices],copy=True)
    if method=='quality_aug': values[...,:32]=0
    return tuple(torch.from_numpy(np.array(array[indices],copy=True)).to(device)
                 for array in [data[view]['anchor'],data[view]['evidence']])+ (torch.from_numpy(values).to(device),)


@torch.no_grad()
def predict(model,data,features,view,indices,device,method):
    model.eval()
    return np.concatenate([model(*inputs(data,features,view,part,device,method)).cpu().numpy() for part in batches(indices,1024)])


def validation(model,data,features,splits,device,method):
    # Both data ablations select on the same original source validation subjects.
    scores={}
    for name in ['wang','beta']:
        for view in VIEWS:
            indices=splits[name][1]
            scores[f'{name}/{view}']=float(np.mean(predict(model,data[name],features[name],view,indices,device,method).argmax(1)==data[name]['labels'][indices]))
    return scores


def draw_subject_balanced(data,indices,rng,batch_size):
    subjects=np.unique(data['subjects'][indices])
    chosen=rng.choice(subjects,min(4,len(subjects)),replace=False)
    return np.concatenate([rng.choice(indices[data['subjects'][indices]==subject],batch_size//len(chosen),replace=True) for subject in chosen])


def checkpoint(path,value):
    temporary=path.with_suffix('.tmp'); torch.save(value,temporary); temporary.replace(path)


def fit(args,model,data,features,splits,source_names,directory,device,method,seed,run,identity):
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    latest=directory/'latest.pt'; best_path=directory/'best.pt'
    if latest.exists():
        saved=torch.load(latest,map_location=device,weights_only=True)
        if saved['identity']!=identity: raise ValueError('Resume identity changed')
        model.load_state_dict(saved['state']); optimizer.load_state_dict(saved['optimizer'])
        history=saved['history']; first=saved['epoch']+1; best=saved['best']; stale=saved['stale']
    else:
        scores=validation(model,data,features,splits,device,method); best=float(np.mean(list(scores.values())))
        checkpoint(best_path,{'state':model.state_dict(),'epoch':0,'val_accuracy':best,'identity':identity})
        history=[]; first=1; stale=0
    for epoch in range(first,args.epochs+1):
        if stale>=args.patience: break
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
        order=np.resize(np.array(source_names),args.steps_per_epoch); rng.shuffle(order)
        total=0.; consistency_total=0.
        model.train()
        for name in order:
            d=data[name]; indices=draw_subject_balanced(d,splits[name][0],rng,args.batch_size)
            view=VIEWS[int(rng.integers(1,3))]; y=torch.as_tensor(d['labels'][indices],device=device)
            optimizer.zero_grad(set_to_none=True)
            clean=model(*inputs(d,features[name],'clean',indices,device,method))
            noisy=model(*inputs(d,features[name],view,indices,device,method))
            supervised=(F.cross_entropy(clean,y)+F.cross_entropy(noisy,y))*.5/np.log(clean.shape[1])
            consistency=F.kl_div(F.log_softmax(noisy,dim=1),F.softmax(clean.detach(),dim=1),reduction='batchmean')
            loss=supervised+(.1*consistency if method=='reve_consistency' else 0)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            if not torch.isfinite(norm): raise ValueError('Nonfinite gradient')
            optimizer.step(); total+=float(loss.detach()); consistency_total+=float(consistency.detach())
        scores=validation(model,data,features,splits,device,method); accuracy=float(np.mean(list(scores.values())))
        row={'epoch':epoch,'train_loss':total/len(order),'consistency':consistency_total/len(order),
             'val_accuracy':accuracy,**scores}; history.append(row)
        if accuracy>best:
            best=accuracy; stale=0
            checkpoint(best_path,{'state':model.state_dict(),'epoch':epoch,'val_accuracy':best,'identity':identity})
        else: stale+=1
        checkpoint(latest,{'state':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
                           'history':history,'best':best,'stale':stale,'identity':identity})
        pd.DataFrame(history).to_csv(directory/'history.csv',index=False); run.log(row)
        if epoch==1 or epoch%5==0:
            save_json(args.root/'progress.json',{'stage':'training','run':directory.name,**row,'heartbeat_unix':time.time()})
            print(directory.name,json.dumps(row),flush=True)
    chosen=torch.load(best_path,map_location=device,weights_only=True); model.load_state_dict(chosen['state'])
    run.summary.update({'best_epoch':chosen['epoch'],'best_val_accuracy':chosen['val_accuracy']})
    return chosen


def template_scores(x,templates,device):
    def basis(values):
        values=torch.as_tensor(np.array(values),device=device,dtype=torch.float64).transpose(-1,-2)
        values-=values.mean(-2,keepdim=True)
        u,s,_=torch.linalg.svd(values,full_matrices=False)
        return u*(s>s[:,:1].clamp_min(1e-12)*1e-8).unsqueeze(-2)
    references=basis(templates)
    outputs=[]
    for batch in batches(np.arange(len(x)),128):
        overlap=torch.einsum('btc,mtk->bmck',basis(x[batch]),references)
        outputs.append(torch.linalg.svdvals(overlap)[...,0].float().cpu().numpy())
    return np.concatenate(outputs)


def calibration_bundle(name,d,subject,indices,view,seed,device):
    key=(name,subject,view,seed)
    if key in REFERENCE: return REFERENCE[key]
    group=indices[d['subjects'][indices]==subject]
    person_seed=seed+int(hashlib.sha256(f'{name}:{subject}'.encode()).hexdigest()[:6],16)
    support,query=calibration_partition(d['labels'][group],d['sessions'][group],person_seed)
    support=group[support]; query=group[query]
    reference={}
    for k in [1,2]:
        chosen=support[:k].T
        templates=np.asarray(d[view]['eeg'][chosen]).mean(1)
        reference[k]=template_scores(d[view]['eeg'][query],templates,device)
    bundle={'support':support,'query':query,'template':reference}
    REFERENCE[key]=bundle
    return bundle


def calibration_rows(model,data,features,indices_by_dataset,device,method,seed,steps=None,lambdas=None):
    rows=[]; assignments=[]
    for name,indices in indices_by_dataset.items():
        d=data[name]; classes=len(d['metadata']['frequencies'])
        for subject in np.unique(d['subjects'][indices]):
            for view in VIEWS:
                bundle=calibration_bundle(name,d,subject,indices,view,seed,device)
                support,query=bundle['support'],bundle['query']
                if view=='clean':
                    for i in query: assignments.append({'sample_id':d['manifest'].iloc[i].sample_id,'dataset':name,'subject':subject,'role':'query'})
                    for k,selected in enumerate(support,1):
                        for i in selected: assignments.append({'sample_id':d['manifest'].iloc[i].sample_id,'dataset':name,'subject':subject,'role':f'support{k}'})
                scores=predict(model,d,features[name],view,query,device,method)
                anchor=np.asarray(d[view]['anchor'][query]); y=d['labels'][query]
                fbcca=float(np.mean(anchor.argmax(1)==y))
                common={'dataset':name,'subject':subject,'condition':view,'query_trials':len(query),
                        'fbcca_accuracy':fbcca,'classes':classes}
                rows.append({**common,'k':0,'steps':0,'support_trials':0,'accuracy':float(np.mean(scores.argmax(1)==y)),
                             'reference_accuracy':fbcca,'reference_lambda':0})
                for k in [1,2]:
                    planned=[0,5,15] if steps is None else [steps[k]]
                    adapted=copy.deepcopy(model)
                    optimizer=torch.optim.AdamW(adapted.parameters(),lr=.0003,weight_decay=.01)
                    initial=[p.detach().clone() for p in model.parameters()]
                    chosen=support[:k].ravel()
                    ref_candidates=[0,.25,.5,1] if lambdas is None else [lambdas[k]]
                    reference_input=torch.tensor(bundle['template'][k],device=device)
                    anchor_input=torch.tensor(anchor,device=device)
                    references={weight:float(np.mean((standardize_scores(anchor_input)+weight*standardize_scores(reference_input)).argmax(1).cpu().numpy()==y))
                                for weight in ref_candidates}
                    for step in range(max(planned)+1):
                        if step:
                            adapted.train(); optimizer.zero_grad(set_to_none=True)
                            logits=adapted(*inputs(d,features[name],view,chosen,device,method))
                            loss=F.cross_entropy(logits,torch.as_tensor(d['labels'][chosen],device=device))
                            loss+=.01*sum((p-a).square().mean() for p,a in zip(adapted.parameters(),initial))
                            if not torch.isfinite(loss): raise ValueError('Nonfinite calibration loss')
                            loss.backward(); torch.nn.utils.clip_grad_norm_(adapted.parameters(),1); optimizer.step()
                        if step in planned:
                            accuracy=float(np.mean(predict(adapted,d,features[name],view,query,device,method).argmax(1)==y))
                            for weight,ref_accuracy in references.items():
                                rows.append({**common,'k':k,'steps':step,'support_trials':k*classes,'accuracy':accuracy,
                                             'reference_accuracy':ref_accuracy,'reference_lambda':weight})
    assignment=pd.DataFrame(assignments)
    if assignment.sample_id.duplicated().any(): raise ValueError('Calibration support/query duplicated')
    return pd.DataFrame(rows),assignment


def calibration(args,model,data,features,splits,directory,device,method,seed,run):
    validation,assignment=calibration_rows(model,data,features,{name:splits[name][1] for name in ['wang','beta']},device,method,seed)
    # Deduplicate the two hyperparameter axes; selections read source validation only.
    steps={k:int(validation[validation.k.eq(k)].groupby('steps').accuracy.mean().idxmax()) for k in [1,2]}
    lambdas={k:float(validation[validation.k.eq(k)].groupby('reference_lambda').reference_accuracy.mean().idxmax()) for k in [1,2]}
    validation.to_csv(directory/'calibration_validation.csv',index=False)
    assignment.to_csv(directory/'calibration_validation_assignments.csv',index=False)
    save_json(directory/'calibration_hyperparameters.json',{'steps':steps,'reference_lambdas':lambdas,
                                                          'selection_datasets':['wang','beta']})
    test,test_assignment=calibration_rows(model,data,features,{name:splits[name][2] for name in data},device,method,seed,steps,lambdas)
    test.to_csv(directory/'calibration_test.csv',index=False)
    test_assignment.to_csv(directory/'calibration_test_assignments.csv',index=False)
    summary=test.groupby(['dataset','condition','k'],as_index=False).agg(accuracy=('accuracy','mean'),
        fbcca_accuracy=('fbcca_accuracy','mean'),reference_accuracy=('reference_accuracy','mean'),
        reference_lambda=('reference_lambda','first'),support_trials=('support_trials','first'),subjects=('subject','nunique'))
    for row in summary.to_dict('records'):
        run.summary[f"calibration/{row['dataset']}/{row['condition']}/k{row['k']}"]=row['accuracy']
    return summary.to_dict('records')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,123,456])
    parser.add_argument('--protocols',nargs='+',choices=['wb_train','multi_train'],default=['wb_train','multi_train'])
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--patience',type=int,default=12)
    parser.add_argument('--steps-per-epoch',type=int,default=48)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if min(args.epochs,args.patience,args.steps_per_epoch,args.batch_size)<1: raise ValueError('Positive limits required')
    device=torch.device(args.device); torch.set_num_threads(4)
    if device.type=='cuda' and torch.cuda.device_count()!=1: raise RuntimeError('Use exactly one GPU')
    data,signature=load_cache(args.root)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update({'source_signature':signature,'datasets':list(data),'backbone':'REVE pretrained frozen',
        'adapter':'shared per-channel MLP40->32->1, 1344 parameters; candidate-count independent',
        'new_data_use':'actual SSVEP labels with native frequency banks; no forced40-class relabeling',
        'validation':'Wang+BETA validation subjects only, same subjects both protocols, macro datasets/noise',
        'noise':'Gaussian10dB or one posterior channel -5dB/others20dB; no dropout',
        'loss':'half cleanCE+half noiseCE divided log(classes); consistency KL weight0.1 in consistency arm',
        'seed_scope':'subject splits and initialization both vary; no test-based tuning',
        'personal_calibration':'0/1/2 trials per class; same query; Lee first-session support,second-session query',
        'reference':'FBCCA zero calibration; supervised template CCA + FBCCA with source-validation lambda',
        'interpretation':'If reference lambda=0, reference ignored personal data; do not claim saved calibration',
        'code_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__),Path('src/cfeg/multidataset_calibration.py')]}})
    study=args.root/'study.json'
    if study.exists() and json.loads(study.read_text())!=config: raise ValueError('Study config changed; use new root')
    save_json(study,config)
    results=[]; calibration_results=[]
    for seed in args.seeds:
        splits={name:subject_split(d['subjects'],seed) for name,d in data.items()}
        for protocol in args.protocols:
            source_names=['wang','beta'] if protocol=='wb_train' else list(data)
            for method in args.methods:
                name=f'{protocol}_{method}_s{seed}'
                directory=args.root/name; directory.mkdir(exist_ok=True)
                if (directory/'complete.json').exists():
                    saved=json.loads((directory/'complete.json').read_text())
                    results+=saved['results']; calibration_results+=saved['calibration']; continue
                assignment=[]
                for dataset,d in data.items():
                    frame=d['manifest'][['sample_id','subject_id','label']].copy(); frame['dataset']=dataset; frame['split']='unused'
                    for part,index in zip(['train','val','test'],splits[dataset]): frame.loc[index,'split']=part
                    if dataset not in source_names: frame.loc[frame.split.eq('train'),'split']='unused'
                    if dataset not in ['wang','beta']: frame.loc[frame.split.eq('val'),'split']='unused'
                    assignment.append(frame)
                pd.concat(assignment).to_csv(directory/'split.csv',index=False)
                torch.manual_seed(seed); np.random.seed(seed)
                model=LocalChannelAdapter().to(device)
                features=features_for_protocol(data,splits,source_names,directory)
                record=directory/'wandb.json'; previous=json.loads(record.read_text()) if record.exists() else {}
                run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],
                    mode='online',name=f'20261013_multidata_calibration_{name}',group=args.root.name,
                    config={**config,'seed':seed,'protocol':protocol,'method':method,'training_datasets':source_names},
                    tags=['calibration-free','pretrained-REVE-frozen','channel-shared-adapter','multidataset',method,protocol],
                    id=previous.get('id'),resume='must' if previous else None)
                save_json(record,{'id':run.id,'url':run.url,'name':run.name})
                try:
                    identity={'config':config,'seed':seed,'method':method,'protocol':protocol}
                    best=fit(args,model,data,features,splits,source_names,directory,device,method,seed,run,identity)
                    current=[]
                    for dataset,d in data.items():
                        indices=splits[dataset][2]
                        for view in VIEWS:
                            scores=predict(model,d,features[dataset],view,indices,device,method)
                            frame=d['manifest'].iloc[indices].copy(); frame['prediction']=scores.argmax(1)
                            frame['prediction_frequency_hz']=np.asarray(d['metadata']['frequencies'])[frame.prediction]
                            frame['target_frequency_hz']=np.asarray(d['metadata']['frequencies'])[frame.label]
                            frame['fbcca_prediction']=d[view]['anchor'][indices].argmax(1)
                            frame['correct']=frame.prediction==frame.label
                            frame.to_csv(directory/f'predictions_{dataset}_{view}.csv',index=False)
                            group=frame.groupby('subject_id').correct.mean()
                            row={'seed':seed,'protocol':protocol,'method':method,'dataset':dataset,'condition':view,
                                'accuracy':float(frame.correct.mean()),'subject_mean_accuracy':float(group.mean()),
                                'fbcca_accuracy':float(np.mean(frame.fbcca_prediction==frame.label)),
                                'subjects':len(group),'trials':len(frame),'best_epoch':best['epoch']}
                            current.append(row); run.summary[f'test/{dataset}/{view}/accuracy']=row['accuracy']
                    curves=calibration(args,model,data,features,splits,directory,device,method,seed,run)
                    curves=[{'seed':seed,'protocol':protocol,'method':method,**row} for row in curves]
                    save_json(directory/'complete.json',{'results':current,'calibration':curves,'wandb_url':run.url,
                                                        'finished_unix':time.time()})
                    results+=current; calibration_results+=curves
                    pd.DataFrame(results).to_csv(args.root/'summary.csv',index=False)
                    pd.DataFrame(calibration_results).to_csv(args.root/'calibration_summary.csv',index=False)
                    print('COMPLETE',name,json.dumps(current),flush=True)
                except BaseException as exc:
                    save_json(directory/'failure.json',{'error':repr(exc)}); run.finish(exit_code=1); raise
                else: run.finish()
    save_json(args.root/'finished.json',{'results':results,'calibration':calibration_results,'finished_unix':time.time()})
    save_json(args.root/'progress.json',{'stage':'finished','heartbeat_unix':time.time()})


if __name__=='__main__': main()
