#!/usr/bin/env python3
"""Original-plan real acquisition-condition test on paired wet/dry public EEG."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from _bootstrap import add_src_to_path
add_src_to_path()
from cfeg.data.preprocess import PreprocessConfig,bandpass_and_resample,crop_window,normalize_trial
from cfeg.data.prepare_wearable import _load_impedance,_impedance_for
from cfeg.wearable_conditions import (MODES,PROFILES,BUDGETS,FREQUENCIES,RAW_FREQUENCIES,
    ConditionReadout,splits,personal_indices,condition_features,ELECTRODE_TYPES)
from cfeg.models.backbones.reve import REVEBackbone,extract_reve_tokens
from cfeg.multidataset_calibration import AdaptiveFilterEvidence
from cfeg.personal_adaptation import supervised_curve
from cfeg.storage_budget import guard_new_storage
from run_multidataset_calibration import checkpoint,template_scores
from cfeg.channel_evidence import standardize_scores
from run_decoder_diagnostics import batches
from prepare_restart_v5 import save_json,digest


def prepare(args):
    folder=args.root/'processed';folder.mkdir(parents=True,exist_ok=True)
    config=yaml.safe_load(Path('configs/data/wearable.yaml').read_text())
    np.testing.assert_allclose(config['class_frequencies'],RAW_FREQUENCIES)
    if config['electrode_types']!=list(ELECTRODE_TYPES):raise ValueError('University EEG electrode order changed')
    receipt=json.loads((args.raw/'complete.json').read_text())
    identity={'raw_receipt_sha256':digest(args.raw/'complete.json'),
              'config_sha256':digest('configs/data/wearable.yaml'),'code_sha256':digest(__file__)}
    if (folder/'complete.json').exists():
        if json.loads((folder/'complete.json').read_text())['identity']!=identity:raise ValueError('Prepared wearable identity changed')
        return
    for file in receipt['files']:
        if hashlib.md5((args.raw/file['name']).read_bytes()).hexdigest()!=file['computed_md5']:
            raise ValueError('Raw publisher checksum changed')
    impedances=_load_impedance(args.raw)
    if impedances is None or impedances.shape!=(8,10,2,102):raise ValueError('Measured impedances missing')
    # README impedance labels conflict with the actual released matrix. Match the
    # raw axis means to the paper's dry/wet aggregate values; keep the limitation
    # explicit. No-condition/type-only conclusions do not depend on this choice.
    raw_means=impedances.mean(axis=(0,1,3))
    if not np.allclose(raw_means,[261.67,19.63],atol=.02,rtol=0):
        raise ValueError('Released impedance axis no longer matches the audited paper aggregates')
    x=np.lib.format.open_memmap(folder/'eeg.npy',mode='w+',dtype='float32',shape=(24480,8,400))
    imp=np.lib.format.open_memmap(folder/'impedance.npy',mode='w+',dtype='float32',shape=(24480,8))
    rows=[];offset=0
    cfg=PreprocessConfig.from_dict(config['preprocess'])
    for person in range(1,103):
        raw=loadmat(args.raw/f'S{person:03d}.mat')['data']
        if raw.shape!=(8,710,2,10,12) or not np.isfinite(raw).all():raise ValueError('Unexpected original EEG shape/values')
        trials=raw.transpose(2,3,4,0,1).reshape(240,8,710)
        processed,sfreq=bandpass_and_resample(trials,250.,cfg)
        processed=normalize_trial(crop_window(processed,sfreq,.64,2.))
        processed[trials.std(-1)<=1e-12]=0
        x[offset:offset+240]=np.clip(processed,-15,15)
        for electrode in [0,1]:
            for block in range(1,11):
                values=_impedance_for(impedances,person-1,electrode,block-1)
                for target in range(12):
                    label=int(np.searchsorted(FREQUENCIES,RAW_FREQUENCIES[target]))
                    imp[offset]=values
                    rows.append({'sample_id':f'wearable_{person:03d}_{electrode}_{block:02d}_{target:02d}',
                        'subject':person,'electrode':electrode,'electrode_type':ELECTRODE_TYPES[electrode],
                        'block':block,'source_target':target+1,'label':label,'frequency_hz':float(RAW_FREQUENCIES[target])})
                    offset+=1
        if person%10==0:
            x.flush();imp.flush();print('Prepared wearable subject',person,flush=True)
            save_json(args.root/'progress.json',{'stage':'preprocessing','subjects_completed':person,'total':102,'time':time.time()})
    x.flush();imp.flush();frame=pd.DataFrame(rows);frame.to_csv(folder/'manifest.csv',index=False)
    # Audit only the five fixed source-training users; never choose mappings by test accuracy.
    t=np.arange(400)/200.;basis=np.stack([np.stack([np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t)],-1) for f in FREQUENCIES])
    q=np.linalg.qr(basis-basis.mean(1,keepdims=True))[0]
    wet=np.flatnonzero((frame.subject<=5)&(frame.electrode==1))
    projection=np.einsum('bct,ftk->bcfk',np.asarray(x[wet]),q)
    power=(projection**2).sum(-1).mean(1)
    mean=np.stack([power[frame.iloc[wet].label.to_numpy()==k].mean(0) for k in range(12)])
    winners=mean.argmax(1)
    audit={'publisher_mappings':{'electrode_order':list(ELECTRODE_TYPES),'raw_target_frequencies':RAW_FREQUENCIES.tolist(),
           'canonical_frequencies':FREQUENCIES.tolist()},'fixed_source_audit_subjects':[1,2,3,4,5],
           'fundamental_peak_indices':winners.tolist(),'fundamental_matches':int(np.sum(winners==np.arange(12))),
           'impedance_mean_by_documented_electrode':{str(e):float(np.nanmean(imp[frame.electrode.eq(e)])) for e in [0,1]},
           'unknown_reattachment_not_invented':True,'paired_conditions_not_samplewise_clean_noisy_pairs':True}
    audit['electrode_mapping_source']='https://bci.med.tsinghua.edu.cn/upload/zhufangkun/Readme.pdf'
    audit['impedance_mapping']={'raw_axis_order_adopted':list(ELECTRODE_TYPES),
        'raw_means':raw_means.tolist(),'paper_dry_wet_means':[261.67,19.63],
        'README_claim':['wet','dry'],'author_confirmation':False,
        'interpretation':'Exploratory impedance alignment from released aggregate means; block-level alignment not independently confirmed.'}
    audit['preprocessing']={'native_sfreq':250,'target_sfreq':200,'original_seconds':2.84,
                           'crop_start_seconds':.64,'crop_duration_seconds':2.,'samples':400}
    save_json(folder/'input_audit.json',audit)
    if audit['fundamental_matches']<10:raise ValueError('Publisher target mapping failed fixed-source signal sanity audit')
    save_json(folder/'complete.json',{'identity':identity,'rows':24480,'subjects':102,'shape':[24480,8,400],
                                    'raw_units':'publisher units, per-window normalized','time':time.time()})


def extract(args,d,frame):
    folder=args.root/'features';folder.mkdir(exist_ok=True)
    if not (folder/'complete.json').exists():
        import wandb
        link=json.loads((folder/'wandb.json').read_text()) if (folder/'wandb.json').exists() else {}
        run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],
            mode='online',group='20261208_wearable_conditions_v1',name='W_F0_paired_wet_dry_frozen_REVE_features',
            config={'input_channels':8,'subjects':102,'classes':12,'backbone_frozen':True},
            id=link.get('id'),resume='must' if link else None)
        save_json(folder/'wandb.json',{'id':run.id,'url':run.url})
        try:
            names=yaml.safe_load(Path('configs/data/wearable.yaml').read_text())['channel_names']
            backbone=REVEBackbone({'hf_model':'brain-bzh/reve-base','hf_positions':'brain-bzh/reve-positions',
                'freeze':True,'local_files_only':True}).to(args.device).eval().requires_grad_(False)
            keep,positions,missing=backbone._resolve_positions(names);positions=positions.to(args.device)
            if len(keep)!=8:raise ValueError('Missing wearable coordinates')
            scorer=AdaptiveFilterEvidence(FREQUENCIES.tolist()).to(args.device).eval()
            arrays={k:np.lib.format.open_memmap(folder/f'{k}.npy',mode='r+' if (folder/f'{k}.npy').exists() else 'w+',
                     dtype='float32',shape=s) for k,s in [('reve',(len(frame),8,512)),('anchor',(len(frame),12))]}
            progress=folder/'progress.json';start=json.loads(progress.read_text())['offset'] if progress.exists() else 0
            with torch.inference_mode():
                for idx in batches(np.arange(start,len(frame)),64):
                    guard_new_storage()
                    x=torch.as_tensor(np.array(d['eeg'][idx]),device=args.device)
                    valid=x.std(-1,unbiased=False)>1e-12
                    features=torch.zeros(len(idx),8,512,device=args.device)
                    patterns,inverse=torch.unique(valid,dim=0,return_inverse=True)
                    for g,pattern in enumerate(patterns):
                        selected=torch.where(inverse==g)[0];columns=torch.where(pattern)[0]
                        if not len(columns):continue
                        with torch.amp.autocast('cuda',dtype=torch.float16):
                            encoded=backbone._forward_reve(x[selected][:,columns],positions[columns][None].expand(len(selected),-1,-1))
                        tokens=extract_reve_tokens(encoded).float().reshape(len(selected),len(columns),-1,512).mean(2)
                        for j,column in enumerate(columns):features[selected,column]=tokens[:,j]
                    anchor=scorer(x)[0]
                    if not torch.isfinite(features).all() or not torch.isfinite(anchor).all():raise ValueError('Nonfinite actual-condition features')
                    arrays['reve'][idx]=features.cpu().numpy();arrays['anchor'][idx]=anchor.cpu().numpy()
                    for a in arrays.values():a.flush()
                    save_json(progress,{'offset':int(idx[-1])+1})
                    save_json(args.root/'progress.json',{'stage':'frozen_REVE_features','completed':int(idx[-1])+1,
                              'total':len(frame),'time':time.time()})
                    run.log({'features/trials':int(idx[-1])+1})
                    if int(idx[0])%1024==0:print('Wearable REVE features',int(idx[-1])+1,'/',len(frame),flush=True)
            save_json(folder/'complete.json',{'source_identity':digest(args.root/'processed/complete.json'),'time':time.time()})
        except BaseException as exc:
            save_json(folder/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
        else:run.finish()
        del backbone,scorer;torch.cuda.empty_cache()
    d['features']=np.load(folder/'reve.npy',mmap_mode='r');d['anchor']=np.load(folder/'anchor.npy',mmap_mode='r')


def statistics(d,indices):
    x=np.asarray(d['features'][indices],np.float64)
    mean=x.mean(0);std=x.std(0).clip(1e-4)
    imp=np.asarray(d['impedance'][indices],np.float64);valid=np.isfinite(imp)&(imp>0)
    logged=np.where(valid,np.log1p(np.maximum(imp,0)),np.nan)
    return (mean.astype('float32'),std.astype('float32'),
            np.nan_to_num(np.nanmean(logged,0)).astype('float32'),
            np.nan_to_num(np.nanstd(logged,0),nan=1.).clip(.01).astype('float32'))


def tensor(d,frame,idx,stats,mode,device):
    x=(np.asarray(d['features'][idx])-stats[0])/stats[1]
    x=x*(np.asarray(d['eeg'][idx]).std(-1,keepdims=True)>1e-12)
    meta=condition_features(frame,d['impedance'],idx,stats[2],stats[3],mode)
    return torch.as_tensor(np.concatenate([x,meta],-1),device=device,dtype=torch.float32)


@torch.no_grad()
def predict(model,d,frame,idx,stats,mode,device):
    model.eval()
    return np.concatenate([model(tensor(d,frame,b,stats,mode,device)).cpu().numpy() for b in batches(idx,256)])


def validation(model,d,frame,idx,stats,mode,device):
    logits=predict(model,d,frame,idx,stats,mode,device);y=frame.label.to_numpy()[idx]
    scores={e:float(np.mean(logits[frame.iloc[idx].electrode.to_numpy()==e].argmax(1)==y[frame.iloc[idx].electrode.to_numpy()==e])) for e in [0,1]}
    return float(np.mean(list(scores.values()))),scores


def fit(args,model,d,frame,parts,stats,mode,seed,folder,run,identity):
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    latest=folder/'latest.pt';bestpath=folder/'best.pt';history=[];first=1;stale=0
    if latest.exists():
        old=torch.load(latest,map_location=args.device,weights_only=True)
        if old['identity']!=identity:raise ValueError('Wearable resume identity changed')
        model.load_state_dict(old['model']);optimizer.load_state_dict(old['optimizer'])
        history=old['history'];first=old['epoch']+1;stale=old['stale'];best=old['best']
    else:
        best,_=validation(model,d,frame,parts[1],stats,mode,args.device)
        checkpoint(bestpath,{'model':model.state_dict(),'epoch':0,'identity':identity})
    people=np.unique(frame.iloc[parts[0]].subject)
    pools={(p,e,k):np.flatnonzero((frame.subject==p)&(frame.electrode==e)&(frame.label==k))
           for p in people for e in [0,1] for k in range(12)}
    for epoch in range(first,46):
        if stale>=10:break
        guard_new_storage()
        model.train();rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]));total=0.
        for step in range(32):
            chosen=rng.choice(people,4,replace=False)
            idx=np.array([rng.choice(pools[(p,e,k)]) for p in chosen for e in [0,1] for k in range(12)])
            optimizer.zero_grad(set_to_none=True)
            logits=model(tensor(d,frame,idx,stats,mode,args.device));y=torch.as_tensor(frame.label.to_numpy()[idx],device=args.device)
            loss=F.cross_entropy(logits,y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite condition loss')
            loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),3.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite condition gradient')
            optimizer.step();total+=float(loss.detach())
        score,by_type=validation(model,d,frame,parts[1],stats,mode,args.device)
        if score>best+1e-9:
            best=score;stale=0;checkpoint(bestpath,{'model':model.state_dict(),'epoch':epoch,'identity':identity})
        else:stale+=1
        row={'epoch':epoch,'train/loss':total/32,'validation/accuracy':score,
             'validation/wet_accuracy':by_type[1],'validation/dry_accuracy':by_type[0]}
        history.append(row);run.log(row);pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        checkpoint(latest,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
                           'history':history,'stale':stale,'best':best,'identity':identity})
        save_json(args.root/'progress.json',{'stage':'optimizer','method':mode,'seed':seed,**row,'time':time.time()})
        if epoch==1 or epoch%5==0:print(folder.name,json.dumps(row),flush=True)
    state=torch.load(bestpath,map_location=args.device,weights_only=True);model.load_state_dict(state['model'])
    run.summary.update({'best_epoch':state['epoch'],'epochs_completed':len(history)})
    return state['epoch']


def personal(args,model,d,frame,people,stats,mode,seed,part,selected=None):
    rows=[]
    for person in people:
        for profile in PROFILES:
            support,query=personal_indices(frame,person,profile,seed)
            y=frame.label.to_numpy()[query]
            fbcca=float(np.mean(np.asarray(d['anchor'][query]).argmax(1)==y))
            for budget in BUDGETS:
                steps=[0] if budget==0 else ([0,3,10] if selected is None else [selected[f'{profile}/{budget}']])
                if budget==0:curves={0:predict(model,d,frame,query,stats,mode,args.device)}
                else:
                    curves=supervised_curve(model,
                        lambda adapted,idx:adapted(tensor(d,frame,idx,stats,mode,args.device)),
                        lambda adapted,idx:predict(adapted,d,frame,idx,stats,mode,args.device),
                        frame.label.to_numpy(),support[:budget],query,steps=steps)
                for step,logits in curves.items():
                    rows.append({'part':part,'subject':int(person),'profile':profile,'budget':budget,'steps':step,
                        'total_personal_labels_used':budget if step else 0,
                        'new_dry_labels':budget if profile=='self_dry' and step else 0,
                        'historical_wet_labels':budget if profile=='wet_to_dry' and step else 0,
                        'query_trials':len(query),'accuracy':float(np.mean(logits.argmax(1)==y)),'fbcca_accuracy':fbcca})
        save_json(args.root/'progress.json',{'stage':'personal_'+part,'method':mode,'seed':seed,'subject':int(person),'time':time.time()})
    return pd.DataFrame(rows)


def reference(args,d,frame,parts,seed):
    folder=args.root/f'reference_s{seed}';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return
    chosen={}
    for part,idx in [('validation',parts[1]),('test',parts[2])]:
        rows=[]
        for person in np.unique(frame.iloc[idx].subject):
            for profile in PROFILES:
                support,query=personal_indices(frame,person,profile,seed)
                y=frame.label.to_numpy()[query]
                anchor=standardize_scores(torch.tensor(np.array(d['anchor'][query]))).numpy()
                for budget in BUDGETS:
                    weights=[0.] if budget<12 else ([0.,.25,.5,1.] if part=='validation' else [chosen[f'{profile}/{budget}']])
                    ts=None
                    if any(weights):
                        labs=frame.label.to_numpy()[support[:budget]]
                        templates=np.stack([np.asarray(d['eeg'][support[:budget][labs==k]]).mean(0) for k in range(12)])
                        ts=standardize_scores(torch.tensor(template_scores(d['eeg'][query],templates,args.device))).numpy()
                    for weight in weights:
                        logits=anchor if weight==0 else anchor+weight*ts
                        rows.append({'part':part,'subject':int(person),'profile':profile,'budget':budget,'weight':weight,
                                     'accuracy':float(np.mean(logits.argmax(1)==y))})
        df=pd.DataFrame(rows);df.to_csv(folder/f'{part}.csv',index=False)
        if part=='validation':
            for (profile,budget),g in df.groupby(['profile','budget']):
                chosen[f'{profile}/{budget}']=float(g.groupby('weight').accuracy.mean().idxmax())
            save_json(folder/'selection.json',{'validation_only':True,'weights':chosen})
    save_json(folder/'complete.json',{'seed':seed,'time':time.time()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true');args=p.parse_args();args.root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);prepare(args)
    if args.prepare_only:return
    args.device='cuda:0'
    if torch.cuda.device_count()!=1:raise ValueError('Exactly one selected GPU required')
    frame=pd.read_csv(args.root/'processed/manifest.csv')
    d={k:np.load(args.root/'processed'/f'{k}.npy',mmap_mode='r') for k in ['eeg','impedance']}
    extract(args,d,frame)
    import wandb
    identity={'code':digest(__file__),'model':digest('src/cfeg/wearable_conditions.py'),
              'config':digest('configs/data/wearable.yaml'),'processed':digest(args.root/'processed/complete.json'),
              'experiment_plan':digest('configs/experiments/wearable_conditions_20261208.json'),
              'hf_revisions':{name:(Path(os.environ['HF_HUB_CACHE'])/f'models--brain-bzh--{name}/refs/main').read_text().strip()
                              for name in ['reve-base','reve-positions']}}
    save_json(args.root/'study.json',{'identity':identity,'methods':MODES,'seeds':[42,123,456],
        'question':'Acquisition metadata under actual paired wet/dry changes in unseen users',
        'both_conditions_in_source_training':True,'novel_electrode_type_zero_shot':False,
        'same_person_conditions_not_simultaneous_clean_noisy_pairs':True,'reattachment_unknown':True,
        'no_sensor_installation_time_claim':True,'pretraining_overlap_not_audited':True,
        'frozen_REVE':True,'classifier_no_harmonic_score_fusion':True})
    all_results=[];all_personal=[]
    for seed in [42,123,456]:
        parts=splits(frame,seed);stats=statistics(d,parts[0]);reference(args,d,frame,parts,seed)
        for mode in MODES:
            folder=args.root/f'{mode}_s{seed}';folder.mkdir(exist_ok=True)
            if (folder/'complete.json').exists():
                old=json.loads((folder/'complete.json').read_text())
                if old['identity']!=identity:raise ValueError('Completed wearable study changed')
                all_results+=old['results'];all_personal+=old['personal'];continue
            torch.manual_seed(seed);np.random.seed(seed);model=ConditionReadout().to(args.device)
            old=json.loads((folder/'wandb.json').read_text()) if (folder/'wandb.json').exists() else {}
            run=wandb.init(entity=os.environ['WANDB_ENTITY'],project=os.environ['WANDB_PROJECT'],dir=os.environ['WANDB_DIR'],
                mode='online',group='20261208_wearable_conditions_v1',name=f'W_{mode}_s{seed}',
                config={'identity':identity,'mode':mode,'seed':seed,'trainable_parameters':sum(p.numel() for p in model.parameters())},
                id=old.get('id'),resume='must' if old else None)
            save_json(folder/'wandb.json',{'id':run.id,'url':run.url})
            split=frame.copy();split['split']='unused'
            for role,idx in zip(['train','validation','test'],parts):split.loc[idx,'split']=role
            split.to_csv(folder/'split.csv',index=False)
            np.savez(folder/'source_statistics.npz',feature_mean=stats[0],feature_std=stats[1],imp_mean=stats[2],imp_std=stats[3])
            try:
                epoch=fit(args,model,d,frame,parts,stats,mode,seed,folder,run,identity)
                logits=predict(model,d,frame,parts[2],stats,mode,args.device)
                test=frame.iloc[parts[2]].copy();test['correct']=logits.argmax(1)==test.label.to_numpy()
                test['fbcca_correct']=np.asarray(d['anchor'][parts[2]]).argmax(1)==test.label.to_numpy()
                test.to_csv(folder/'predictions.csv',index=False)
                results=[]
                for electrode,group in test.groupby('electrode_type'):
                    row={'mode':mode,'seed':seed,'electrode_type':electrode,'accuracy':float(group.correct.mean()),
                         'fbcca_accuracy':float(group.fbcca_correct.mean()),'subjects':group.subject.nunique(),'best_epoch':epoch}
                    results.append(row);run.summary[f'test/{electrode}/accuracy']=row['accuracy']
                    run.summary[f'reference/{electrode}/accuracy']=row['fbcca_accuracy']
                if mode=='type_impedance':
                    missing=[]
                    for available in ['type_impedance','electrode_type','no_condition']:
                        output=predict(model,d,frame,parts[2],stats,available,args.device)
                        correct=output.argmax(1)==test.label.to_numpy()
                        for e in [0,1]:
                            mask=test.electrode.to_numpy()==e
                            missing.append({'available_metadata':available,'electrode_type':ELECTRODE_TYPES[e],
                                            'accuracy':float(correct[mask].mean())})
                    pd.DataFrame(missing).to_csv(folder/'metadata_missing_test.csv',index=False)
                val=personal(args,model,d,frame,np.unique(frame.iloc[parts[1]].subject),stats,mode,seed,'validation')
                chosen={}
                for (profile,budget),g in val.groupby(['profile','budget']):chosen[f'{profile}/{budget}']=int(g.groupby('steps').accuracy.mean().idxmax())
                save_json(folder/'personal_selection.json',{'validation_only':True,'steps':chosen})
                val.to_csv(folder/'personal_validation.csv',index=False)
                per=personal(args,model,d,frame,np.unique(test.subject),stats,mode,seed,'test',chosen)
                per.to_csv(folder/'personal_test.csv',index=False)
                rows=per.groupby(['profile','budget']).agg(accuracy=('accuracy','mean'),
                      total_personal_labels_used=('total_personal_labels_used','mean'),new_dry_labels=('new_dry_labels','mean'),
                      historical_wet_labels=('historical_wet_labels','mean')).reset_index().to_dict('records')
                rows=[{'mode':mode,'seed':seed,**r} for r in rows]
                for row in rows:run.summary[f"personal/{row['profile']}/budget{row['budget']}/accuracy"]=row['accuracy']
                ref=pd.read_csv(args.root/f'reference_s{seed}/test.csv')
                for (profile,budget),g in ref.groupby(['profile','budget']):
                    run.summary[f'reference_personal/{profile}/budget{budget}/accuracy']=float(g.accuracy.mean())
                save_json(folder/'complete.json',{'identity':identity,'results':results,'personal':rows,'wandb_url':run.url})
                all_results+=results;all_personal+=rows
                pd.DataFrame(all_results).to_csv(args.root/'summary.csv',index=False)
                pd.DataFrame(all_personal).to_csv(args.root/'personal_summary.csv',index=False)
            except BaseException as exc:
                save_json(folder/'failure.json',{'error':repr(exc)});run.finish(exit_code=1);raise
            else:run.finish()
    save_json(args.root/'finished.json',{'complete':True,'fits':9,'time':time.time()})


if __name__=='__main__':main()
