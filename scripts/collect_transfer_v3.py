#!/usr/bin/env python3
"""Bounded public EEG acquisition; no protected datasets or agreement bypass."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import mne
import numpy as np
import pandas as pd
import requests
from scipy.signal import butter, resample_poly, sosfiltfilt
from prepare_additional_ssvep import lee, publish
from prepare_spera_corpus import digest, download, write_json, subject_partition


def used_bytes(root):
    used=0
    for path in Path(root).rglob('*'):
        try:
            if path.is_file() and not path.is_symlink():used+=path.stat().st_size
        except FileNotFoundError:continue
    return used


def budget(root, maximum_gb=200, reserve_gb=100):
    used=used_bytes(root)
    free=shutil.disk_usage(root).free
    if used>maximum_gb*1e9 or free<reserve_gb*1e9:
        raise RuntimeError(f'Storage guard: used={used/1e9:.2f} GB free={free/1e9:.2f} GB')
    return {'allocated_gb':used/1e9,'free_gb':free/1e9,'maximum_gb':maximum_gb,'reserve_gb':reserve_gb}


def kalunga(root):
    name='kalunga2016'; complete=root/'processed'/name/'complete.json'
    if complete.exists(): return
    response=requests.get('https://zenodo.org/api/records/2392979',timeout=60)
    response.raise_for_status(); record=response.json()
    files={f['key']:f for f in record['files']}
    runs=[2]*6+[3]+[2]*2+[4,2,5]
    requested=[(s,r,f'subject{s:02d}_run{r}_raw.fif') for s,n in enumerate(runs,1) for r in range(1,n+1)]
    estimated=sum(files[f]['size'] for _,_,f in requested)
    if estimated>3e9: raise RuntimeError(f'Unexpected Kalunga size: {estimated}')
    def acquire(job):
        subject,run,filename=job; entry=files[filename]
        receipt=download(entry['links']['self'],root/'raw'/name/filename)
        path=Path(receipt['path']); algorithm,expected=entry['checksum'].split(':')
        h=hashlib.new(algorithm)
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
        if h.hexdigest()!=expected:raise ValueError('Publisher checksum mismatch')
        print(f'Kalunga downloaded s{subject} run{run}',flush=True)
        return subject,run,path,receipt
    with ThreadPoolExecutor(3) as pool: acquired=list(pool.map(acquire,requested))
    windows=[]; records=[]; names=None; frequencies=[13.,17.,21.]
    # MOABB correction: raw event 4 is17Hz and raw event3 is21Hz; rest is excluded.
    mapping={2:13.,4:17.,3:21.}
    for subject,run,path,receipt in sorted(acquired):
        raw=mne.io.read_raw_fif(path,preload=True,verbose='ERROR')
        events=mne.find_events(raw,shortest_event=1,verbose='ERROR')
        picks=mne.pick_types(raw.info,eeg=True,stim=False,exclude=[])
        current=[raw.ch_names[i] for i in picks]
        if names is None:names=current
        if names!=current:raise ValueError('Kalunga montage changed')
        rate=float(raw.info['sfreq']); x=raw.get_data(picks=picks)
        x=sosfiltfilt(butter(4,[3,min(90,rate/2-1)],fs=rate,btype='bandpass',output='sos'),x,axis=-1)
        from math import gcd
        div=gcd(int(rate),200); x=resample_poly(x,200//div,int(rate)//div,axis=-1)
        for trial,event in enumerate(events):
            if event[2] not in mapping:continue
            start=round(((int(event[0])-raw.first_samp)/rate+2.)*200)
            value=x[:,start:start+400]
            if value.shape!=(len(names),400) or not np.isfinite(value).all():raise ValueError('Invalid Kalunga window')
            scale=value.std(-1,keepdims=True)
            if (scale<1e-12).any():raise ValueError('Flat Kalunga EEG')
            windows.append(np.clip((value-value.mean(-1,keepdims=True))/scale,-15,15)[None].astype(np.float32))
            freq=mapping[int(event[2])]
            records.append({'sample_id':f'{name}_s{subject}_run{run}_t{trial}','dataset_id':name,
                'subject_id':subject,'session_id':run,'label':frequencies.index(freq),
                'frequency_hz':freq,'source_file':str(path),'trial_id':trial,'source_class_index':int(event[2])})
    publish(root,name,names,frequencies,windows,records,{'url':'https://zenodo.org/records/2392979',
        'license':'CC-BY-4.0','subjects':list(range(1,13)),'rest_excluded':True,
        'event_mapping':mapping,'publisher_checksums_verified':True,'start_after_event_sec':2.,
        'session_policy':'different recording files; separate calendar days not verified',
        'raw_files':[receipt for _,_,_,receipt in acquired]})
    # Override generic publication text with this dataset's actual timing.
    meta_path=complete.parent/'metadata.json'; meta=json.loads(meta_path.read_text())
    meta['window_start_after_stimulus_sec']=2.;write_json(meta_path,meta)
    state=json.loads(complete.read_text());state['sha256']['metadata.json']=digest(meta_path);write_json(complete,state)


def finalize_bnci_layout(root):
    """Add deterministic subject arrays to earlier in-flight collection output."""
    out=root/'processed'/'bnci2014_001';marker=out/'complete.json'
    state=json.loads(marker.read_text())
    for name,expected in state['sha256'].items():
        if digest(out/name)!=expected:raise ValueError(f'BNCI processed file changed: {name}')
    frame=pd.read_csv(out/'manifest.csv');x=np.load(out/'eeg.npy',mmap_mode='r')
    if len(frame)!=len(x) or frame.sample_id.duplicated().any():raise ValueError('Invalid BNCI manifest')
    np.testing.assert_array_equal(frame.label,np.load(out/'labels.npy'))
    if not np.array_equal(np.unique(frame.label),np.arange(4)):raise ValueError('BNCI classes changed')
    partitions,_=subject_partition(frame.subject_id)
    for name,value in [('subjects',frame.subject_id.to_numpy(np.int64)),('split',frame.subject_id.map(partitions).to_numpy(np.int64))]:
        target=out/f'{name}.npy'
        if target.exists():np.testing.assert_array_equal(np.load(target),value)
        else:np.save(target,value)
    state['sha256']={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'}
    state['subject_split_seed']=20261013;write_json(marker,state)


def bnci(root):
    """Separate MI benchmark. Its labels are never mixed with SSVEP frequencies."""
    name='bnci2014_001';out=root/'processed'/name
    if (out/'complete.json').exists():
        finalize_bnci_layout(root);return
    from moabb.datasets import BNCI2014_001
    from moabb.datasets.base import CacheConfig
    rawroot=root/'raw'/'moabb';rawroot.mkdir(parents=True,exist_ok=True)
    os.environ['MNE_DATA']=str(rawroot);os.environ['MNE_DATASETS_BNCI_PATH']=str(rawroot)
    ds=BNCI2014_001(); windows=[];records=[];names=None
    cache=CacheConfig(use=False,save_raw=False,save_epochs=False,save_array=False)
    for subject in ds.subject_list:
        ds.data_path(subject,path=str(rawroot),update_path=False)
        data=ds.get_data(subjects=[subject],cache_config=cache)
        for session,runs in data[subject].items():
            for run,raw in runs.items():
                events=mne.find_events(raw,shortest_event=1,verbose='ERROR')
                picks=mne.pick_types(raw.info,eeg=True,stim=False,exclude=[])
                current=[raw.ch_names[i] for i in picks]
                if names is None:names=current
                if names!=current:raise ValueError('BNCI montage changed')
                rate=float(raw.info['sfreq']);x=raw.get_data(picks=picks)
                from math import gcd
                x=sosfiltfilt(butter(4,[.5,75],fs=rate,btype='bandpass',output='sos'),x,axis=-1)
                div=gcd(int(rate),200);x=resample_poly(x,200//div,int(rate)//div,axis=-1)
                for trial,event in enumerate(events):
                    if event[2] not in ds.event_id.values():continue
                    start=round(((int(event[0])-raw.first_samp)/rate+2)*200);value=x[:,start:start+800]
                    if value.shape!=(len(names),800) or not np.isfinite(value).all():raise ValueError('Invalid MI trial')
                    scale=value.std(-1,keepdims=True)
                    if (scale<1e-12).any():raise ValueError('Flat MI EEG')
                    windows.append(np.clip((value-value.mean(-1,keepdims=True))/scale,-15,15)[None].astype(np.float32))
                    records.append({'sample_id':f'{name}_s{subject}_{session}_{run}_{trial}',
                        'subject_id':subject,'session_id':str(session),'run_id':str(run),'label':int(event[2])-1})
        print(f'BNCI processed subject={subject}',flush=True)
    out.mkdir(parents=True,exist_ok=True);x=np.concatenate(windows);frame=pd.DataFrame(records)
    partitions,_=subject_partition(frame.subject_id)
    np.save(out/'eeg.npy',x);np.save(out/'labels.npy',frame.label.to_numpy(np.int64))
    np.save(out/'subjects.npy',frame.subject_id.to_numpy(np.int64))
    np.save(out/'split.npy',frame.subject_id.map(partitions).to_numpy(np.int64))
    frame.to_csv(out/'manifest.csv',index=False)
    locations=mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos'];lookup={k.upper():v for k,v in locations.items()}
    coords=np.asarray([lookup[c.upper()] for c in names],np.float32);np.save(out/'coords.npy',coords)
    write_json(out/'metadata.json',{'dataset':name,'sfreq':200,'channel_names':names,'n_classes':4,
        'labels':ds.event_id,'window_seconds':4,'offset_seconds':2.,'task':'motor imagery; separate benchmark only',
        'source':'https://bnci-horizon-2020.eu/database/data-sets','subjects':list(range(1,10))})
    write_json(out/'complete.json',{'complete':True,'shape':list(x.shape),
        'sha256':{p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'}})


def dong(root):
    """All59 semi-dry-electrode SSVEP participants, native frequency labels."""
    from scipy.io import loadmat
    from prepare_additional_ssvep import normalized_window
    name='dong2023'
    if (root/'processed'/name/'complete.json').exists():return
    response=requests.get('https://zenodo.org/api/records/18847318',timeout=60)
    response.raise_for_status();record=response.json();files={f['key']:f for f in record['files']}
    if sum(files[f'S{s}.mat']['size'] for s in range(1,60))>2e9:raise RuntimeError('Unexpected Dong download size')
    def acquire(s):
        entry=files[f'S{s}.mat'];receipt=download(entry['links']['self'],root/'raw'/name/f'S{s}.mat')
        path=Path(receipt['path']);algorithm,expected=entry['checksum'].split(':');h=hashlib.new(algorithm)
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
        if h.hexdigest()!=expected:raise ValueError('Dong publisher checksum mismatch')
        return s,path,receipt
    with ThreadPoolExecutor(4) as pool:acquired=list(pool.map(acquire,range(1,60)))
    names=['POz','PO3','PO4','PO7','PO8','Oz','O1','O2'];frequencies=[round(8+.2*i,1) for i in range(40)]
    windows=[];records=[]
    for subject,path,receipt in sorted(acquired):
        eeg=loadmat(path)['eegdata']
        if eeg.shape!=(8,1250,40,4):raise ValueError(f'Dong shape mismatch: {eeg.shape}')
        for label,frequency in enumerate(frequencies):
            windows.append(normalized_window(eeg[:,:,label,:].transpose(2,0,1),250,.5+.14))
            for block in range(4):records.append({'sample_id':f'{name}_s{subject}_f{label}_b{block}',
                'dataset_id':name,'subject_id':subject,'session_id':1,'label':label,'frequency_hz':frequency,
                'source_file':str(path),'trial_id':block,'source_class_index':label+1})
        print(f'Dong processed subject={subject}',flush=True)
    publish(root,name,names,frequencies,windows,records,{'url':'https://zenodo.org/records/18847318',
        'subjects':list(range(1,60)),'publisher_checksums_verified':True,'raw_sampling_hz':250,
        'stimulus_offset_in_raw_seconds':.5,'electrodes':'semi-dry pre-gelled, Neuracle NeuSenW',
        'frequency_mapping_source':'MOABB Dong2023 author distribution; target axis8..15.8 step.2',
        'license':record['metadata'].get('license'),'raw_files':[r for _,_,r in acquired]})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--reuse-root',type=Path,required=True)
    parser.add_argument('--datasets',nargs='+',choices=['lee2019_ssvep','kalunga2016','dong2023','bnci2014_001'],
        default=['lee2019_ssvep','kalunga2016','dong2023','bnci2014_001'])
    args=parser.parse_args();args.root.mkdir(parents=True,exist_ok=True)
    write_json(args.root/'acquisition_plan.json',{'lee_subjects':list(range(1,55)),
        'additional':['kalunga2016','dong2023','bnci2014_001'],'maximum_new_storage_gb':200,'minimum_free_gb':100,
        'estimated_raw_gb':65,'reserved_processing_cache_gb':50,'restricted_data':'never auto-acquired'})
    actions={'lee2019_ssvep':lambda:lee(args.root,list(range(1,55)),4,args.reuse_root),
        'kalunga2016':lambda:kalunga(args.root),'dong2023':lambda:dong(args.root),'bnci2014_001':lambda:bnci(args.root)}
    stages=[(name,actions[name]) for name in args.datasets]
    errors=[]
    for name,action in stages:
        try:
            write_json(args.root/'progress.json',{'stage':'acquisition','dataset':name,**budget(args.root.parent)})
            action();budget(args.root.parent)
        except Exception as exc:
            errors.append({'dataset':name,'error':repr(exc)})
            write_json(args.root/f'{name}_failure.json',{'error':repr(exc),'time':time.time()})
            print(f'ACQUISITION FAILED {name}: {exc!r}',flush=True)
    marker='collection_complete.json' if len(args.datasets)==4 else 'collection_'+'_'.join(args.datasets)+'.json'
    write_json(args.root/marker,{'complete':not errors,'errors':errors,'datasets':args.datasets,
        'finished_unix':time.time(),**budget(args.root.parent)})
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
