#!/usr/bin/env python3
"""Public SSVEP acquisition: author-pinned Nakanishi and a bounded OpenBMI subset."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

import mne
import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt
from prepare_spera_corpus import download, digest, write_json

NAKA_REPO = 'https://api.github.com/repos/mnakanishi/12JFPM_SSVEP'
LEE_BASE = 'https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542'
NAKA_FREQUENCIES = [9.25,11.25,13.25,9.75,11.75,13.75,10.25,12.25,14.25,10.75,12.75,14.75]
NAKA_NAMES = ['PO7','PO3','POz','PO4','PO8','O1','Oz','O2']


def normalized_window(signal, sfreq, start):
    if not np.isfinite(signal).all():
        raise ValueError('Nonfinite raw signal')
    filtered = sosfiltfilt(butter(4,[3,min(90,sfreq/2-1)],fs=sfreq,btype='bandpass',output='sos'),signal,axis=-1)
    divisor = math.gcd(int(sfreq),200)
    converted = resample_poly(filtered,200//divisor,int(sfreq)//divisor,axis=-1)
    offset = int(round(start*200))
    x = converted[...,offset:offset+400]
    if x.shape[-1] != 400:
        raise ValueError('Incomplete 2 second window')
    scale = x.std(-1,keepdims=True)
    if (scale<1e-12).any():
        raise ValueError('Flat EEG channel')
    return np.clip((x-x.mean(-1,keepdims=True))/scale,-15,15).astype(np.float32)


def publish(root,name,ch_names,frequencies,x,records,provenance):
    out = root/'processed'/name
    out.mkdir(parents=True,exist_ok=True)
    locations=mne.channels.make_standard_montage('standard_1005').get_positions()['ch_pos']
    lookup={k.upper():v for k,v in locations.items()}
    coords=np.asarray([lookup[ch.upper()] for ch in ch_names],np.float32)
    signal=np.concatenate(x)
    manifest=pd.DataFrame(records)
    if len(signal)!=len(manifest) or manifest.sample_id.duplicated().any() or not np.isfinite(signal).all():
        raise ValueError('Signal/manifest validation failed')
    np.save(out/'eeg.npy',signal)
    np.save(out/'labels.npy',manifest.label.to_numpy(np.int64))
    np.save(out/'subjects.npy',manifest.subject_id.to_numpy(np.int64))
    np.save(out/'sessions.npy',manifest.session_id.to_numpy(np.int64))
    np.save(out/'coords.npy',coords)
    if provenance.get('flat_channel_policy') == 'zero_and_mask':
        valid = signal.std(-1) >= 1e-12
        np.save(out/'channel_valid.npy', valid)
        write_json(out/'channel_quality.json', {
            'policy': 'Keep trials; flat channels are zero, never amplified or reconstructed',
            'invalid_trial_channels': int((~valid).sum()),
            'affected_trials': int((~valid).any(1).sum()),
            'invalid_by_channel': {name: int((~valid[:, i]).sum())
                                   for i, name in enumerate(ch_names) if (~valid[:, i]).any()},
        })
    manifest.to_csv(out/'manifest.csv',index=False)
    metadata={'dataset':name,'sfreq':200,'window_seconds':2,'channel_names':ch_names,
              'frequencies':frequencies,'n_classes':len(frequencies),'n_subjects':manifest.subject_id.nunique(),
              'preprocessing':'Butterworth4 3-90 Hz at native rate; polyphase200Hz; 2s; per-trial zscore clip15',
              'provenance':provenance,'window_start_after_stimulus_sec':0.14,
              'no_population_normalization':True,'offline_labeled_runs_only':True}
    write_json(out/'metadata.json',metadata)
    checks={p.name:digest(p) for p in out.iterdir() if p.suffix in {'.npy','.csv','.json'} and p.name!='complete.json'}
    write_json(out/'complete.json',{'shape':list(signal.shape),'sha256':checks,'complete':True,'finished_unix':time.time()})
    print(f'READY {name} {signal.shape} subjects={metadata["n_subjects"]}',flush=True)


def naka(root):
    name='nakanishi2015'
    if (root/'processed'/name/'complete.json').exists(): return
    response=requests.get(NAKA_REPO+'/commits/master',timeout=30); response.raise_for_status()
    revision=response.json()['sha']
    response=requests.get(NAKA_REPO+'/contents/data',params={'ref':revision},timeout=30); response.raise_for_status()
    entries={e['name']:e for e in response.json()}
    def acquire(subject):
        filename=f's{subject}.mat'; entry=entries[filename]
        path=root/'raw'/name/filename
        receipt=download(f'https://raw.githubusercontent.com/mnakanishi/12JFPM_SSVEP/{revision}/data/{filename}',path)
        blob=hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''): blob.update(block)
        if blob.hexdigest()!=entry['sha']: raise ValueError('Author Git blob checksum mismatch')
        return subject,path,receipt
    with ThreadPoolExecutor(4) as pool: acquired=list(pool.map(acquire,range(1,11)))
    frequencies=sorted(NAKA_FREQUENCIES)
    windows,records=[],[]
    for subject,path,receipt in sorted(acquired):
        eeg=loadmat(path)['eeg']
        if eeg.shape!=(12,8,1114,15): raise ValueError(f'Unexpected raw shape {eeg.shape}')
        for original,frequency in enumerate(NAKA_FREQUENCIES):
            trials=eeg[original].transpose(2,0,1)
            # Author README: stimulus starts at sample39 (0.15 s prestimulus).
            windows.append(normalized_window(trials,256,0.15+0.14))
            for trial in range(len(trials)):
                records.append({'sample_id':f'{name}_s{subject}_f{original}_r{trial}', 'dataset_id':name,
                    'subject_id':subject,'session_id':1,'label':frequencies.index(frequency),
                    'frequency_hz':frequency,'source_file':str(path),'trial_id':trial,'source_class_index':original})
    publish(root,name,NAKA_NAMES,frequencies,windows,records,{'url':'https://github.com/mnakanishi/12JFPM_SSVEP',
        'revision':revision,'subjects':list(range(1,11)),'publisher_git_blob_verified':True,
        'moabb_difference':'author distribution includes s10; installed MOABB enumerates only1..9; all10 raw shapes checked',
        'raw_files':[{**r,'subject':s} for s,p,r in acquired]})


def normalize_lee_trial(window, raw_window=None, flat_policy='error'):
    """Keep missing channels explicit, without inventing EEG or amplifying zeros."""
    if flat_policy not in ('error', 'zero_and_mask'):
        raise ValueError('Unknown flat-channel policy')
    if not np.isfinite(window).all():
        raise ValueError('Nonfinite Lee trial')
    scale = window.std(-1, keepdims=True)
    valid = scale[:, 0] >= 1e-12
    if raw_window is not None:
        valid &= raw_window.std(-1) >= 1e-12
    if not valid.all() and flat_policy == 'error':
        raise ValueError('Flat Lee channel')
    output = np.zeros(window.shape, np.float32)
    output[valid] = np.clip((window[valid] - window[valid].mean(-1, keepdims=True)) /
                            scale[valid], -15, 15).astype(np.float32)
    return output


def lee(root,subjects,workers,reuse_root=None,minimum_free_gb=100,
        extra_reuse_roots=(),flat_policy='error',offline_only=False):
    name='lee2019_ssvep'
    if (root/'processed'/name/'complete.json').exists(): return
    jobs=[(subject,session) for subject in subjects for session in [1,2]]
    def acquire(job):
        subject,session=job
        filename=f'sess{session:02d}_subj{subject:02d}_EEG_SSVEP.mat'
        url=f'{LEE_BASE}/session{session}/s{subject}/{filename}'
        path=root/'raw'/name/filename
        reusable_roots=([reuse_root] if reuse_root is not None else [])+list(extra_reuse_roots)
        for reusable_root in reusable_roots:
            reusable=Path(reusable_root)/'raw'/name/filename
            if reusable.is_file() and reusable.with_suffix('.mat.download.json').is_file():
                path=reusable
                break
        if offline_only and not (path.is_file() and path.with_suffix('.mat.download.json').is_file()):
            raise FileNotFoundError(f'Offline raw file/receipt missing: {filename}')
        receipt=download(url,path,minimum_gb=minimum_free_gb)
        print(f'Lee downloaded subject={subject} session={session}',flush=True)
        return subject,session,path,receipt
    with ThreadPoolExecutor(workers) as pool: acquired=list(pool.map(acquire,jobs))
    frequencies=sorted([12.0,8.57,6.67,5.45]); expected={'up':(1,12.0),'left':(2,8.57),'right':(3,6.67),'down':(4,5.45)}
    windows,records=[],[]; names=None
    for subject,session,path,receipt in sorted(acquired):
        data=loadmat(path,variable_names=['EEG_SSVEP_train'])['EEG_SSVEP_train'][0,0]
        sfreq=float(data['fs'].item())
        current=[str(np.squeeze(c).item()) for c in np.ravel(data['chan'])]
        if names is None: names=current
        if names!=current or len(names)!=62: raise ValueError('Lee montage changed')
        mapping={str(c.item()).lower():int(v.item()) for v,c in data['class']}
        if mapping!={k:v[0] for k,v in expected.items()}: raise ValueError(f'Unexpected Lee class mapping {mapping}')
        raw_signal=data['x'].T
        signal=raw_signal
        if signal.shape[0]!=62: raise ValueError('Expected62 EEG channels, exclude EMG')
        # Filter continuous data once, then extract cues. Match MOABB event indexing.
        signal=sosfiltfilt(butter(4,[3,90],fs=sfreq,btype='bandpass',output='sos'),signal,axis=-1)
        divisor=math.gcd(int(sfreq),200); signal=resample_poly(signal,200//divisor,int(sfreq)//divisor,axis=-1)
        labels=data['y_dec'].ravel().astype(int); starts=data['t'].ravel().astype(int)
        if len(labels)!=100 or len(starts)!=100: raise ValueError('Expected100 offline labeled trials')
        for trial,(onset,class_id) in enumerate(zip(starts,labels)):
            start=int(round((onset/sfreq+.14)*200)); window=signal[:,start:start+400]
            if window.shape!=(62,400) or not np.isfinite(window).all(): raise ValueError('Incomplete Lee trial')
            raw_start=int(round(onset+.14*sfreq))
            raw_window=raw_signal[:,raw_start:raw_start+int(round(2*sfreq))]
            if raw_window.shape[-1]!=int(round(2*sfreq)):
                raise ValueError('Incomplete native Lee trial')
            windows.append(normalize_lee_trial(window,raw_window,flat_policy)[None])
            frequency=next(v[1] for v in expected.values() if v[0]==class_id)
            records.append({'sample_id':f'{name}_s{subject}_sess{session}_r{trial}','dataset_id':name,
                'subject_id':subject,'session_id':session,'label':frequencies.index(frequency),'frequency_hz':frequency,
                'source_file':str(path),'trial_id':trial,'source_class_index':int(class_id)})
        print(f'Lee processed subject={subject} session={session}',flush=True)
    publish(root,name,names,frequencies,windows,records,{'url':'https://doi.org/10.5524/100542',
        'download_base':LEE_BASE,'subjects':subjects,'sessions':[1,2],'license':'CC0',
        'selection':'all 54 published subjects' if subjects==list(range(1,55)) else 'explicit subject subset selected before scores',
        'checksums':'local SHA256 receipts; publisher SHA256 not supplied',
        'raw_files':[{**r,'subject':s,'session':ss} for s,ss,p,r in acquired],
        **({'flat_channel_policy':flat_policy} if flat_policy!='error' else {})})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args(); args.root.mkdir(parents=True,exist_ok=True)
    subjects=sorted(np.random.default_rng(20261013).choice(np.arange(1,55),6,replace=False).tolist())
    write_json(args.root/'acquisition_plan.json',{'datasets':['nakanishi2015','lee2019_ssvep'],
        'lee_subjects':subjects,'raw_estimate_gb':8,'minimum_free_gb':100,'seed':20261013})
    naka(args.root)
    lee(args.root,subjects,args.workers)
    write_json(args.root/'collection_complete.json',{'complete':True,'finished_unix':time.time()})


if __name__=='__main__': main()
