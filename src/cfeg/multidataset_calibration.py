"""Frequency-conditioned, channel-shared adapters for calibration-free SSVEP."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from scipy import signal
from cfeg.channel_evidence import FilterBankEvidence, quality_features, standardize_scores

PROJECT_OCCIPITAL = ['PZ','PO3','PO4','POZ','PO7','O1','OZ','O2']


def posterior_indices(names):
    names=[name.upper() for name in names]
    if len(names)!=len(set(names)): raise ValueError('Duplicate channel names')
    if all(name in names for name in PROJECT_OCCIPITAL):
        return [names.index(name) for name in PROJECT_OCCIPITAL]
    result=[i for i,name in enumerate(names) if name.startswith(('PO','O')) or name=='PZ']
    if len(result)<3: raise ValueError('Too few posterior EEG channels')
    return result


class AdaptiveFilterEvidence(FilterBankEvidence):
    def __init__(self,frequencies):
        super().__init__(frequencies)
        if min(frequencies)<8:
            base=max(2.0,min(frequencies)-1.0)
            self.banks=[]
            for i in range(5):
                lower=base+8*i
                order,critical=signal.cheb1ord([lower,90],[max(.5,lower-2),99],3,40,fs=200)
                self.banks.append(signal.cheby1(order,.5,critical,btype='bandpass',fs=200,output='sos'))


def local_quality(evidence):
    values=quality_features(evidence).reshape(len(evidence),evidence.shape[1],8)
    values[:,:,6]/=np.log(evidence.shape[-1])
    return values


class LocalChannelAdapter(nn.Module):
    """A shared scorer works with variable electrode order/count and class count."""
    def __init__(self,features=40,hidden=32,correction=.5):
        super().__init__()
        self.correction=correction
        self.network=nn.Sequential(nn.Linear(features,hidden),nn.Tanh(),nn.Linear(hidden,1,bias=False))
        nn.init.zeros_(self.network[-1].weight)

    def forward(self,anchor,evidence,features):
        if evidence.shape[:2]!=features.shape[:2] or evidence.shape[0]!=anchor.shape[0]:
            raise ValueError('Channel axis does not match')
        weights=self.network(features).squeeze(-1).softmax(1)
        normalized=standardize_scores(evidence)
        delta=(weights[:,:,None]*normalized).sum(1)-normalized.mean(1)
        return standardize_scores(anchor)+self.correction*delta


def subject_split(subjects,seed):
    unique=np.unique(subjects)
    if len(unique)<5: raise ValueError('Need at least five subjects for subject-held study')
    order=np.random.default_rng(seed).permutation(unique)
    nval=max(1,int(len(order)*.2)); ntest=max(2,int(len(order)*.2))
    groups=[order[nval+ntest:],order[ntest:nval+ntest],order[:ntest]]
    result=[np.flatnonzero(np.isin(subjects,group)) for group in groups]
    if any(not len(x) for x in result): raise ValueError('Empty subject split')
    return result


def calibration_partition(labels,sessions,seed):
    """Two nested supports/class; second-session query when available."""
    rng=np.random.default_rng(seed)
    unique=np.unique(sessions)
    support_pool=np.flatnonzero(sessions==unique[0]) if len(unique)>1 else np.arange(len(labels))
    support=[[],[]]
    for label in np.unique(labels):
        candidates=support_pool[labels[support_pool]==label]
        if len(candidates)<3: raise ValueError('Not enough support/query trials per class')
        chosen=rng.permutation(candidates)[:2]
        for k,index in enumerate(chosen): support[k].append(index)
    support=np.asarray(support,int)
    query=np.flatnonzero(sessions==unique[-1]) if len(unique)>1 else np.setdiff1d(np.arange(len(labels)),support.ravel())
    if set(query)&set(support.ravel()) or not np.array_equal(np.unique(labels[query]),np.unique(labels)):
        raise ValueError('Invalid calibration query')
    return support,query


def matched_noise(x,indices,posterior,view,seed):
    """Raw EEG corruption shared by the spectral and foundation-model branches."""
    if view not in ['clean','gaussian','channel']: raise ValueError('Unknown noise view')
    x=np.asarray(x,np.float32); result=x.copy()
    if view=='clean': return result
    for i,index in enumerate(indices):
        rng=np.random.default_rng(np.random.SeedSequence([seed,int(index)]))
        noise=rng.standard_normal(x[i].shape).astype(np.float32)
        noise-=noise.mean(-1,keepdims=True)
        noise/=np.sqrt(np.mean(noise**2,axis=-1,keepdims=True)).clip(1e-12)
        rms=np.sqrt(np.mean(x[i]**2,axis=-1,keepdims=True))
        ratio=np.full((x.shape[1],1),10**(-10/20) if view=='gaussian' else .1,np.float32)
        if view=='channel': ratio[int(rng.choice(posterior))]=10**(5/20)
        result[i]+=noise*rms*ratio
    # Reapply the deployed per-window preprocessing. Both signal and noise share
    # the scale, preserving their SNR while removing an artificial variance cue.
    result-=result.mean(-1,keepdims=True)
    result/=result.std(-1,keepdims=True).clip(1e-12)
    return np.clip(result,-15,15)
