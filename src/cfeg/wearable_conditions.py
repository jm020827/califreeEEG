"""Actual wet/dry condition controls; no fabricated contact/reattachment labels."""
import numpy as np
import torch
from torch import nn

MODES=('no_condition','electrode_type','type_impedance')
RAW_FREQUENCIES=np.array([9.25,11.25,13.25,9.75,11.75,13.75,10.25,12.25,14.25,10.75,12.75,14.75])
FREQUENCIES=np.sort(RAW_FREQUENCIES)
BUDGETS=(0,5,12,24)
PROFILES=('self_wet','self_dry','wet_to_dry')
ELECTRODE_TYPES=('dry','wet')


class ConditionReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Linear(8*512,12)
        self.adapter=nn.Sequential(nn.Linear(512,64),nn.GELU(),nn.Linear(64,512))
        self.gate=nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,512))
        nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)

    def forward(self,x):
        features=x[...,:512];meta=x[...,512:]
        adapted=features+self.adapter(features)*(2*self.gate(meta).sigmoid())
        return self.head(adapted.flatten(1))


def splits(frame,seed):
    """Pin the five predeclared label-audit subjects to source training."""
    people=np.unique(frame.subject.to_numpy())
    audit=np.array([1,2,3,4,5])
    if not set(audit).issubset(people):raise ValueError('Missing fixed audit subjects')
    order=np.random.default_rng(seed).permutation(np.setdiff1d(people,audit))
    groups=[np.r_[audit,order[40:]],order[20:40],order[:20]]
    result=[np.flatnonzero(frame.subject.isin(p)) for p in groups]
    if len(people)!=102 or [len(p) for p in groups]!=[62,20,20]:raise ValueError('Unexpected user split')
    return result


def personal_indices(frame,person,profile,seed):
    if profile not in PROFILES:raise ValueError('Unknown personal protocol')
    target=1 if profile=='self_wet' else 0
    support_type=1 if profile in ['self_wet','wet_to_dry'] else 0
    support=[];rng=np.random.default_rng(seed+int(person)*997)
    for block in [1,2]:
        for label in rng.permutation(12):
            indices=np.flatnonzero((frame.subject==person)&(frame.electrode==support_type)&
                                  (frame.block==block)&(frame.label==label))
            if len(indices)!=1:raise ValueError('Missing unique scheduled support')
            support.append(indices[0])
    query=np.flatnonzero((frame.subject==person)&(frame.electrode==target)&(frame.block>=3))
    if len(query)!=96 or set(support)&set(query):raise ValueError('Invalid fixed query')
    return np.array(support),query


def condition_features(frame,impedance,idx,mean,std,mode):
    if mode not in MODES:raise ValueError('Unknown acquisition condition control')
    result=np.zeros((len(idx),8,4),np.float32)
    if mode=='no_condition':return result
    electrode=frame.electrode.to_numpy()[idx]
    result[:,:,0]=(electrode==0)[:,None];result[:,:,1]=(electrode==1)[:,None]
    if mode=='type_impedance':
        values=np.asarray(impedance[idx]);valid=np.isfinite(values)&(values>0)
        scaled=(np.log1p(np.where(valid,values,0))-mean)/std
        result[:,:,2]=np.where(valid,scaled,0);result[:,:,3]=valid
    return result
