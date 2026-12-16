"""Small supervised personal updates with an immutable, disjoint query set."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from cfeg.multidataset_calibration import calibration_partition


def fixed_partition(labels, sessions, seed, temporal=False, onsets=None):
    labels=np.asarray(labels);sessions=np.asarray(sessions)
    if not temporal:return calibration_partition(labels,sessions,seed)
    if onsets is None:raise ValueError('Temporal partition requires onset times')
    onsets=np.asarray(onsets);rng=np.random.default_rng(seed)
    support=[[],[]];query=[]
    for label in np.unique(labels):
        indices=np.flatnonzero(labels==label)
        order=indices[np.argsort(onsets[indices],kind='stable')]
        # Early support and later-half query, with an unused temporal gap.
        early=order[:max(2,len(order)//3)]
        later=order[max(len(early)+1,len(order)//2):]
        if len(early)<2 or not len(later):raise ValueError('Insufficient separated temporal support/query')
        chosen=rng.permutation(early)[:2]
        for k,index in enumerate(chosen):support[k].append(index)
        query.extend(later)
    support=np.asarray(support,int);query=np.asarray(query,int)
    if set(support.ravel())&set(query):raise ValueError('Personal support/query overlap')
    return support,query


def accuracy(labels, scores):
    labels=np.asarray(labels);pred=np.asarray(scores).argmax(-1)
    if not len(labels):raise ValueError('Empty evaluation')
    return {'accuracy':float(np.mean(labels==pred)),
            'balanced_accuracy':float(np.mean([np.mean(pred[labels==c]==c) for c in np.unique(labels)]))}


def supervised_curve(model, support_forward, query_predict, labels, support, query,
                     steps=(0,5,20), learning_rate=.0003, proximity=.01):
    """The update callback can read support rows only; query labels are not inputs."""
    support=np.asarray(support,int);query=np.asarray(query,int)
    if set(support)&set(query):raise ValueError('Cannot adapt on query examples')
    steps=sorted(set(int(v) for v in steps))
    if not steps or steps[0]<0:raise ValueError('Nonnegative step candidates required')
    adapted=copy.deepcopy(model)
    trainable=[p for p in adapted.parameters() if p.requires_grad]
    initial=[p.detach().clone() for p in trainable]
    optimizer=torch.optim.AdamW(trainable,lr=learning_rate,weight_decay=.01)
    device=trainable[0].device
    y=torch.as_tensor(np.asarray(labels)[support],dtype=torch.long,device=device)
    output={}
    for step in range(steps[-1]+1):
        if step in steps:output[step]=query_predict(adapted,query)
        if step==steps[-1]:break
        adapted.train();optimizer.zero_grad(set_to_none=True)
        logits=support_forward(adapted,support)
        loss=F.cross_entropy(logits,y)+proximity*sum((p-a).square().mean() for p,a in zip(trainable,initial))
        if not torch.isfinite(loss):raise ValueError('Nonfinite personal adaptation loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(trainable,1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite personal adaptation gradient')
        optimizer.step()
    return output


def select_steps(frame):
    """Call with validation rows only; ties prefer fewer personal updates."""
    if not len(frame) or not frame.part.eq('validation').all():
        raise ValueError('Personal step selection requires validation-only rows')
    result={}
    for k,group in frame.groupby('k'):
        scores=group.groupby(['steps','dataset','condition']).balanced_accuracy.mean().groupby('steps').mean()
        best=float(scores.max())
        result[int(k)]=int(min(scores.index[np.isclose(scores,best,rtol=0,atol=1e-12)]))
    return result
