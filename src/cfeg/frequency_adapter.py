"""Candidate-conditioned harmonic adapters; no dataset/class-ID embedding.

Unlike a positive channel mixture with a small fixed correction, this decoder
can learn nonlinear candidate scores and harmonic-specific channel reliability.
All parameters are shared across channels, candidate frequencies and datasets.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from cfeg.channel_evidence import standardize_scores


class HarmonicFeatures(nn.Module):
    """Label-free target/sideband power and half-window phase stability."""
    def __init__(self,frequencies,n_times=400,sfreq=200,harmonics=5):
        super().__init__()
        t=torch.arange(n_times,dtype=torch.float64)/sfreq
        f=torch.tensor(frequencies,dtype=torch.float64)[:,None]*torch.arange(1,harmonics+1,dtype=torch.float64)
        valid=(f>=2)&(f<=90)
        bases=[]
        for offset in [0.,-1.,1.]:
            phase=2*torch.pi*(f+offset)[...,None]*t
            a=torch.stack([phase.cos(),phase.sin()],-1)
            a=a-a.mean(-2,keepdim=True)
            q,_=torch.linalg.qr(a,mode='reduced')
            bases.append(q)
        self.register_buffer('basis',torch.stack(bases).float())
        self.register_buffer('phase',torch.exp(-2j*torch.pi*f[...,None]*t).to(torch.complex64))
        self.register_buffer('valid',valid)

    @torch.no_grad()
    def forward(self,x):
        x=x.float()-x.float().mean(-1,keepdim=True)
        energy=x.square().sum(-1).clamp_min(1e-10)
        projection=torch.einsum('bct,ofhtk->bcofhk',x,self.basis)
        power=projection.square().sum(-1)/energy[:,:,None,None,None]
        target=power[:,:,0].clamp_min(1e-8)
        side=power[:,:,1:].mean(2).clamp_min(1e-8)
        half=x.shape[-1]//2
        a=torch.einsum('bct,fht->bcfh',x[...,:half].to(torch.complex64),self.phase[...,:half])
        b=torch.einsum('bct,fht->bcfh',x[...,half:].to(torch.complex64),self.phase[...,half:])
        stability=(a*b.conj()).real/(a.abs()*b.abs()).clamp_min(1e-8)
        mask=self.valid[None,None].expand_as(target)
        features=torch.stack([target.log(),(target/side).log().clamp(-12,12),stability,mask.float()],-1)
        features=features*mask[...,None]
        return features.flatten(-2)


class FrequencyAdapter(nn.Module):
    """Permutation-equivariant candidate scorer with optional512-D REVE input."""
    def __init__(self,use_reve=True):
        super().__init__();self.use_reve=use_reve
        self.reve=nn.Sequential(nn.Linear(512,32),nn.GELU(),nn.LayerNorm(32))
        if not use_reve:self.reve.requires_grad_(False)
        self.attention=nn.Sequential(nn.Linear(20+1+32,48),nn.GELU(),nn.Linear(48,1))
        self.decoder=nn.Sequential(nn.Linear(20*4+4+32,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.attention[-1].weight);nn.init.zeros_(self.attention[-1].bias)
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
        self.log_temperature=nn.Parameter(torch.zeros(()))

    def forward(self,anchor,evidence,harmonics,reve,channel_valid=None):
        if harmonics.shape[:3]!=evidence.shape or reve.shape[:2]!=evidence.shape[:2]:raise ValueError('Axes disagree')
        r=self.reve(reve) if self.use_reve else torch.zeros((*reve.shape[:2],32),device=reve.device,dtype=reve.dtype)
        r=r[:,:,None,:].expand(-1,-1,evidence.shape[-1],-1)
        e=standardize_scores(evidence)
        attention_logits=self.attention(torch.cat([harmonics,e[...,None],r],-1))
        if channel_valid is None:
            attention=attention_logits.softmax(1)
            hmean,hmax,hstd=harmonics.mean(1),harmonics.amax(1),harmonics.std(1,unbiased=False)
            emean,emax,estd=e.mean(1),e.amax(1),e.std(1,unbiased=False)
        else:
            if channel_valid.shape!=evidence.shape[:2]:raise ValueError('Invalid channel mask shape')
            mask=channel_valid.bool()[:,:,None,None]
            attention=attention_logits.masked_fill(~mask,-torch.finfo(attention_logits.dtype).max).softmax(1)*mask
            attention=attention/attention.sum(1,keepdim=True).clamp_min(1e-12)
            def summaries(value,valid):
                count=valid.sum(1).clamp_min(1)
                mean=(value*valid).sum(1)/count
                maximum=value.masked_fill(~valid,-torch.finfo(value.dtype).max).amax(1)
                maximum=torch.where(valid.any(1),maximum,torch.zeros_like(maximum))
                variance=((value-mean[:,None]).square()*valid).sum(1)/count
                # sqrt(0) has an infinite derivative; use a finite derivative at zero.
                std=(variance+1e-12).sqrt()
                return mean,maximum,std
            hmean,hmax,hstd=summaries(harmonics,mask)
            emean,emax,estd=summaries(e,mask[...,0])
        pooled=torch.cat([(attention*harmonics).sum(1),hmean,hmax,hstd,standardize_scores(anchor)[...,None],
            emean[...,None],emax[...,None],estd[...,None],(attention*r).sum(1)],-1)
        delta=self.decoder(pooled).squeeze(-1)
        # Common candidate-independent offsets do not change decisions.
        delta=delta-delta.mean(-1,keepdim=True)
        return standardize_scores(anchor)*self.log_temperature.clamp(-2,2).exp()+delta


def source_moments(arrays):
    """Equal-source moments; callers pass training subjects only."""
    moments=[]
    for a in arrays:
        flat=np.asarray(a,np.float64).reshape(-1,a.shape[-1])
        moments.append((flat.mean(0),(flat*flat).mean(0)))
    mean=np.mean([m[0] for m in moments],0)
    std=np.sqrt(np.maximum(np.mean([m[1] for m in moments],0)-mean**2,1e-6))
    return mean.astype(np.float32),std.astype(np.float32)


def optimistic_gate_bound(anchor,evidence,labels,correction=.5):
    """Historical diagnostic, not a fitted oracle or valid achievable accuracy.

    Bound the true candidate above by its best channel and each rival below by
    its worst channel. If even these inconsistent optimistic extrema cannot fix
    an error, no positive channel weights with this correction can fix it.
    """
    a=np.asarray(anchor);e=np.asarray(evidence);y=np.asarray(labels)
    az=(a-a.mean(-1,keepdims=True))/a.std(-1,keepdims=True).clip(1e-6)
    ez=(e-e.mean(-1,keepdims=True))/e.std(-1,keepdims=True).clip(1e-6)
    row=np.arange(len(y));average=ez.mean(1)
    upper=az[row,y]+correction*(ez[row,:,y].max(1)-average[row,y])
    lower=az+correction*(ez.min(1)-average);lower[row,y]=-np.inf
    return upper<lower.max(1)
