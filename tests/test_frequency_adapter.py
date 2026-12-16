from pathlib import Path
import numpy as np
import pytest
import torch
from cfeg.channel_evidence import standardize_scores
from cfeg.frequency_adapter import FrequencyAdapter,HarmonicFeatures,source_moments,optimistic_gate_bound


def test_reference_features_identify_frequency_and_mask_above_band():
    t=torch.arange(400)/200
    x=torch.stack([torch.sin(2*torch.pi*f*t) for f in [8.,10.,21.]])[:,None,:].repeat(1,4,1)
    h=HarmonicFeatures([8.,10.,21.])(x).reshape(3,4,3,5,4)
    assert torch.isfinite(h).all()
    assert h[:,0,:,0,0].argmax(1).tolist()==[0,1,2]
    assert torch.count_nonzero(h[:,:,2,4])==0
    assert (h[torch.arange(3),0,torch.arange(3),0,2]>.99).all()


def test_candidate_and_channel_equivariance_and_initial_fbcca():
    torch.manual_seed(7);m=FrequencyAdapter()
    a=torch.randn(3,12);e=torch.rand(3,8,12);h=torch.randn(3,8,12,20);r=torch.randn(3,8,512)
    torch.testing.assert_close(m(a,e,h,r),standardize_scores(a))
    torch.nn.init.normal_(m.decoder[-1].weight,std=.1)
    c=torch.randperm(8);f=torch.randperm(12)
    expected=m(a,e,h,r)
    torch.testing.assert_close(m(a,e[:,c],h[:,c],r[:,c]),expected,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(m(a[:,f],e[:,:,f],h[:,:,f],r),expected[:,f],atol=2e-6,rtol=2e-6)


def test_spectral_control_cannot_observe_reve():
    torch.manual_seed(5);m=FrequencyAdapter(False);torch.nn.init.normal_(m.decoder[-1].weight)
    a=torch.randn(2,4);e=torch.rand(2,5,4);h=torch.randn(2,5,4,20);r=torch.randn(2,5,512)
    torch.testing.assert_close(m(a,e,h,r),m(a,e,h,r*100+30))
    assert not any(p.requires_grad for p in m.reve.parameters())


def test_optimizer_can_change_zero_initialized_adapter():
    torch.manual_seed(5);m=FrequencyAdapter();o=torch.optim.AdamW(m.parameters(),lr=.01)
    a=torch.randn(6,4);e=torch.rand(6,5,4);h=torch.randn(6,5,4,20);r=torch.randn(6,5,512)
    before=m(a,e,h,r).detach();loss=torch.nn.functional.cross_entropy(m(a,e,h,r),torch.arange(6)%4)
    loss.backward();assert m.decoder[-1].weight.grad.norm()>0;o.step()
    assert not torch.allclose(m(a,e,h,r),before)


def test_equal_source_statistics_are_not_trial_count_weighted():
    a=np.ones((100,2,20),np.float32);b=np.full((2,3,20),3,np.float32)
    mean,std=source_moments([a,b]);np.testing.assert_allclose(mean,2);np.testing.assert_allclose(std,1)


def test_storage_guard_and_unseen_harmonic_mask(tmp_path,monkeypatch):
    from cfeg.storage_budget import guard_new_storage
    from types import SimpleNamespace
    monkeypatch.setenv('CFEG_NEW_STORAGE_ROOT',str(tmp_path));monkeypatch.setenv('CFEG_NEW_STORAGE_MAX_GB','0.00000001')
    monkeypatch.setenv('CFEG_NEW_STORAGE_MIN_FREE_GB','0')
    (tmp_path/'tiny').write_bytes(b'x'*20)
    with pytest.raises(RuntimeError,match='budget'):guard_new_storage()
    monkeypatch.delenv('CFEG_NEW_STORAGE_ROOT')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_frequency_transfer as runner
    harmonic=np.zeros((1,2,3,20),np.float32);harmonic[...,:4]=[1,2,3,1]
    d={'clean':{'harmonics':harmonic,'anchor':np.zeros((1,3),np.float32),'evidence':np.zeros((1,2,3),np.float32)}}
    mean=np.full(20,2,np.float32);std=np.full(20,.001,np.float32);mean[3::4]=0;std[3::4]=1
    inputs=runner.inputs(d,'clean',np.array([0]),{'harmonics':(mean,std)},'cpu','spectral_candidate')
    assert torch.count_nonzero(inputs[2][...,4:])==0
    assert torch.all(inputs[2][...,3]==1)


def test_optimistic_gate_bound_never_claims_a_reachable_error_blocked():
    rng=np.random.default_rng(8);a=rng.normal(size=(200,12));e=rng.normal(size=(200,8,12));y=rng.integers(12,size=200)
    blocked=optimistic_gate_bound(a,e,y)
    az=(a-a.mean(-1,keepdims=True))/a.std(-1,keepdims=True)
    ez=(e-e.mean(-1,keepdims=True))/e.std(-1,keepdims=True)
    assert blocked.any()
    for _ in range(40):
        w=rng.dirichlet(np.ones(8),200)
        scores=az+.5*((w[:,:,None]*ez).sum(1)-ez.mean(1))
        assert not np.any((scores.argmax(1)==y)&blocked)
    assert not optimistic_gate_bound(np.zeros((2,4)),np.zeros((2,3,4)),np.array([0,1])).any()


def test_validation_only_reads_original_source_validation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_frequency_transfer as runner
    data={name:{'labels':np.array([0,1,2,3])} for name in ['wang','beta','kalunga2016','dong2023']}
    splits={name:[np.array([0]),np.array([1,2]),np.array([3])] for name in data}
    calls=[]
    def checked(model,d,view,indices,stats,device,method):
        name=next(n for n,v in data.items() if v is d);calls.append(name)
        assert name in ['wang','beta'];np.testing.assert_array_equal(indices,[1,2])
        return np.eye(4,dtype=np.float32)[[1,2]]
    monkeypatch.setattr(runner,'predict',checked)
    accuracy,ce=runner.validation(None,data,splits,{},'cpu','spectral_candidate')
    assert accuracy==1. and len(calls)==6


@pytest.mark.parametrize('method',['reve_candidate','reve_aug_only'])
def test_real_optimizer_checkpoint_and_fixed_query_calibration(tmp_path,monkeypatch,method):
    from types import SimpleNamespace
    import pandas as pd
    from cfeg.multidataset_calibration import subject_split
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_frequency_transfer as runner
    import run_multidataset_calibration as previous
    previous.REFERENCE.clear();rng=np.random.default_rng(18);data={}
    for name in ['wang','beta','kalunga2016']:
        labels=np.tile(np.arange(4),30);subjects=np.repeat(np.arange(6).astype(str),20)
        frame=pd.DataFrame({'sample_id':[f'{name}_{i}' for i in range(120)],'subject_id':subjects,'label':labels,'session_id':1})
        d={'labels':labels,'subjects':subjects,'sessions':np.ones(120,int),'manifest':frame,'metadata':{'frequencies':[8,10,12,14]}}
        for view in runner.VIEWS:
            d[view]={'anchor':rng.normal(size=(120,4)).astype(np.float32),
                'evidence':rng.random((120,3,4)).astype(np.float32),'features':rng.normal(size=(120,3,40)).astype(np.float32),
                'reve_full':rng.normal(size=(120,3,512)).astype(np.float32),'harmonics':rng.normal(size=(120,3,4,20)).astype(np.float32),
                'eeg':rng.normal(size=(120,3,400)).astype(np.float32)}
        data[name]=d
    splits={n:subject_split(d['subjects'],42) for n,d in data.items()}
    stats=runner.statistics(data,splits,['wang','beta'],tmp_path)
    run=SimpleNamespace(log=lambda *args,**kwargs:None,summary={})
    args=SimpleNamespace(root=tmp_path,device='cpu',epochs=2,patience=3,steps_per_epoch=2,batch_size=8)
    model=FrequencyAdapter();chosen=runner.fit(args,model,data,splits,['wang','beta'],stats,tmp_path,
        method,42,run,{'test':True})
    assert chosen['epoch'] in [0,1,2]
    state=torch.load(tmp_path/'latest.pt',weights_only=True);assert state['epoch']==2
    rows=runner.calibration(model,data,splits,stats,method,42,'cpu',tmp_path,run)
    assert len(rows)==3*3*3
    assignment=pd.read_csv(tmp_path/'calibration_assignments.csv')
    assert not assignment.sample_id.duplicated().any()
    selection=__import__('json').loads((tmp_path/'calibration_selection.json').read_text())
    assert selection['source_validation_only'] and selection['personal_adapter_gradient_steps']==0
    previous.REFERENCE.clear()
