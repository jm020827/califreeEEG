from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from cfeg.multidataset_calibration import (LocalChannelAdapter,AdaptiveFilterEvidence,
    posterior_indices,local_quality,matched_noise,subject_split,calibration_partition)


def test_shared_adapter_is_channel_and_candidate_equivariant_after_learning():
    torch.manual_seed(5)
    model=LocalChannelAdapter(); torch.nn.init.normal_(model.network[-1].weight)
    anchor=torch.randn(2,12); evidence=torch.rand(2,6,12); features=torch.randn(2,6,40)
    channels=torch.tensor([4,2,5,0,1,3]); candidates=torch.randperm(12)
    output=model(anchor,evidence,features)
    torch.testing.assert_close(model(anchor,evidence[:,channels],features[:,channels]),output)
    torch.testing.assert_close(model(anchor[:,candidates],evidence[:,:,candidates],features),output[:,candidates])
    assert sum(p.numel() for p in model.parameters())==1344


def test_low_frequency_bank_preserves_lee_fundamental():
    t=torch.arange(400)/200
    frequencies=[5.45,6.67,8.57,12.0]
    signal=torch.stack([torch.sin(2*torch.pi*f*t) for f in frequencies])[:,None,:].repeat(1,3,1)
    scores,evidence=AdaptiveFilterEvidence(frequencies)(signal)
    assert scores.argmax(1).tolist()==[0,1,2,3]
    assert evidence.shape==(4,3,4) and torch.isfinite(evidence).all()


def test_missing_pz_does_not_create_a_fake_electrode():
    names=['PO7','PO3','POz','PO4','PO8','O1','Oz','O2']
    assert posterior_indices(names)==list(range(8))
    with pytest.raises(ValueError): posterior_indices(['C3','C4'])


def test_fixed_query_is_in_second_session_and_support_is_nested():
    labels=np.tile(np.repeat(np.arange(4),5),2); sessions=np.repeat([1,2],20)
    support,query=calibration_partition(labels,sessions,42)
    assert support.shape==(2,4)
    assert np.all(sessions[support]==1) and np.all(sessions[query]==2)
    assert not set(support.ravel())&set(query) and len(query)==20
    assert len(set(support.ravel()))==8
    one_session=np.ones_like(sessions)
    support,query=calibration_partition(labels,one_session,42)
    assert len(query)==len(labels)-8 and not set(query)&set(support.ravel())


def test_all_subjects_remain_disjoint_including_small_new_cohort():
    subjects=np.repeat(np.arange(6).astype(str),40)
    groups=subject_split(subjects,42)
    sets=[set(subjects[g]) for g in groups]
    assert [len(s) for s in sets]==[3,1,2]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))


def test_noise_is_matched_batched_and_does_not_drop_channels():
    x=np.random.default_rng(3).normal(size=(3,8,400)).astype(np.float32)
    indices=np.array([7,13,18]); posterior=list(range(8))
    both=matched_noise(x,indices,posterior,'gaussian',17)
    separate=np.concatenate([matched_noise(x[i:i+1],indices[i:i+1],posterior,'gaussian',17) for i in range(3)])
    np.testing.assert_array_equal(both,separate)
    np.testing.assert_allclose(both.std(-1),1,atol=1e-6)
    centered=x-x.mean(-1,keepdims=True)
    normalized=centered/centered.std(-1,keepdims=True)
    correlation=np.mean(normalized*both,-1)
    assert np.all((correlation>.92)&(correlation<.98))
    channel=matched_noise(x,indices,posterior,'channel',17)
    np.testing.assert_allclose(channel.std(-1),1,atol=1e-6)
    correlation=np.mean(normalized*channel,-1)
    assert (correlation<.8).sum(axis=1).tolist()==[1,1,1]
    assert np.all(channel.std(-1)>0)


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_multidataset_calibration as module
    module.REFERENCE.clear()
    return module


def fake_data():
    import pandas as pd
    rng=np.random.default_rng(9)
    labels=np.tile(np.arange(4),30); subjects=np.repeat(np.arange(6).astype(str),20)
    result={}
    for name,offset in [('wang',0),('beta',0),('new',100)]:
        frame=pd.DataFrame({'sample_id':[f'{name}_{i}' for i in range(120)],'subject_id':subjects,'label':labels,'session_id':1})
        d={'labels':labels,'subjects':subjects,'sessions':np.ones(120,int),'manifest':frame,
           'metadata':{'frequencies':[8,9,10,11]}}
        for view in ['clean','gaussian','channel']:
            d[view]={'anchor':rng.normal(size=(120,4)).astype(np.float32),
                     'evidence':rng.random((120,3,4)).astype(np.float32),
                     'features':rng.normal(size=(120,3,40)).astype(np.float32)+offset,
                     'eeg':rng.normal(size=(120,3,400)).astype(np.float32)}
        result[name]=d
    return result


def test_normalization_reads_training_sources_only(runner,tmp_path):
    data=fake_data(); splits={name:subject_split(d['subjects'],42) for name,d in data.items()}
    features=runner.features_for_protocol(data,splits,['wang','beta'],tmp_path)
    assert features['new']['clean'].mean()>50
    stats=np.load(tmp_path/'feature_stats.npz')
    expected=[data[name]['clean']['features'][splits[name][0]].reshape(-1,40).mean(0) for name in ['wang','beta']]
    np.testing.assert_allclose(stats['mean'],np.mean(expected,0))


def test_checkpoint_selection_never_reads_test_or_new_validation(runner,tmp_path,monkeypatch):
    data=fake_data(); splits={name:subject_split(d['subjects'],42) for name,d in data.items()}
    features=runner.features_for_protocol(data,splits,list(data),tmp_path)
    original=runner.predict; calls=[]
    def checked(model,d,features,view,indices,device,method):
        name=next(name for name,value in data.items() if value is d)
        calls.append(name)
        assert name in ['wang','beta'] and np.array_equal(indices,splits[name][1])
        return original(model,d,features,view,indices,device,method)
    monkeypatch.setattr(runner,'predict',checked)
    args=SimpleNamespace(root=tmp_path,epochs=2,patience=3,steps_per_epoch=4,batch_size=16)
    run=SimpleNamespace(log=lambda *args:None,summary={})
    model=LocalChannelAdapter()
    chosen=runner.fit(args,model,data,features,splits,list(data),tmp_path,'cpu','reve_consistency',42,run,{'same':True})
    assert chosen['epoch'] in [0,1,2] and calls
    saved=torch.load(tmp_path/'latest.pt',weights_only=True)
    assert saved['epoch']==2 and len(saved['history'])==2


def test_personal_template_cca_detects_frequency_without_query_labels(runner):
    t=np.arange(400)/200; frequencies=[8,11,14]
    templates=np.asarray([[np.sin(2*np.pi*f*t),np.cos(2*np.pi*f*t)] for f in frequencies])
    queries=templates[[2,0,1]].copy()
    scores=runner.template_scores(queries,templates,'cpu')
    assert scores.argmax(1).tolist()==[2,0,1]
