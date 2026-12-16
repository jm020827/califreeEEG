from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from cfeg.frequency_adapter import FrequencyAdapter
from cfeg.personal_adaptation import fixed_partition,supervised_curve,select_steps


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import prepare_additional_ssvep
    import prepare_transfer_v4_features
    import run_calibration_transfer_v4
    import run_reve_task_adaptation
    return SimpleNamespace(prepare=prepare_additional_ssvep,features=prepare_transfer_v4_features,
                           ssvep=run_calibration_transfer_v4,tasks=run_reve_task_adaptation)


def test_real_flat_channel_is_zero_not_amplified_and_strict_default_remains(modules):
    rng=np.random.default_rng(5);x=rng.normal(size=(4,400));raw=x.copy();raw[1]=7.
    # Filtering can leave ringing on an otherwise constant original trace.
    x[1]=rng.normal(size=400)*1e-10
    with pytest.raises(ValueError,match='Flat Lee'):modules.prepare.normalize_lee_trial(x,raw)
    result=modules.prepare.normalize_lee_trial(x,raw,'zero_and_mask')
    assert np.count_nonzero(result[1])==0
    np.testing.assert_allclose(result[[0,2,3]].std(-1),1.,atol=1e-6)
    with pytest.raises(ValueError,match='Nonfinite'):
        modules.prepare.normalize_lee_trial(np.full((4,400),np.nan),None,'zero_and_mask')


def test_masked_adapter_matches_removing_invalid_channels_and_has_finite_gradients():
    torch.manual_seed(3);model=FrequencyAdapter();torch.nn.init.normal_(model.decoder[-1].weight,std=.1)
    a=torch.randn(2,4);e=torch.randn(2,5,4);h=torch.randn(2,5,4,20);r=torch.randn(2,5,512)
    mask=torch.tensor([[True,False,True,True,False]]*2);idx=[0,2,3]
    actual=model(a,e,h,r,mask);expected=model(a,e[:,idx],h[:,idx],r[:,idx])
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6)
    torch.nn.functional.cross_entropy(actual,torch.tensor([0,1])).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.isfinite(model(a,e,h,r,torch.zeros_like(mask))).all()


def test_masked_feature_extraction_excludes_missing_context(modules):
    class Backbone:
        def _forward_reve(self,x,positions):
            assert (x.std(-1)>0).all()
            return x.mean(-1)[...,None,None].expand(-1,-1,2,512).reshape(len(x),-1,512)
    class Scorer:
        cca=SimpleNamespace(reference_q=torch.zeros(3,400,2))
        def __call__(self,x):
            assert (x.std(-1)>0).all()
            individual=x.square().mean(-1)[...,None].expand(-1,-1,3)
            return individual.mean(1),individual
    x=torch.randn(3,5,400);x[0,0]=0.;x[1,3]=0.;x[2]=0.
    values=modules.features.masked_batch(Backbone(),Scorer(),x,list(range(5)),torch.randn(5,3),[0,1,2],torch.randn(512,32))
    assert values['channel_valid'].tolist()==[[False,True,True],[True,True,True],[False,False,False]]
    assert torch.count_nonzero(values['reve_full'][0,0])==0
    assert torch.count_nonzero(values['anchor'][2])==0
    assert all(torch.isfinite(v).all() for v in values.values())


def test_lee_expansion_has_identical_heldout_people(modules):
    data={name:{'subjects':np.repeat(np.arange(n).astype(str),12)} for name,n in [('wang',34),('beta',70),('lee2019_ssvep',54),('kalunga2016',12)]}
    for d in data.values():d['labels']=np.zeros(len(d['subjects']),int)
    small=modules.ssvep.paired_splits(data,42,'lee6');full=modules.ssvep.paired_splits(data,42,'lee_all')
    people=data['lee2019_ssvep']['subjects']
    assert len(np.unique(people[small['lee2019_ssvep'][0]]))==6
    assert len(np.unique(people[full['lee2019_ssvep'][0]]))==34
    for name in data:
        np.testing.assert_array_equal(small[name][1],full[name][1]);np.testing.assert_array_equal(small[name][2],full[name][2])
    assert not set(people[small['lee2019_ssvep'][0]])&set(people[full['lee2019_ssvep'][2]])
    assert not len(full['kalunga2016'][0]) and len(full['kalunga2016'][2])==144


def test_temporal_personal_support_precedes_query_with_gap():
    y=np.repeat([0,1],12);t=np.tile(np.arange(12)*4.,2)
    support,query=fixed_partition(y,np.ones(24),42,temporal=True,onsets=t)
    assert support.shape==(2,2) and not set(support.ravel())&set(query)
    for label in [0,1]:
        assert t[support[:,label]].max()<t[query[y[query]==label]].min()-4


def test_personal_updates_are_real_and_do_not_mutate_source_or_read_query_labels():
    torch.manual_seed(1);model=torch.nn.Linear(2,2);before={k:v.clone() for k,v in model.state_dict().items()}
    x=torch.tensor([[1.,0.],[0.,1.],[.9,.1],[.1,.9]])
    labels=np.array([0,1,99,99]);seen=[]
    def forward(adapted,idx):
        seen.extend(idx.tolist());return adapted(x[idx])
    def predict(adapted,idx):
        with torch.no_grad():return adapted(x[idx]).numpy()
    curve=supervised_curve(model,forward,predict,labels,[0,1],[2,3],steps=[0,5],learning_rate=.1)
    assert set(seen)=={0,1} and not np.allclose(curve[0],curve[5])
    for key,value in model.state_dict().items():torch.testing.assert_close(value,before[key])
    with pytest.raises(ValueError,match='query'):supervised_curve(model,forward,predict,labels,[0,2],[2,3])


def test_personal_selection_rejects_test_rows_and_ties_prefer_zero():
    frame=pd.DataFrame([{'part':'validation','dataset':'x','condition':v,'k':k,'steps':s,'balanced_accuracy':.8}
                        for v in ['clean','gaussian'] for k in [1,2] for s in [0,5,20]])
    assert select_steps(frame)=={1:0,2:0}
    frame.loc[0,'part']='test'
    with pytest.raises(ValueError,match='validation-only'):select_steps(frame)


def test_task_classifier_has_paired_initial_heads_and_can_update_adapter(modules):
    torch.manual_seed(42);linear=modules.tasks.FeatureClassifier(4,False)
    torch.manual_seed(42);adapter=modules.tasks.FeatureClassifier(4,True)
    x=torch.randn(8,512)
    torch.testing.assert_close(linear(x),adapter(x))
    assert not any(p.requires_grad for p in linear.adapter.parameters())
    loss=torch.nn.functional.cross_entropy(adapter(x),torch.arange(8)%4);loss.backward()
    assert adapter.adapter[-1].weight.grad.norm()>0


def test_bnci_personal_budget_uses_first_session_only(modules):
    y=np.tile(np.repeat(np.arange(4),5),2);subjects=np.ones(40,int)
    manifest=pd.DataFrame({'session_id':np.repeat(['0train','1test'],20)})
    support,query=modules.tasks.person_partition('bnci2014_001',manifest,{'labels':y,'subjects':subjects},np.arange(40),1,42)
    assert support.shape==(2,4) and (support<20).all() and (query>=20).all()


def test_masked_source_statistics_never_reads_heldout_values(modules,tmp_path):
    rng=np.random.default_rng(7);data={};splits={}
    for name in ['wang','beta']:
        mask=np.ones((8,3),bool);mask[0,0]=False
        h=rng.normal(size=(8,3,4,20)).astype(np.float32);r=rng.normal(size=(8,3,512)).astype(np.float32)
        h[4:]=1e6;r[4:]=1e6
        data[name]={'clean':{'channel_valid':mask,'harmonics':h,'reve_full':r}}
        splits[name]=[np.arange(4),np.array([4,5]),np.array([6,7])]
    stats=modules.ssvep.statistics(data,splits,['wang','beta'],tmp_path)
    assert abs(stats['reve_full'][0]).max()<2
    assert np.all(stats['harmonics'][0][3::4]==0)


def test_real_ssvep_optimizer_can_write_and_restore_checkpoint(modules,tmp_path):
    rng=np.random.default_rng(9);data={};splits={}
    for name in ['wang','beta']:
        labels=np.tile(np.arange(4),20);subjects=np.repeat(np.arange(5).astype(str),16)
        d={'labels':labels,'subjects':subjects}
        for view in ['clean','gaussian','channel']:
            h=rng.normal(size=(80,3,4,20)).astype(np.float32);h[...,3::4]=1
            d[view]={'anchor':rng.normal(size=(80,4)).astype(np.float32),'evidence':rng.random((80,3,4)).astype(np.float32),
                     'harmonics':h,'reve_full':rng.normal(size=(80,3,512)).astype(np.float32),'channel_valid':np.ones((80,3),bool)}
        data[name]=d;splits[name]=[np.arange(48),np.arange(48,64),np.arange(64,80)]
    stats=modules.ssvep.statistics(data,splits,['wang','beta'],tmp_path)
    args=SimpleNamespace(root=tmp_path,device='cpu',epochs=2,patience=3,steps_per_epoch=2,batch_size=8)
    run=SimpleNamespace(log=lambda *a,**kw:None,summary={});model=FrequencyAdapter()
    epoch=modules.ssvep.fit(args,model,data,splits,['wang','beta'],stats,tmp_path,'reve_candidate',42,run,{'unit':True})
    assert epoch in [0,1,2] and torch.load(tmp_path/'latest.pt',weights_only=True)['epoch']==2


def test_real_task_optimizer_and_personal_selection(modules,tmp_path):
    rng=np.random.default_rng(14);labels=np.tile(np.arange(4),24);subjects=np.repeat(np.arange(6),16)
    features={view:rng.normal(size=(96,512)).astype(np.float32) for view in ['clean','gaussian','channel']}
    arrays={'labels':labels,'subjects':subjects};splits=[np.arange(64),np.arange(64,80),np.arange(80,96)]
    stats=(np.zeros(512,np.float32),np.ones(512,np.float32))
    args=SimpleNamespace(root=tmp_path,device='cpu',epochs=2,patience=3,steps_per_epoch=2,batch_size=8)
    run=SimpleNamespace(log=lambda *a,**kw:None,summary={});model=modules.tasks.FeatureClassifier(4)
    epoch=modules.tasks.fit(args,model,features,arrays,splits,stats,tmp_path,'adapter_noise',42,run,{'unit':True})
    assert epoch in [1,2]
    manifest=pd.DataFrame({'sample_id':[f'mi_{i}' for i in range(96)],'subject_id':subjects,'label':labels})
    val,assignments,excluded=modules.tasks.personal_rows(model,'physionet_mi',features,arrays,manifest,splits[1],stats,42,'cpu','validation')
    selected=select_steps(val[val.k.gt(0)])
    test,ta,excluded=modules.tasks.personal_rows(model,'physionet_mi',features,arrays,manifest,splits[2],stats,42,'cpu','test',selected)
    assert not excluded and len(test)==9 and not set(assignments.sample_id)&set(ta.sample_id)


def test_real_ssvep_personal_selection_and_same_query_budgets(modules,tmp_path):
    from run_multidataset_calibration import REFERENCE
    REFERENCE.clear();rng=np.random.default_rng(22);data={};splits={}
    for name in ['wang','beta']:
        labels=np.tile(np.arange(4),24);subjects=np.repeat(np.arange(6).astype(str),16)
        frame=pd.DataFrame({'sample_id':[f'{name}_{i}' for i in range(96)],'subject_id':subjects,
                            'label':labels,'session_id':np.ones(96,int)})
        d={'labels':labels,'subjects':subjects,'sessions':np.ones(96,int),'manifest':frame,'metadata':{'frequencies':[8,10,12,14]}}
        for view in ['clean','gaussian','channel']:
            h=rng.normal(size=(96,3,4,20)).astype(np.float32);h[...,3::4]=1
            d[view]={'anchor':rng.normal(size=(96,4)).astype(np.float32),'evidence':rng.random((96,3,4)).astype(np.float32),
                     'harmonics':h,'reve_full':rng.normal(size=(96,3,512)).astype(np.float32),'channel_valid':np.ones((96,3),bool),
                     'eeg':rng.normal(size=(96,3,400)).astype(np.float32)}
        data[name]=d;splits[name]=[np.arange(64),np.arange(64,80),np.arange(80,96)]
    stats=modules.ssvep.statistics(data,splits,['wang','beta'],tmp_path)
    model=FrequencyAdapter(False);run=SimpleNamespace(summary={})
    rows=modules.ssvep.personal(model,data,splits,stats,'spectral_candidate',42,'cpu',tmp_path,run)
    assert rows
    selection=__import__('json').loads((tmp_path/'personal_selection.json').read_text())
    assert selection['source_validation_only'] and selection['query_labels_never_used_for_updates_or_selection']
    assignments=pd.read_csv(tmp_path/'personal_assignments.csv')
    assert not assignments.sample_id.duplicated().any()
    scores=pd.read_csv(tmp_path/'personal_test.csv')
    assert scores.groupby(['dataset','subject','condition']).query_trials.nunique().eq(1).all()
    REFERENCE.clear()
