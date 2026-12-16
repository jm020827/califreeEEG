from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import torch
import pytest


@pytest.mark.parametrize('method',['R1_reve_adapter','B1_raw_episodic'])
def test_real_optimizer_and_source_only_statistics(tmp_path, monkeypatch,method):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_restart_v5 as r
    from cfeg.restart_study import make_model
    torch.set_num_threads(1)
    rng=np.random.default_rng(2);data={};splits={}
    for name in ['wang','beta']:
        y=np.tile(np.repeat(np.arange(40),3),3)
        x=rng.normal(0,.01,size=(360,8,512)).astype('float32')
        x[np.arange(360),0,y]+=1
        data[name]={'labels':y,'subjects':np.repeat(['a','b','c'],120),
                    **{v:{'reve_full':x,'eeg':rng.normal(size=(360,8,400)).astype('float32')}
                       for v in r.TRAIN_VIEWS}}
        splits[name]=[np.arange(120),np.arange(120,240),np.arange(240,360)]
    stats=r.statistics(data,splits)
    for d in data.values():d['clean']['reve_full'][240:]+=1000
    # Test-user feature changes cannot enter training normalization.
    after=r.statistics(data,splits)
    np.testing.assert_array_equal(stats[0],after[0]);np.testing.assert_array_equal(stats[1],after[1])
    logs=[];run=SimpleNamespace(log=logs.append,summary={})
    args=SimpleNamespace(root=tmp_path,device='cpu',epochs=1,patience=2,steps_per_epoch=1)
    model=make_model(method)
    r.fit(args,model,data,splits,stats,method,42,tmp_path,run,{'test':True})
    assert (tmp_path/'best.pt').exists() and (tmp_path/'latest.pt').exists()
    history=pd.read_csv(tmp_path/'history.csv')
    assert np.isfinite(history['train/loss']).all() and history.epoch.iloc[0]==1
    assert logs[-1]['execution_device']=='cpu'


def test_reference_completion_is_not_counted_as_optimizer_fit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_restart_v5 as r
    directory=tmp_path/'F1_reference_s42';directory.mkdir()
    (directory/'complete.json').write_text(json.dumps({'seed':42}))
    r.summarize(tmp_path)
    assert not (tmp_path/'summary.csv').exists()
