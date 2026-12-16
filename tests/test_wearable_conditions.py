import numpy as np
import pandas as pd
import torch
from cfeg.wearable_conditions import ConditionReadout,personal_indices,splits,condition_features


def frame():
    return pd.DataFrame([{'subject':s,'electrode':e,'block':b,'label':k}
        for s in range(1,103) for e in [0,1] for b in range(1,11) for k in range(12)])


def test_paired_condition_split_never_leaks_the_same_person():
    f=frame();parts=splits(f,42)
    groups=[set(f.iloc[i].subject) for i in parts]
    assert [len(g) for g in groups]==[62,20,20]
    assert set(range(1,6)).issubset(groups[0])
    assert not groups[0]&groups[1] and not groups[1]&groups[2] and not groups[0]&groups[2]


def test_cross_electrode_support_is_wet_but_same_dry_query_as_self_adaptation():
    f=frame();a,q=personal_indices(f,9,'self_dry',42)
    b,r=personal_indices(f,9,'wet_to_dry',42)
    np.testing.assert_array_equal(q,r)
    assert set(f.iloc[a].electrode)=={0} and set(f.iloc[b].electrode)=={1}
    assert f.iloc[q].block.min()==3 and f.iloc[a].block.max()==2
    assert len(np.unique(f.iloc[b[:12]].label))==12


def test_missing_impedance_is_masked_and_type_control_does_not_read_values():
    f=frame().iloc[:2].copy();imp=np.full((2,8),np.nan);imp[0,0]=20
    c=condition_features(f,imp,np.arange(2),np.zeros(8),np.ones(8),'type_impedance')
    assert np.isfinite(c).all() and c[0,0,3]==1 and c[0,1,3]==0
    t=condition_features(f,imp,np.arange(2),np.zeros(8),np.ones(8),'electrode_type')
    assert np.count_nonzero(t[:,:,2:])==0
    assert np.count_nonzero(condition_features(f,imp,np.arange(2),np.zeros(8),np.ones(8),'no_condition'))==0


def test_zero_initialized_adapter_has_same_predictions_for_metadata_controls():
    model=ConditionReadout();x=torch.randn(2,8,516);other=x.clone();other[:,:,512:]=0
    torch.testing.assert_close(model(x),model(other))
