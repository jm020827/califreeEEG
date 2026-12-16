import numpy as np
import pytest
import torch
from cfeg.restart_study import (METHODS, ReveReadout, RawMetricEEG, episode_indices,
    personal_partition, noise_view, prototype_logits, adapted_prototypes, select_calibration)


def test_personal_budgets_reserve_same_query_and_nested_balanced_support():
    labels = np.repeat(np.arange(40), 4)
    support, query = personal_partition(labels, np.random.default_rng(42))
    assert len(support) == len(query) == 80
    assert not set(support) & set(query)
    assert len(np.unique(labels[support[:40]])) == 40
    assert len(set(support[:5])) == 5
    with pytest.raises(ValueError): personal_partition(np.repeat(np.arange(40), 2), np.random.default_rng(1))


def test_episode_reads_only_eligible_subject_and_no_support_query_overlap():
    y = np.tile(np.repeat(np.arange(40), 4), 3)
    people = np.repeat(['train', 'validation', 'test'], 160)
    eligible = np.flatnonzero(people == 'train')
    support, query = episode_indices(y, people, eligible, np.random.default_rng(3))
    assert not set(support) & set(query)
    assert set(people[np.r_[support, query]]) == {'train'}
    np.testing.assert_array_equal(y[support], np.arange(40))
    np.testing.assert_array_equal(y[query], np.arange(40))


def test_zero_initialized_adapter_and_same_seeded_classifier():
    torch.manual_seed(42); baseline = ReveReadout(False)
    torch.manual_seed(42); adapter = ReveReadout(True)
    x = torch.randn(3, 8, 512)
    torch.testing.assert_close(baseline(x), adapter(x))
    assert not any(p.requires_grad for p in baseline.adapter.parameters())


def test_pink_noise_is_batch_invariant_and_preserves_flat_channels():
    x = np.random.default_rng(3).normal(size=(4, 8, 400)).astype('float32')
    x[:, 2] = 0
    whole = noise_view(x, np.arange(4))
    pieces = np.concatenate([noise_view(x[:2], [0, 1]), noise_view(x[2:], [2, 3])])
    np.testing.assert_array_equal(whole, pieces)
    assert np.isfinite(whole).all() and np.count_nonzero(whole[:, 2]) == 0
    assert not np.allclose(whole[:, 0], x[:, 0])


def test_raw_encoder_is_not_transductive_and_prototypes_receive_gradients():
    torch.manual_seed(3); model = RawMetricEEG()
    model.eval(); x = torch.randn(4, 8, 400)
    torch.testing.assert_close(model(x[:1]), model(x)[:1], atol=1e-5, rtol=1e-5)
    support = model.encode(x[:2]); query = model.encode(x[2:])
    logits = prototype_logits(query, support, torch.tensor([0, 1]), classes=2)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert model.encoder[0].weight.grad.isfinite().all()


def test_personal_prototypes_do_not_change_unseen_class_directions():
    centers = torch.eye(3)
    adapted = adapted_prototypes(centers, torch.tensor([[.8, .2, 0.]]), torch.tensor([0]), 2)
    torch.testing.assert_close(adapted[1:], centers[1:])


def test_calibration_selection_rejects_test_and_unseen_noise_and_prefers_no_change():
    common = {'dataset':'beta','condition':'clean','part':'validation','budget':5,'accuracy':.5}
    rows = [{**common,'strategy':'gradient','setting':10}, {**common,'strategy':'none','setting':0}]
    assert select_calibration(rows)[5]['strategy'] == 'none'
    with pytest.raises(ValueError): select_calibration([{**rows[0], 'part':'test'}])
    with pytest.raises(ValueError): select_calibration([{**rows[0], 'condition':'pink5'}])
