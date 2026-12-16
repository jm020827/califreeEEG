import numpy as np
import pytest
import torch

from cfeg.baselines.fbcca import cca_score, make_filterbank, predict_fbcca
from cfeg.channel_evidence import (
    ChannelEvidenceGate,
    FilterBankEvidence,
    fixed_query_partition,
    quality_features,
    standardize_scores,
)
from cfeg.decoder_diagnostics import ReferenceCCA


def example_signal():
    rng = np.random.default_rng(7)
    t = np.arange(400) / 200
    return rng.normal(size=(8, 400)) * 0.2 + np.sin(2 * np.pi * 10.2 * t)[None]


def test_fbcca_formula_matches_independent_numpy_cca():
    x = example_signal()
    freqs = [9.8, 10, 10.2, 10.4]
    predicted, reference = predict_fbcca(x, freqs, 200)
    scores, evidence = FilterBankEvidence(freqs)(torch.tensor(x[None]))
    np.testing.assert_allclose(scores[0].numpy(), reference, rtol=1e-5, atol=1e-6)
    assert predicted == 2
    assert evidence.shape == (1, 8, 4)
    assert quality_features(evidence).shape == (1, 64)
    assert torch.isfinite(evidence).all()


def test_channel_rescaling_does_not_change_unregularized_cca():
    x = torch.tensor(example_signal()[None])
    model = ReferenceCCA([9.8, 10.2], 200, 400)
    factors = torch.tensor([0.1, 2, 4, 0.2, 6, 0.5, 9, 1])[None, :, None]
    torch.testing.assert_close(model(x), model(x * factors), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("mode", ["static", "adaptive"])
def test_gate_initializes_to_anchor_and_learns(mode):
    torch.manual_seed(12)
    model = ChannelEvidenceGate(mode)
    anchor, evidence, features = torch.randn(12, 40), torch.randn(12, 8, 40), torch.randn(12, 64)
    expected = standardize_scores(anchor)
    torch.testing.assert_close(model(anchor, evidence, features), expected)
    loss = torch.nn.functional.cross_entropy(model(anchor, evidence, features), torch.arange(12))
    loss.backward()
    assert sum(p.grad.abs().sum() for p in model.parameters()) > 0


def test_support_is_nested_disjoint_and_query_does_not_change():
    labels = np.repeat(np.arange(40), 4)
    support, query = fixed_query_partition(labels, 42)
    assert support.shape == (2, 40) and len(query) == 80
    assert len(np.unique(support)) == 80
    assert not set(support.ravel()) & set(query)
    for row in support:
        assert len(set(labels[row])) == 40


def test_zero_signal_and_invalid_filter_rate():
    assert cca_score(np.zeros((2, 20)), np.zeros((2, 20))) == 0
    with pytest.raises(ValueError):
        make_filterbank(180)
    scores, evidence = FilterBankEvidence([8, 10])(torch.zeros(1, 8, 400))
    assert torch.equal(scores, torch.zeros_like(scores))
    assert torch.equal(evidence, torch.zeros_like(evidence))


def test_candidate_permutation_preserves_quality_and_gate_equivariance():
    torch.manual_seed(8)
    evidence = torch.rand(5, 8, 40)
    permutation = torch.randperm(40)
    torch.testing.assert_close(
        quality_features(evidence), quality_features(evidence[..., permutation])
    )
    model = ChannelEvidenceGate("adaptive")
    with torch.no_grad():
        model.network[-1].weight.normal_()
    anchor = torch.randn(5, 40)
    features = quality_features(evidence)
    original = model(anchor, evidence, features)
    permuted = model(anchor[:, permutation], evidence[..., permutation], features)
    torch.testing.assert_close(permuted, original[:, permutation])


def test_study_fit_and_calibration_use_valid_shapes_and_fixed_query(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    pytest.importorskip("wandb")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import pandas as pd
    from run_channel_evidence_study import adaptation_curve, fit, prepare_features

    rng = np.random.default_rng(3)
    manifest = pd.DataFrame(
        [
            {"sample_id": f"s{s}_c{c}_r{r}", "subject_id": f"s{s}", "label": c}
            for s in range(6)
            for c in range(4)
            for r in range(4)
        ]
    )
    n = len(manifest)
    labels = manifest.label.to_numpy()
    cache = {
        "fbcca": rng.random((n, 4), dtype=np.float32),
        "evidence": rng.random((n, 8, 4), dtype=np.float32),
        "quality": rng.random((n, 64), dtype=np.float32),
        "reve64": rng.random((n, 64), dtype=np.float32),
    }
    split = SimpleNamespace(train=np.arange(32), val=np.arange(32, 64), test=np.arange(64, 96))
    cache["quality"][split.test] += 100
    features = prepare_features("C3_eeg", cache, {}, split, tmp_path)
    np.testing.assert_allclose(features[split.train].mean(0), 0, atol=1e-5)
    assert features[split.test].mean() > 100
    model = ChannelEvidenceGate("adaptive")
    run = SimpleNamespace(summary={}, log=lambda *args, **kwargs: None)
    args = SimpleNamespace(root=tmp_path, epochs=2, patience=2)
    fit(args, model, features, cache, labels, split, tmp_path, "cpu", run, 42)
    val, _ = adaptation_curve(model, cache, features, labels, manifest, split.val, "cpu", 42)
    selected = {
        k: int(val.loc[val.k.eq(k)].groupby("steps").accuracy.mean().idxmax()) for k in (1, 2)
    }
    test, assignment = adaptation_curve(
        model, cache, features, labels, manifest, split.test, "cpu", 42, selected
    )
    assert len(test) == 6
    assert set(test.query_trials) == {8}
    assert test.groupby("k").support_trials.first().to_dict() == {0: 0, 1: 4, 2: 8}
    assert not assignment.sample_id.duplicated().any()
    assert (tmp_path / "best.pt").exists()
