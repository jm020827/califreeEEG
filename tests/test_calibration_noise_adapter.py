from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_calibration_noise_adapter
    return run_calibration_noise_adapter


def sample_caches(n=24):
    rng = np.random.default_rng(2)
    return {name: {"fbcca": rng.normal(size=(n, 40)).astype(np.float32),
                   "evidence": rng.normal(size=(n, 8, 40)).astype(np.float32),
                   "reve64": rng.normal(size=(n, 64)).astype(np.float32) + offset}
            for name, offset in (("clean", 0), ("noise10", 10), ("noise0", 20))}


def test_shared_normalization_never_reads_held_subject_statistics(runner, tmp_path):
    caches = sample_caches()
    caches["clean"]["reve64"][8:] += 100
    features = runner.feature_views(caches, np.arange(8), tmp_path)
    np.testing.assert_allclose(features["clean"][:8].mean(0), 0, atol=1e-6)
    assert features["clean"][8:].mean() > 100
    saved = np.load(tmp_path / "feature_stats.npz")
    np.testing.assert_allclose(features["noise10"],
        (caches["noise10"]["reve64"] - saved["mean"]) / saved["std"], atol=1e-6)


def test_mixed_views_keep_both_signal_branches_consistent(runner, tmp_path):
    caches = sample_caches()
    features = runner.feature_views(caches, np.arange(8), tmp_path)
    indices, selected = np.array([7, 3, 1, 9]), np.array([0, 2, 1, 2])
    anchor, evidence, representation = runner.mixed_inputs(caches, features, indices, selected, "cpu")
    for row, (index, view) in enumerate(zip(indices, selected)):
        name = runner.VIEWS[view]
        np.testing.assert_array_equal(anchor[row], caches[name]["fbcca"][index])
        np.testing.assert_array_equal(evidence[row], caches[name]["evidence"][index])
        np.testing.assert_array_equal(representation[row], features[name][index])


def test_adapter_training_selects_validation_only_and_resumes(runner, tmp_path, monkeypatch):
    caches = sample_caches()
    split = SimpleNamespace(train=np.arange(8), val=np.arange(8, 16), test=np.arange(16, 24))
    labels = np.arange(24) % 40
    features = runner.feature_views(caches, split.train, tmp_path)
    args = SimpleNamespace(root=tmp_path, epochs=2, patience=5, batch_size=4, max_hours=1)
    run = SimpleNamespace(log=lambda *a, **kw: None, summary={})
    model = runner.ChannelEvidenceGate("adaptive")
    actual_predict = runner.predict
    predictions_on = []
    def checked_predict(model, cache, features, indices, device):
        predictions_on.append(indices.copy())
        return actual_predict(model, cache, features, indices, device)
    monkeypatch.setattr(runner, "predict", checked_predict)
    selected = runner.fit(args, model, caches, features, labels, split, tmp_path, "cpu", run,
                          "C4_noise_mix", 42, {"test": True})
    assert selected["epoch"] in (0, 1, 2)
    latest = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert latest["epoch"] == 2
    assert sum(latest["history"][0][f"train_{name}_trials"] for name in runner.VIEWS) == len(split.train)
    args.epochs = 3
    runner.fit(args, model, caches, features, labels, split, tmp_path, "cpu", run,
               "C4_noise_mix", 42, {"test": True})
    assert torch.load(tmp_path / "latest.pt", weights_only=True)["epoch"] == 3
    assert predictions_on and all(np.array_equal(indices, split.val) for indices in predictions_on)


def test_calibration_uses_fixed_query_and_reports_matched_fbcca(runner, tmp_path):
    import pandas as pd
    manifest = pd.DataFrame([{"sample_id": f"s{s}_c{c}_r{r}", "subject_id": f"s{s}",
                              "dataset_id": "beta", "label": c}
                             for s in range(6) for c in range(4) for r in range(4)])
    caches = sample_caches(len(manifest))
    labels = manifest.label.to_numpy()
    split = SimpleNamespace(train=np.arange(32), val=np.arange(32, 64), test=np.arange(64, 96))
    features = runner.feature_views(caches, split.train, tmp_path)
    model = runner.ChannelEvidenceGate("adaptive")
    run = SimpleNamespace(summary={})
    rows = runner.calibration(model, caches, features, labels, manifest, split, "cpu", 42, tmp_path, run)
    assert len(rows) == 9
    assignment = pd.read_csv(tmp_path / "calibration_test_split.csv")
    assert not assignment.sample_id.duplicated().any()
    assert assignment.role.eq("query").sum() == 16
    curve = pd.read_csv(tmp_path / "calibration_test.csv")
    assert set(curve.query_trials) == {8}
    assert curve.groupby("condition").fbcca_query_accuracy.mean().between(0, 1).all()
    assert len(run.summary) == 18
