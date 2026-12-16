from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_spera_benchmark
    return run_spera_benchmark


def test_subject_split_rejects_leakage_and_missing_classes(benchmark):
    labels = np.tile(np.arange(4), 6)
    subjects = np.repeat(np.arange(6), 4)
    splits = np.repeat([0, 0, 1, 1, 2, 2], 4)
    groups = benchmark.validate_split(labels, subjects, splits)
    assert list(map(len, groups)) == [8, 8, 8]
    leaking = subjects.copy()
    leaking[8:12] = 0
    with pytest.raises(ValueError, match="Subject leakage"):
        benchmark.validate_split(labels, leaking, splits)
    missing = labels.copy()
    missing[splits == 2] = 0
    with pytest.raises(ValueError, match="every class"):
        benchmark.validate_split(missing, subjects, splits)


def test_noise_is_exact_snr_and_batch_invariant(benchmark):
    x = np.random.default_rng(1).normal(size=(7, 4, 800)).astype(np.float32)
    indices = np.array([1, 55, 92, 4, 66, 9, 103])
    noisy = benchmark.deterministic_noise(x, indices, 10)
    smaller_batches = np.concatenate([benchmark.deterministic_noise(x[:3], indices[:3], 10),
                                      benchmark.deterministic_noise(x[3:], indices[3:], 10)])
    np.testing.assert_array_equal(noisy, smaller_batches)
    snr = 10 * np.log10(np.mean(x ** 2, -1) / np.mean((noisy - x) ** 2, -1))
    np.testing.assert_allclose(snr, 10, atol=1e-5)
    np.testing.assert_array_equal(benchmark.deterministic_noise(x, indices, None), x)
    assert not np.shares_memory(x, noisy)


def test_balanced_accuracy_differs_from_majority_accuracy(benchmark):
    labels = np.array([0, 0, 0, 1])
    logits = np.tile([1, 0], (4, 1))
    result = benchmark.metrics(labels, logits, np.array([1, 1, 2, 2]), 2)
    assert result["accuracy"] == 0.75
    assert result["balanced_accuracy"] == 0.5


def test_best_validation_checkpoint_and_resume(benchmark, tmp_path):
    from types import SimpleNamespace
    import torch
    labels = np.tile(np.arange(2), 12)
    subjects = np.repeat(np.arange(6), 4)
    splits = np.repeat([0, 0, 1, 1, 2, 2], 4)
    groups = benchmark.validate_split(labels, subjects, splits)
    x = np.stack([1 - labels, labels], -1).astype(np.float32)
    arrays = {"labels": labels, "subjects": subjects}
    args = SimpleNamespace(output=tmp_path, model="reve_linear", learning_rate=0.1,
                           weight_decay=0.0, epochs=2, patience=5, seed=42,
                           batch_size=4, linear_batch_size=4, max_hours=1)
    run = SimpleNamespace(log=lambda *a, **kw: None, summary={})
    identity = {"test": True}
    model = torch.nn.Linear(2, 2)
    training = benchmark.fit(args, model, x, arrays, groups, torch.device("cpu"), run, identity)
    assert training["completed_epochs"] == 2
    args.epochs = 3
    restored = torch.nn.Linear(2, 2)
    training = benchmark.fit(args, restored, x, arrays, groups, torch.device("cpu"), run, identity)
    assert training["completed_epochs"] == 3
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, best["model"][key])
    assert (tmp_path / "history.csv").exists()


def test_local_pretraining_provenance_rejects_heldout_sample(benchmark, tmp_path):
    import json
    import pandas as pd
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "complete.json").write_text(json.dumps({"complete": True}))
    records = pd.DataFrame({"dataset": ["corpus", "corpus"], "index": [0, 1],
                            "subject": [1, 1], "split": ["train", "train"]})
    path = tmp_path / "sample_manifest.csv"
    records.to_csv(path, index=False)
    (tmp_path / "complete.json").write_text(json.dumps({"n_samples": 2,
        "identity": {"corpus": benchmark.sha256_file(root / "complete.json")},
        "val_or_test_in_shards": False, "labels_in_shards": False}))
    arrays = {"split": np.array([0, 0, 1]), "subjects": np.array([1, 1, 2])}
    assert benchmark.validate_pretraining_provenance(path, root, arrays)["this_dataset_train_examples"] == 2
    records.loc[1, "index"] = 2
    records.loc[1, "subject"] = 2
    records.to_csv(path, index=False)
    with pytest.raises(ValueError, match="held-out"):
        benchmark.validate_pretraining_provenance(path, root, arrays)


def test_fbcca_reference_uses_explicit_class_and_channel_order(benchmark):
    from run_spera_ssvep_reference import OCCIPITAL_NAMES, reference_inputs
    class_map = {str(i): {"stimulus_frequency_hz": 8 + 0.2 * i} for i in range(40)}
    names = list(reversed(OCCIPITAL_NAMES))
    frequencies, channels = reference_inputs({"channel_names": names}, class_map, np.arange(40))
    assert [names[i] for i in channels] == OCCIPITAL_NAMES
    assert len(frequencies) == 40
    class_map["1"]["stimulus_frequency_hz"] = 8.4
    with pytest.raises(ValueError, match="mapping"):
        reference_inputs({"channel_names": names}, class_map, np.arange(40))
