"""Audit consequential corpus choices without network or large assets."""
import importlib.util
from pathlib import Path

import mne
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'prepare_spera_corpus', Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_spera_corpus.py'
)
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)


def test_subject_split_is_disjoint_stable_and_order_independent():
    subjects = np.repeat(np.arange(1, 110), 12)
    mapping, groups = corpus.subject_partition(subjects)
    assert [len(group) for group in groups] == [65, 22, 22]
    assert len(mapping) == 109
    assert all(not set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i))
    assert corpus.subject_partition(subjects[::-1]) == (mapping, groups)


def test_mat_reference_derivation_is_not_assigned_a_fake_scalp_position():
    names = ['Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8', 'T3', 'T4', 'C3', 'C4',
             'T5', 'T6', 'P3', 'P4', 'O1', 'O2', 'Fz', 'Cz', 'Pz']
    raw = mne.io.RawArray(np.zeros((21, 100)),
                          mne.create_info(['EEG ' + n for n in names] + ['EEG A2-A1', 'ECG ECG'],
                                          500, ch_types='eeg'), verbose='ERROR')
    selected, coords, picks = corpus.montage_names(raw, 'mental_arithmetic')
    assert selected == names
    assert picks == list(range(19))
    assert coords.shape == (19, 3)
    assert np.isfinite(coords).all()


def test_missing_mi_electrodes_are_rejected_instead_of_silently_padded():
    raw = mne.io.RawArray(np.zeros((2, 100)), mne.create_info(['C3.', 'C4.'], 160, ch_types='eeg'), verbose='ERROR')
    with pytest.raises(ValueError, match='expected 64'):
        corpus.montage_names(raw, 'physionet_mi')


def test_preprocessor_preserves_motor_band_and_exact_four_second_length():
    time = np.arange(160 * 8) / 160
    source = np.sin(2 * np.pi * 12 * time) + .4 * np.sin(2 * np.pi * 60 * time)
    raw = mne.io.RawArray(source[None, :], mne.create_info(['C3'], 160, ch_types='eeg'), verbose='ERROR')
    processed = corpus.processed_signal(raw, [0], 60)
    assert processed.shape == (1, 1600)
    assert processed[:, 400:1200].shape[-1] == 800
    frequencies = np.fft.rfftfreq(1600, 1 / 200)
    amplitudes = abs(np.fft.rfft(processed[0]))
    assert amplitudes[np.argmin(abs(frequencies - 12))] > 10 * amplitudes[np.argmin(abs(frequencies - 60))]


def test_catalog_covers_paper_counts_but_bulk_collection_is_deferred():
    import json
    catalog = json.loads((Path(__file__).resolve().parents[1] / 'configs/data/spera_corpus_catalog.json').read_text())
    assert sum(row['role'] == 'pretrain' for row in catalog['datasets']) == 106
    assert sum(row['role'] == 'downstream' for row in catalog['datasets']) == 9
    assert set(catalog['active_collection_scope']) == {'PhysioNet-MI', 'MAT'}
    assert catalog['other_datasets_status'].startswith('deferred_by_user_request')


def test_completed_partial_download_is_verified_and_recovered_without_network(tmp_path, monkeypatch):
    import hashlib
    target = tmp_path / 'sample.edf'
    payload = b'complete payload from a process interrupted before atomic rename'
    target.with_suffix('.edf.part').write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(corpus.requests, 'get', lambda *a, **kw: pytest.fail('Unexpected network request'))
    result = corpus.download('https://publisher.invalid/sample.edf', target, expected)
    assert target.read_bytes() == payload
    assert result['publisher_checksum_verified']
    assert result['sha256'] == expected
