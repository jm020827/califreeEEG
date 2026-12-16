from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cfeg.assets.errors import MissingAssetError
from cfeg.models.backbones import spera


def condition(batch=2, channels=64):
    return {
        "sfreq_processed_float": torch.full((batch,), 200.0),
        "channel_mask": torch.ones(batch, channels, dtype=torch.bool),
        "channel_ids": torch.arange(1, channels + 1).expand(batch, -1).clone(),
    }


@pytest.fixture
def fake_api(monkeypatch):
    pytest.importorskip("mne")

    class Encoder(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.patch_samples = 200
            self.projection = nn.Linear(200, cfg.d_model)

        def forward(self, x, coords):
            assert coords.shape == (*x.shape[:2], 3)
            return self.projection(x.unfold(-1, 200, 200)).flatten(1, 2)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls(SimpleNamespace(d_model=8, sample_rate=200))

    config = SimpleNamespace(from_json=lambda _: SimpleNamespace(d_model=8, sample_rate=200))
    monkeypatch.setattr(spera, "load_spera_api", lambda *args: (Encoder, config, spera.SPERA_SOURCE_REVISION))


def test_missing_official_checkpoint_never_initializes_random_model(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("The encoder must not initialize before missing pretrained weights are rejected")

    monkeypatch.setattr(spera, "load_spera_api", forbidden)
    with pytest.raises(MissingAssetError, match="randomly initialized"):
        spera.SPERABackbone({"checkpoint_dir": str(tmp_path)})
    assert spera.checkpoint_status(tmp_path)["missing"] == ["config.json", "pytorch_model.bin"]


def test_montage_preserves_requested_order_and_excludes_unmapped_electrodes():
    pytest.importorskip("mne")
    ids, xyz, missing = spera.montage_coordinates()
    assert len(ids) == 62 and xyz.shape == (62, 3)
    assert set(missing) == {"CB1", "CB2"}
    selected = [63, 61, 62, 48]
    selected_ids, selected_xyz, _ = spera.montage_coordinates(selected)
    assert selected_ids == selected
    torch.testing.assert_close(selected_xyz, xyz[[ids.index(i) for i in selected]])
    for invalid in ([], [1, 1], [0], [65]):
        with pytest.raises(ValueError):
            spera.montage_coordinates(invalid)


@pytest.mark.parametrize("freeze", [True, False])
def test_smoke_tokens_pooling_and_frozen_train_behavior(tmp_path, fake_api, freeze):
    model = spera.SPERABackbone({"checkpoint_dir": tmp_path, "allow_random_smoke": True, "freeze": freeze})
    model.train()
    assert model.encoder.training is not freeze
    assert all(parameter.requires_grad is not freeze for parameter in model.encoder.parameters())
    output = model(torch.randn(2, 64, 400), condition(), return_tokens=True)
    assert output.tokens.shape == (2, 124, 8)
    torch.testing.assert_close(output.h, output.tokens.mean(1))
    assert output.aux["spera_random_smoke"].item() is True
    assert output.h.requires_grad is not freeze
    if not freeze:
        output.h.square().sum().backward()
        assert model.encoder.projection.weight.grad is not None


def test_pretrained_mode_has_no_smoke_marker(tmp_path, fake_api):
    (tmp_path / "config.json").write_text('{"sample_rate": 200, "d_model": 8}')
    (tmp_path / "pytorch_model.bin").write_bytes(b"loader-is-mocked-for-this-test")
    model = spera.SPERABackbone({"checkpoint_dir": tmp_path})
    output = model(torch.randn(2, 64, 400), condition())
    assert output.tokens is None
    assert output.aux["spera_random_smoke"].item() is False


def test_forward_rejects_wrong_signal_and_condition_contracts(tmp_path, fake_api):
    model = spera.SPERABackbone({"checkpoint_dir": tmp_path, "allow_random_smoke": True})
    x = torch.randn(2, 64, 400)
    with pytest.raises(ValueError, match="200 Hz"):
        model(x, {**condition(), "sfreq_processed_float": torch.full((2,), 250.0)})
    with pytest.raises(ValueError, match="200 Hz"):
        model(x, {**condition(), "sfreq_processed_float": torch.tensor(200.0)})
    for bad in (x[..., :399], x[:0], torch.ones(2, 64, 400, dtype=torch.long), x[:, :32]):
        with pytest.raises(ValueError):
            model(bad, condition())
    bad = x.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        model(bad, condition())
    broken = condition()
    broken["channel_ids"][:, 0] = 2
    with pytest.raises(ValueError, match="canonical slot order"):
        model(x, broken)
    broken = condition()
    broken["channel_mask"][0, 0] = False
    with pytest.raises(ValueError, match="all selected channels"):
        model(x, broken)
    with pytest.raises(ValueError, match="channel_mask"):
        model(x, {**condition(), "channel_mask": torch.ones(1, 64)})
    with pytest.raises(ValueError, match="prompt fusion"):
        model(x, condition(), prompt_tokens=torch.zeros(2, 1, 8))


def test_decoder_integration_uses_backbone_dimension(tmp_path, fake_api):
    from cfeg.models.full_model import ConditionedEEGDecoder

    model = ConditionedEEGDecoder({"model": {
        "backbone": {"name": "spera", "checkpoint_dir": tmp_path, "allow_random_smoke": True},
        "condition_encoder": {"enabled": False},
        "adapter": {"enabled": False},
        "latent": {"enabled": False},
        "n_classes": 40,
    }})
    output = model(torch.randn(2, 64, 400), condition())
    assert output.logits.shape == (2, 40)
    assert output.h.shape == (2, 8)
    assert torch.isfinite(output.logits).all()
