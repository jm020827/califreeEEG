"""Adapter for the pinned official SPERA implementation and local checkpoints.

Real experiments require weights explicitly. Random encoders are confined to an
explicit runtime smoke mode and are never a fallback for missing checkpoints.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from cfeg.assets.errors import MissingAssetError
from cfeg.data.preprocess import CanonicalChannelMap
from cfeg.models.backbones.base import BackboneOutput, EEGBackbone

SPERA_SOURCE_REVISION = "f9665265d2e283b8938f10207ff11e40d890e2ad"


def spera_paths(cfg=None):
    cfg = cfg or {}
    base = Path(os.environ.get("CFEG_SPERA_ROOT", "/mnt/ssd3/jm020827/cache/califreeEEG/spera"))
    source = Path(cfg.get("source_root") or os.environ.get("CFEG_SPERA_SOURCE", base / "source"))
    checkpoint = Path(cfg.get("checkpoint_dir") or os.environ.get(
        "CFEG_SPERA_CHECKPOINT", base / "checkpoints/spera_small"))
    return source.expanduser().resolve(), checkpoint.expanduser().resolve()


def checkpoint_status(checkpoint):
    checkpoint = Path(checkpoint)
    required = ("config.json", "pytorch_model.bin")
    missing = [name for name in required if not (checkpoint / name).is_file()]
    report = {"checkpoint_dir": str(checkpoint), "ready": not missing, "missing": missing}
    if not missing:
        config = json.loads((checkpoint / "config.json").read_text())
        report.update({"d_model": config.get("d_model", 512),
                       "sample_rate": config.get("sample_rate", 200)})
        if report["sample_rate"] != 200:
            raise ValueError("The SSVEP comparison requires a 200 Hz SPERA checkpoint")
    return report


def load_spera_api(source, expected_revision=SPERA_SOURCE_REVISION):
    source = Path(source).resolve()
    if not (source / "spera/encoder.py").is_file():
        raise MissingAssetError(f"SPERA source missing under {source}. Run scripts/prepare_spera.py")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if expected_revision and revision != expected_revision:
        raise ValueError(f"SPERA source revision changed: {revision}; expected {expected_revision}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    package = importlib.import_module("spera")
    if Path(package.__file__).resolve().parent != source / "spera":
        raise ValueError("A different installed spera package is shadowing the selected source")
    encoder = importlib.import_module("spera.encoder").EEGEncoder
    model_config = importlib.import_module("spera.config").EEGModelConfig
    return encoder, model_config, revision


def montage_coordinates(channel_ids=None):
    """Use explicit MNE montage locations; unresolved CB electrodes are excluded."""
    try:
        import mne
    except ImportError as exc:
        raise MissingAssetError("SPERA electrode mapping requires mne; install the spera extra") from exc
    channels = CanonicalChannelMap.from_yaml()
    locations = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    locations = {name.upper(): value for name, value in locations.items()}
    requested = list(range(1, 65)) if channel_ids is None else [int(i) for i in channel_ids]
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("Requested channel ids must be nonempty and unique")
    kept, xyz, missing = [], [], []
    for channel_id in requested:
        if channel_id not in channels.id_to_name:
            raise ValueError(f"Unknown canonical channel id {channel_id}")
        name = channels.id_to_name[channel_id]
        if name.upper() not in locations:
            missing.append(name)
            continue
        kept.append(channel_id)
        xyz.append(locations[name.upper()])
    if not kept:
        raise ValueError("No requested channels have montage coordinates")
    return kept, torch.from_numpy(np.asarray(xyz, dtype=np.float32)), missing


class SPERABackbone(EEGBackbone):
    supports_prompt_tokens = False

    def __init__(self, cfg):
        super().__init__()
        source, checkpoint = spera_paths(cfg)
        self.random_smoke = bool(cfg.get("allow_random_smoke", False))
        # Fail before importing/initializing the encoder when real weights are absent.
        status = checkpoint_status(checkpoint)
        if not self.random_smoke and not status["ready"]:
            raise MissingAssetError(
                f"SPERA pretrained checkpoint missing: {checkpoint}; need config.json and "
                "pytorch_model.bin. Official weights are not publicly released as of the "
                "preparation audit. A randomly initialized encoder is not a pretrained comparison."
            )
        encoder, model_config, self.source_revision = load_spera_api(
            source, cfg.get("source_revision", SPERA_SOURCE_REVISION)
        )
        if self.random_smoke:
            config_file = Path(cfg.get("smoke_config") or source / "configs/model/spera_tiny_18m.json")
            self.encoder = encoder(model_config.from_json(str(config_file)))
        else:
            self.encoder = encoder.from_pretrained(str(checkpoint), map_location="cpu")
        self.d_model = int(self.encoder.cfg.d_model)
        if int(self.encoder.cfg.sample_rate) != 200:
            raise ValueError("SPERA checkpoint requires a different sampling rate")
        self.patch_samples = int(self.encoder.patch_samples)
        self.freeze = bool(cfg.get("freeze", True))
        if self.freeze:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        ids, coords, missing = montage_coordinates(cfg.get("channel_ids"))
        self.channel_ids = ids
        self.excluded_channels = missing
        self.register_buffer("selected_indices", torch.tensor([i - 1 for i in ids]))
        self.register_buffer("coordinates", coords)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def forward(self, x, cond, prompt_tokens=None, return_tokens=False):
        if prompt_tokens is not None:
            raise ValueError("SPERA comparison does not support REVE-specific prompt fusion")
        if x.ndim != 3 or x.shape[0] == 0 or x.shape[-1] < self.patch_samples or x.shape[-1] % self.patch_samples:
            raise ValueError("SPERA input must contain complete, nonempty time patches")
        if x.shape[1] <= int(self.selected_indices.max()):
            raise ValueError("SPERA input must preserve canonical channel slots before channel selection")
        if not x.is_floating_point():
            raise ValueError("SPERA EEG input must be floating point")
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite SPERA input")
        sfreq = cond.get("sfreq_processed_float")
        if not isinstance(sfreq, torch.Tensor) or sfreq.shape != (len(x),) or not torch.allclose(
            sfreq.float(), torch.full_like(sfreq.float(), 200)
        ):
            raise ValueError("SPERA comparison requires explicitly specified 200 Hz input")
        for field in ("channel_mask", "channel_ids"):
            value = cond.get(field)
            if not isinstance(value, torch.Tensor) or value.shape != x.shape[:2]:
                raise ValueError(f"SPERA {field} must match EEG batch and canonical channel slots")
        mask = cond["channel_mask"].bool().index_select(1, self.selected_indices)
        if not mask.all():
            raise ValueError("This comparison requires all selected channels; padded missing channels are unsupported")
        ids = cond["channel_ids"].index_select(1, self.selected_indices)
        expected = self.selected_indices.add(1).expand_as(ids)
        if not torch.equal(ids, expected):
            raise ValueError("SPERA input channel identities disagree with canonical slot order")
        selected = x.index_select(1, self.selected_indices)
        coords = self.coordinates.to(dtype=x.dtype).unsqueeze(0).expand(len(x), -1, -1)
        if self.freeze:
            with torch.no_grad():
                tokens = self.encoder(selected, coords)
        else:
            tokens = self.encoder(selected, coords)
        if not torch.isfinite(tokens).all():
            raise ValueError("SPERA produced nonfinite tokens")
        return BackboneOutput(h=tokens.mean(1), tokens=tokens if return_tokens else None,
                              aux={"spera_random_smoke": torch.tensor(self.random_smoke, device=x.device)})
