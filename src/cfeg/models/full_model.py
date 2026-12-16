from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from cfeg.constants import CATEGORICAL_VOCABS
from cfeg.models.adapters import BottleneckAdapter, ConditionedAdapter
from cfeg.models.backbones.reve import REVEBackbone
from cfeg.models.backbones.spera import SPERABackbone
from cfeg.models.backbones.tiny_transformer import TinyEEGTransformerBackbone
from cfeg.models.condition_encoder import ConditionEncoder
from cfeg.models.heads import ClassificationHead, HarmonicPowerPrior, HarmonicResidualGate
from cfeg.models.latent_nuisance import LatentNuisanceEncoder


@dataclass
class ModelOutput:
    logits: torch.Tensor
    logits_zero: torch.Tensor | None
    h: torch.Tensor
    prompt_tokens: torch.Tensor | None
    cond_vec: torch.Tensor | None
    z: torch.Tensor | None
    mu: torch.Tensor | None
    logvar: torch.Tensor | None
    aux: dict[str, torch.Tensor]


class ConditionedEEGDecoder(nn.Module):
    def __init__(self, cfg: dict, vocab_sizes: dict[str, int] | None = None):
        super().__init__()
        self.cfg = cfg
        model_cfg = cfg.get("model", cfg)
        self.model_cfg = model_cfg
        d_model = int(model_cfg.get("d_model", 128))
        backbone_cfg = model_cfg.get("backbone", {"name": "tiny_transformer"})
        name = backbone_cfg.get("name", "tiny_transformer")
        if name == "tiny_transformer":
            self.backbone = TinyEEGTransformerBackbone(
                c_max=int(model_cfg.get("c_max", 64)),
                t_len=int(model_cfg.get("t_len", 400)),
                d_model=d_model,
                patch_size=int(model_cfg.get("patch_size", 20)),
                depth=int(model_cfg.get("depth", 4)),
                n_heads=int(model_cfg.get("n_heads", 4)),
            )
        elif name == "reve":
            reve_cfg = dict(backbone_cfg)
            reve_cfg.setdefault("hf_model", "brain-bzh/reve-base")
            reve_cfg.setdefault("hf_positions", "brain-bzh/reve-positions")
            reve_cfg.setdefault("cache_dir", None)
            reve_cfg.setdefault("trust_remote_code", True)
            reve_cfg.setdefault("local_files_only", True)
            reve_cfg.setdefault("freeze", True)
            reve_cfg.setdefault("d_model", d_model)
            self.backbone = REVEBackbone(reve_cfg)
            d_model = self.backbone.d_model
        elif name == "spera":
            self.backbone = SPERABackbone(dict(backbone_cfg))
            d_model = self.backbone.d_model
        else:
            raise ValueError(f"Unknown backbone: {name}")

        ce_cfg = model_cfg.get("condition_encoder", {})
        self.condition_enabled = bool(ce_cfg.get("enabled", True))
        vocab_sizes = vocab_sizes or {name: len(vals) for name, vals in CATEGORICAL_VOCABS.items()}
        if self.condition_enabled:
            self.condition_encoder = ConditionEncoder(
                d_model=d_model,
                n_prompt_tokens=int(ce_cfg.get("n_prompt_tokens", 4)),
                vocab_sizes=vocab_sizes,
                n_cont_features=5,
                channel_vocab_size=int(model_cfg.get("c_max", 64)) + 1,
                fields=ce_cfg.get("fields"),
                include_continuous=bool(ce_cfg.get("include_continuous", True)),
                include_channels=bool(ce_cfg.get("include_channels", True)),
            )
        else:
            self.condition_encoder = None

        adapter_cfg = model_cfg.get("adapter", {})
        if adapter_cfg.get("enabled", True):
            if adapter_cfg.get("type") == "conditioned_feature_adapter":
                self.adapter = ConditionedAdapter(
                    d_model=d_model,
                    bottleneck_dim=int(adapter_cfg.get("bottleneck_dim", 32)),
                )
            else:
                self.adapter = BottleneckAdapter(
                    d_model=d_model,
                    bottleneck_dim=int(adapter_cfg.get("bottleneck_dim", 32)),
                )
        else:
            self.adapter = None

        latent_cfg = model_cfg.get("latent", {})
        self.latent_enabled = bool(latent_cfg.get("enabled", True))
        self.z_dim = int(latent_cfg.get("z_dim", 16)) if self.latent_enabled else 0
        self.z_dropout = float(latent_cfg.get("z_dropout", 0.0))
        if self.latent_enabled:
            self.latent = LatentNuisanceEncoder(d_model, d_model, self.z_dim)
        else:
            self.latent = None
        self.head = ClassificationHead(d_model, int(model_cfg.get("n_classes", 4)), self.z_dim)
        spectral_cfg = model_cfg.get("spectral_prior", {})
        self.spectral_combination = str(spectral_cfg.get("combination", "additive")).lower()
        if self.spectral_combination not in {"additive", "anchored_residual"}:
            raise ValueError(
                "spectral_prior.combination must be additive or anchored_residual"
            )
        if spectral_cfg.get("enabled", False):
            frequencies = spectral_cfg.get("frequencies_hz")
            if frequencies is None:
                start = float(spectral_cfg.get("frequency_start_hz", 8.0))
                step = float(spectral_cfg.get("frequency_step_hz", 0.2))
                frequencies = [
                    start + step * index for index in range(int(model_cfg.get("n_classes", 4)))
                ]
            self.spectral_prior = HarmonicPowerPrior(
                frequencies_hz=[float(value) for value in frequencies],
                sample_rate_hz=float(model_cfg.get("target_sfreq", 200.0)),
                n_samples=int(model_cfg.get("t_len", 400)),
                n_harmonics=int(spectral_cfg.get("n_harmonics", 5)),
                channel_ids=spectral_cfg.get("channel_ids"),
                logit_scale=float(spectral_cfg.get("logit_scale", 1.0)),
                trainable_scale=bool(spectral_cfg.get("trainable_scale", True)),
                harmonic_weighting=str(spectral_cfg.get("harmonic_weighting", "inverse")),
            )
        else:
            self.spectral_prior = None
        if self.spectral_combination == "anchored_residual" and self.spectral_prior is None:
            raise ValueError("anchored_residual requires model.spectral_prior.enabled=true")
        self.residual_gate = None
        if self.spectral_combination == "anchored_residual":
            gate_cfg = spectral_cfg.get("residual_gate", {})
            self.residual_gate = HarmonicResidualGate(
                d_model,
                initial_gate=float(gate_cfg.get("initial_gate", 0.02)),
                max_gate=float(gate_cfg.get("max_gate", 0.35)),
                normalize_logits=bool(gate_cfg.get("normalize_logits", True)),
            )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        projection_weight = state_dict.get("backbone.output_proj.weight")
        if projection_weight is not None and getattr(self.backbone, "output_proj", None) is None:
            out_features, in_features = projection_weight.shape
            self.backbone.output_proj = nn.Linear(in_features, out_features)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except TypeError:
            return super().load_state_dict(state_dict, strict=strict)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor],
        use_latent: bool | None = None,
        return_repr: bool = True,
    ) -> ModelOutput:
        prompt, cond_vec = (None, None)
        if self.condition_encoder is not None:
            prompt, cond_vec = self.condition_encoder(cond)
        if prompt is not None and not self.backbone.supports_prompt_tokens:
            raise RuntimeError(
                f"{type(self.backbone).__name__} does not support condition prompt tokens."
            )
        backbone_out = self.backbone(x, cond=cond, prompt_tokens=prompt, return_tokens=return_repr)
        h = backbone_out.h
        if self.adapter is not None:
            if isinstance(self.adapter, ConditionedAdapter):
                h = self.adapter(h, cond_vec)
            else:
                h = self.adapter(h)
        z = mu = logvar = None
        logits_zero = None
        use_latent = self.latent_enabled if use_latent is None else use_latent
        if self.latent_enabled:
            zero_z = torch.zeros((h.shape[0], self.z_dim), device=h.device, dtype=h.dtype)
            if self.training and use_latent and cond_vec is not None:
                mu, logvar = self.latent(h, cond_vec)
                z = self.latent.sample(mu, logvar)
                if self.z_dropout > 0:
                    keep = torch.rand((h.shape[0], 1), device=h.device) > self.z_dropout
                    z = torch.where(keep, z, zero_z)
            else:
                z = zero_z
            logits = self.head(h, z)
            logits_zero = self.head(h, zero_z)
        else:
            logits = self.head(h, None)
        learned_logits = logits
        learned_logits_zero = logits_zero
        spectral_logits = None
        residual_logits = gated_residual_logits = residual_gate = None
        if self.spectral_prior is not None:
            spectral_logits = self.spectral_prior(x, cond["channel_mask"])
            spectral_for_logits = spectral_logits.to(learned_logits.dtype)
            if self.spectral_combination == "additive":
                logits = learned_logits + spectral_for_logits
                if learned_logits_zero is not None:
                    logits_zero = learned_logits_zero + spectral_for_logits
            else:
                gated_residual_logits, residual_logits, residual_gate = self.residual_gate(
                    h, learned_logits
                )
                logits = spectral_for_logits + gated_residual_logits
                if learned_logits_zero is not None:
                    gated_zero, _, _ = self.residual_gate(h, learned_logits_zero)
                    logits_zero = spectral_for_logits + gated_zero
        return ModelOutput(
            logits=logits,
            logits_zero=logits_zero,
            h=h,
            prompt_tokens=prompt,
            cond_vec=cond_vec,
            z=z,
            mu=mu,
            logvar=logvar,
            aux={
                **backbone_out.aux,
                "learned_logits": learned_logits,
                **({"spectral_logits": spectral_logits} if spectral_logits is not None else {}),
                **({"residual_logits": residual_logits} if residual_logits is not None else {}),
                **(
                    {"gated_residual_logits": gated_residual_logits}
                    if gated_residual_logits is not None
                    else {}
                ),
                **({"residual_gate": residual_gate} if residual_gate is not None else {}),
            },
        )
