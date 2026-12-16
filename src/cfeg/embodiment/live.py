"""A single-user SSVEP decoder. Only a finished EEG window is required at step()."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from scipy.signal import cheb1ord, cheby1
from cfeg.baselines.fbcca import apply_filterbank

from .signal import BANKS, remove_line
from .tokens import tokens
from .transfer import encode, ContextDecoder


def low_frequency_bank():
    """For protocols with a minimum target below the 8 Hz reference bank."""
    filters = []
    for low in (4, 8, 12, 16, 20):
        n, wn = cheb1ord([low, 90], [low - 2, 98], 3, 40, fs=200)
        filters.append(cheby1(n, 0.5, wn, btype="bandpass", fs=200, output="sos"))
    return filters


class OnlineSSVEP:
    """Keep separate instances per client and headset. Clear on reattachment.

    Inputs match the study's normalized 8 by 400 window, not a continuous raw
    device buffer. Frequencies are in Hz, stimulus phases in radians. This
    approximates sequential operation within a synchronized SSVEP session.
    """

    def __init__(self, nets, freq, phase, bank="standard"):
        if bank not in ("low", "standard"):
            raise ValueError("Unknown band selection")
        self.filters = low_frequency_bank() if bank == "low" else BANKS
        self.models = tuple(m.eval().cpu() for m in nets)
        self.freq = np.array(freq, dtype=float, copy=True)
        self.phase = np.array(phase, dtype=float, copy=True)
        if (
            not self.models
            or self.freq.ndim != 1
            or self.phase.shape != self.freq.shape
            or not np.isfinite(self.phase).all()
            or not np.isfinite(self.freq).all()
            or len(self.freq) < 2
            or len(set(self.freq)) != len(self.freq)
            or self.freq.min() <= 0
            or self.freq.max() * 5 >= 100
        ):
            raise ValueError("Specify the protocol's candidate frequencies and phases")
        self.kernel = np.exp(-0.5 * np.subtract.outer(self.freq, self.freq) ** 2).astype(np.float32)
        self.reset()

    @classmethod
    def load(cls, path):
        cp = torch.load(Path(path), map_location="cpu", weights_only=True)
        if cp["format"] not in ("cfeg-v9.1", "cfeg-v10.1"):
            raise ValueError("Unexpected decoder bundle")
        if (
            cp.get("n_samples") != 400
            or cp.get("sfreq") != 200
            or len(cp.get("channel_order", [])) != 8
        ):
            raise ValueError("Unsupported acquisition layout")
        nets = []
        for state in cp["states"]:
            if cp["format"] == "cfeg-v10.1":
                from .reliability import ReliableDecoder

                net = ReliableDecoder(cp["variant"])
            else:
                net = ContextDecoder()
            net.load_state_dict(state)
            nets.append(net)
        decoder_type = RelativeSSVEP if cp["format"] == "cfeg-v10.1" else cls
        decoder = decoder_type(
            nets, cp["frequency_hz"], cp["phase_rad"], bank=cp.get("bank", "standard")
        )
        decoder.channel_order = tuple(cp["channel_order"])
        return decoder

    def reset(self):
        n = len(self.freq)
        self.mass = np.zeros(n + 1, np.float32)
        self.sums = np.zeros((n + 1, 8, 16), np.float32)
        self.elapsed = 0

    def _memory(self, vec):
        # No recording order, block, feedback, test-set or future samples here.
        mean = self.sums / self.mass[:, None, None].clip(1.0e-7)

        def similarity(template):
            # Match the reduction used by transfer.context, even at near-ties.
            raw = np.einsum("khd,khd->kh", vec, template)
            return raw, raw / np.linalg.norm(template, axis=-1).clip(1.0e-7)

        return np.concatenate([*similarity(mean[:1]), *similarity(mean[1:])], axis=-1)

    def _add(self, vec, index, confidence):
        w = np.concatenate([np.ones(1, np.float32), self.kernel[index]]) * confidence
        self.sums += w[:, None, None] * vec[index]
        self.mass += w
        self.elapsed += 1

    def _features(self, window):
        a = np.asarray(window)
        if a.shape != (8, 400) or not np.isfinite(a).all():
            raise ValueError("Expected one finite 8-channel window at 200 Hz for 2 s")
        if np.all(a.std(-1) < 1.0e-10):
            raise ValueError("Empty signal")
        wave = apply_filterbank(remove_line(a[None]), self.filters)
        return tokens(wave - wave.mean(-1, keepdims=True), self.freq, self.phase)[0]

    def step(self, window):
        """Emit a decision and only then store the fixed teacher's guess."""
        return self.step_tokens(self._features(window))

    @torch.inference_mode()
    def step_tokens(self, features):
        if features.shape != (len(self.freq), 165) or not np.isfinite(features).all():
            raise ValueError("Unexpected candidate features")
        x, v, teacher, confidence = encode(features[None])
        history = self._memory(v[0])[None]
        g = torch.tensor([[min(float(self.mass[0]) / 3.0, 1.0)]], dtype=torch.float32)
        scores = [net(torch.from_numpy(x), torch.from_numpy(history), g) for net in self.models]
        base, live = (torch.stack(parts).mean(0)[0].numpy() for parts in zip(*scores))
        index = int(live.argmax())
        decision = {
            "candidate": index,
            "frequency_hz": float(self.freq[index]),
            "stateless_candidate": int(base.argmax()),
            "teacher_candidate": int(teacher[0]),
            "earlier_windows": self.elapsed,
            "scores": live,
        }
        self._add(v[0], teacher[0], confidence[0])
        return decision

    def add_known_example(self, window, candidate):
        """Optional paid calibration. Never called in zero-label mode."""
        if not isinstance(candidate, (int, np.integer)) or not 0 <= candidate < len(self.freq):
            raise ValueError("Invalid known candidate")
        _, v, _, _ = encode(self._features(window)[None])
        self._add(v[0], candidate, np.float32(1.0))


class RelativeSSVEP(OnlineSSVEP):
    """A second set of statistics cancels a common phase rotation per harmonic."""

    def reset(self):
        super().reset()
        self.relative_sums = np.zeros_like(self.sums)
        self.mass_squared = np.float32(0)

    def _memory(self, vec):
        from .reliability import relative

        timed = super()._memory(vec)
        angle = relative(vec)
        template = self.relative_sums / self.mass[:, None, None].clip(1.0e-7)
        pairs = []
        for part in (template[:1], template[1:]):
            raw = np.einsum("khd,khd->kh", angle, part)
            pairs.extend([raw, raw / np.linalg.norm(part, axis=-1).clip(1e-7)])
        num = (self.sums[0] ** 2).sum(-1) - self.mass_squared
        den = self.mass[0] * self.mass[0] - self.mass_squared + np.float32(1.0)
        agreement = np.broadcast_to((num / den).clip(-1, 1), (len(vec), 8))
        return np.concatenate([timed, *pairs, agreement], axis=-1)

    def _add(self, vec, index, confidence):
        from .reliability import relative

        weights = np.concatenate([np.ones(1, np.float32), self.kernel[index]]) * confidence
        self.relative_sums += weights[:, None, None] * relative(vec[index])
        self.mass_squared += confidence * confidence
        super()._add(vec, index, confidence)
