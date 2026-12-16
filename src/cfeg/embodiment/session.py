"""Exported V11 decoder, with one pair of causal memories for each source seed."""

from pathlib import Path

import numpy as np
import torch

from .episodic import EpisodicDecoder, kernel
from .live import OnlineSSVEP
from .transfer import encode


class EpisodicSession(OnlineSSVEP):
    """One new instance, or a reset, for each participant and device session."""

    @classmethod
    def load(cls, path):
        cp = torch.load(Path(path), weights_only=True, map_location="cpu")
        if (
            cp["format"] != "cfeg-v11.1"
            or cp["n_samples"] != 400
            or cp["sfreq"] != 200
            or len(cp["channel_order"]) != 8
            or cp["arm"] not in ("soft", "hard", "wet", "dry", "joint")
        ):
            raise ValueError("Unsupported V11 export")
        models = []
        for state in cp["states"]:
            net = EpisodicDecoder("hard" if cp["arm"] == "hard" else "soft")
            if cp["arm"] in ("wet", "dry", "joint"):
                net.attach()
            net.load_state_dict(state)
            models.append(net)
        result = cls(models, cp["frequency_hz"], cp["phase_rad"])
        result.channel_order = tuple(cp["channel_order"])
        result.arm = cp["arm"]
        result.fold = cp["fold"]
        return result

    def reset(self):
        self.elapsed = 0
        self.paid = 0
        self.states = [None] * len(self.models)
        self.smooth = kernel(torch.as_tensor(self.freq, dtype=torch.float32))

    def add_known_example(self, window, candidate):
        """Only a prior can contain labels. Never accept labels partway through scoring."""
        if self.elapsed != self.paid:
            raise ValueError("Start a fresh session before providing calibration data")
        if not isinstance(candidate, (int, np.integer)) or not 0 <= candidate < len(self.freq):
            raise ValueError("Invalid calibration label")
        self._advance(self._features(window), int(candidate))
        self.paid += 1

    @torch.inference_mode()
    def _advance(self, features, known):
        if features.shape != (len(self.freq), 165) or not np.isfinite(features).all():
            raise ValueError("Unexpected input signal features")
        x, v, _, _ = encode(features[None])
        z = torch.from_numpy(x[0])
        a = torch.from_numpy(v[0])
        answers = []
        updates = []
        for net, state in zip(self.models, self.states):
            stages, new_state = net.step(z, a, self.smooth, state, known)
            answers.append(torch.stack(stages))
            updates.append(new_state)
        scores = torch.stack(answers).mean(0).numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Invalid prediction")
        index = int(scores[-1].argmax())
        item = {
            "candidate": index,
            "frequency_hz": float(self.freq[index]),
            "earlier_windows": self.elapsed,
            "stateless_candidate": int(scores[0].argmax()),
            "first_pass_candidate": int(scores[1].argmax()),
            "scores": scores[-1],
        }
        self.states = updates
        self.elapsed += 1
        return item

    def step_tokens(self, features):
        return self._advance(features, None)

    def step(self, window):
        """Use only current and earlier signals for this decision."""
        return self.step_tokens(self._features(window))
