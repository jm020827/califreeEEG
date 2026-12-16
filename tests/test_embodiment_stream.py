"""Causal and split invariants for the 15 December SSVEP study, no external data."""

import numpy as np
import pytest
import torch

from cfeg.embodiment.episodic import EpisodicDecoder, kernel
from cfeg.embodiment.live import OnlineSSVEP, RelativeSSVEP
from cfeg.embodiment.protocol import FREQ, folds
from cfeg.embodiment.reliability import ReliableDecoder, dual_history
from cfeg.embodiment.session import EpisodicSession
from cfeg.embodiment.transfer import ContextDecoder, context, encode, evidence


def sample(n=9):
    x = np.random.default_rng(3802).normal(size=(n, 12, 165)).astype(np.float32)
    x[..., 160:] = np.abs(x[..., 160:]) / 15
    return x


def test_excluded_participants_appear_exactly_once():
    held = []
    for _, _, train, valid, test in folds():
        assert set(train).isdisjoint(valid)
        assert set(train).isdisjoint(test)
        assert set(test).isdisjoint(valid)
        assert set(range(5)).issubset(train)
        assert len(train) + len(valid) + len(test) == 102
        held.extend(test.tolist())
    assert sorted(held) == list(range(5, 102))


@pytest.mark.parametrize("relative", [True, False])
def test_v9_and_v10_memory_read_precedes_write(relative):
    t = sample()
    static, vec, chosen, weight = encode(t)
    phase = np.arange(len(FREQ)) % 4 * np.pi / 2
    if relative:
        model = ReliableDecoder("dual_both").eval()
        client = RelativeSSVEP([model], FREQ, phase)
        memory, gate = dual_history(vec, FREQ, chosen, weight)
    else:
        model = ContextDecoder().eval()
        client = OnlineSSVEP([model], FREQ, phase)
        memory, gate = context(vec, FREQ, evidence(vec, chosen, weight))
    a, b = model(*(torch.from_numpy(x) for x in (static, memory, gate)))
    assert torch.equal(a[0], b[0])
    rows = [client.step_tokens(x) for x in t]
    assert [r["earlier_windows"] for r in rows] == list(range(len(t)))
    np.testing.assert_allclose(
        np.stack([r["scores"] for r in rows]), b.detach().numpy(), atol=2e-5, rtol=1e-5
    )
    client.reset()
    np.testing.assert_array_equal(client.step_tokens(t[0])["scores"], rows[0]["scores"])


@pytest.mark.parametrize("mode", ["hard", "soft", "joint"])
@pytest.mark.parametrize("prior", [0, 3])
def test_episodic_memory_only_depends_on_prefix(mode, prior):
    t = sample()
    z, v, _, _ = encode(t)
    x, vec = (torch.from_numpy(a[None]) for a in (z, v))
    smooth = kernel(torch.as_tensor(FREQ, dtype=torch.float32))
    known = torch.tensor([[0, 7, 3]]) if prior else None
    model = EpisodicDecoder("soft" if mode == "joint" else mode)
    if mode == "joint":
        model.attach()
        assert all(
            p.requires_grad == name.startswith("physical.") for name, p in model.named_parameters()
        )
    model.eval()
    with torch.inference_mode():
        outputs = model(x, vec, smooth, known)
        future_x, future_vec = x.clone(), vec.clone()
        future_x[:, 6:] = -future_x[:, 6:]
        future_vec[:, 6:] = -future_vec[:, 6:]
        changed = model(future_x, future_vec, smooth, known)
        for a, b in zip(outputs, changed):
            torch.testing.assert_close(a[:, : 6 - prior], b[:, : 6 - prior], atol=1e-6, rtol=0.0)
        if not prior:
            assert torch.equal(outputs[0][:, 0], outputs[-1][:, 0])
        state = None
        scores = []
        for j in range(len(t)):
            y = int(known[0, j]) if j < prior else None
            out, state = model.step(x[0, j], vec[0, j], smooth, state, y)
            assert state.shape == (2, 13, 129)
            if j >= prior:
                scores.append(out[-1])
        torch.testing.assert_close(torch.stack(scores), outputs[-1][0], atol=2e-5, rtol=1e-5)


def test_no_midstream_labels_or_invisible_updates():
    decoder = EpisodicSession([EpisodicDecoder()], FREQ, np.zeros_like(FREQ))
    first = decoder.step_tokens(sample(1)[0])
    assert first["earlier_windows"] == 0
    with pytest.raises(ValueError, match="fresh session"):
        decoder.add_known_example(np.ones((8, 400)), 2)
    with pytest.raises(ValueError, match="finite"):
        decoder.step(np.full((8, 400), np.nan))
    assert decoder.paid == 0 and decoder.elapsed == 1
    decoder.reset()
    assert decoder.states == [None] and decoder.paid == decoder.elapsed == 0


def test_no_order_feature_and_consistent_candidate_relabeling():
    z, v, _, _ = encode(sample())
    x, vec = (torch.from_numpy(a[None]) for a in (z, v))
    hz = torch.tensor(FREQ, dtype=torch.float32)
    perm = torch.tensor([10, 2, 4, 8, 3, 9, 5, 11, 7, 0, 6, 1])
    model = EpisodicDecoder().eval()
    with torch.inference_mode():
        a = model(x, vec, kernel(hz))[-1]
        b = model(x[:, :, perm], vec[:, :, perm], kernel(hz[perm]))[-1]
    torch.testing.assert_close(a[:, :, perm], b, atol=1e-5, rtol=1e-5)
