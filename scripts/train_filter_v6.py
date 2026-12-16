#!/usr/bin/env python3
"""Evaluate rank-restricted source-learned CCA filters with measured support cost."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from prepare_filter_v6 import check, OUT, PLAN
from cfeg.embodiment.protocol import ROOT, QUERY, folds, save, sha, progress, init_run
from cfeg.embodiment.signal import WEIGHTS

CONDITIONS = ("same", "cross", "cross_noise")
RANKS = (2, 4)
W0 = torch.tensor(WEIGHTS, dtype=torch.float32)
W = torch.tensor(np.arange(1, 5)[None, :] ** -np.array([[2.0], [1.75]]) + 0.25, dtype=torch.float32)


def load():
    if json.loads((OUT / "ready.json").read_text())["sha256"] != sha(PLAN):
        raise ValueError("Plan has changed")
    return {
        path.stem: torch.from_numpy(np.load(path, mmap_mode="c")).flatten(0, 2)
        for path in OUT.glob("*.npy")
    }


def pca(data, train, rank):
    # PCA across source query covariances only. Every device contributes equally.
    cov = data["cov"].view(102, 2, 72, 5, 8, 8)[train].mean((0, 1, 2))
    return torch.linalg.eigh(cov).eigenvectors[:, :, -rank:].contiguous()


def rho(top):
    # 12 independent per-target eigenvalues. Use the analytic form for rank two.
    n, b, r, _ = top.shape
    y = top.reshape(n, b, r, 12, 10).transpose(2, 3)
    gram = y @ y.transpose(-2, -1)
    if r == 2:
        a = gram[..., 0, 0]
        d = gram[..., 1, 1]
        return 0.5 * (a + d + ((a - d).square() + 4 * gram[..., 1, 0].square() + 1.0e-18).sqrt())
    return torch.linalg.eigvalsh(gram)[..., -1]


def project(data, index, proj, noisy=False, all_bands=False):
    prefix = "noise_" if noisy else ""
    bands = 5 if all_bands else 4
    a = proj[:bands].transpose(1, 2)
    cov = data[prefix + "cov"][index, :bands]
    g = a @ cov @ a.transpose(-2, -1)
    # Float64 provides the unregularized reference for the all-channel audit.
    if a.shape[1] == 8:
        vals, q = torch.linalg.eigh(g.double())
        inv = (q * (vals.clamp_min(1.0e-9).rsqrt() * (vals > 1.0e-9)).unsqueeze(-2)) @ q.transpose(
            -2, -1
        )
        filt = (inv @ a.double()).float()
    else:
        chol = torch.linalg.cholesky(g + torch.eye(a.shape[1]) * 1e-7)
        filt = torch.linalg.solve_triangular(chol, a.expand(len(index), -1, -1, -1), upper=False)
    wave = filt @ data[prefix + "harmonic"][index, :bands]
    reference = rho(wave)
    # All support products are independent across users and across electrodes.
    personal = (filt[:, :4] @ data[prefix + "personal"][index, :4]).square().sum(-2)
    return reference, personal.reshape(len(index), 4, 2, -1, 12)


def objective(data, idx, proj, support, temperature, noisy=False):
    ref, pers = project(data, idx, proj, noisy)
    pos = 0 if noisy else 1
    personal = pers[torch.arange(len(idx)), :, support, pos, :]
    scores = ((ref + personal) * W[(idx // 72) % 2, :, None]).sum(1)
    return F.cross_entropy(scores * temperature, idx % 12)


@torch.no_grad()
def evaluate(data, people, proj):
    # Each reference trunk is projected once. All support sizes below use the
    # same frozen filters and the same dry queries, with no ground-truth access.
    idx = torch.as_tensor(people)[:, None] * 144 + torch.arange(72)
    rows = []
    for i in idx.flatten().split(192):
        ref, pers = project(data, i, proj, all_bands=True)
        with_example = ((ref[:, :4, None, None, :] + pers) * W[0, :, None, None, None]).sum(1)
        rows.append(
            torch.cat(
                [((ref * W0[None, :, None]).sum(1))[:, None, :], with_example.flatten(1, 2)], dim=1
            )
        )
    values = torch.cat(rows)
    if not torch.isfinite(values).all():
        raise ValueError("Unstable projection")
    return values.reshape(len(people), 72, 7, 12)


def check_reference(data):
    root = np.load(ROOT / "classic/scores.npz")
    source = np.arange(5)
    y = evaluate(data, source, torch.eye(8).repeat(5, 1, 1)).numpy()
    expected = np.stack([root[m][source, 0] for m in ("fbcca", "et12", "et24", "et48")], 2)
    found = y[:, :, [0, 4, 5, 6]]
    a = {
        "max_abs_error": float(abs(found - expected).max()),
        "total": int(np.prod(expected.shape[:-1])),
        "different": int((found.argmax(-1) != expected.argmax(-1)).sum()),
    }
    save(OUT / "audit.json", a)
    if a["different"] or a["max_abs_error"] > 0.001:
        raise RuntimeError(a)


def train(data, fold, seed, people, val, rank, condition, folder, run):
    start = pca(data, people, rank)
    learn = start.clone().requires_grad_(True)
    log_inv = torch.tensor(10.0).log().requires_grad_(True)
    params = [learn, log_inv]
    opt = torch.optim.Adam(params, lr=0.001)
    gen = torch.Generator().manual_seed(seed)
    source = torch.tensor(people)
    history = []
    best = None
    for epoch in range(1, 46):
        loss_total = 0.0
        for _ in range(32):
            draws = torch.randint(len(people) * 144, (64,), generator=gen)
            idx = source[draws // 144] * 144 + draws % 144
            s = (idx // 72) % 2
            if condition != "same":
                s = 1 - s
            proj = torch.linalg.qr(learn).Q
            temperature = log_inv.exp()
            loss = objective(data, idx, proj, s, temperature)
            if condition == "cross_noise":
                loss = 0.5 * (loss + objective(data, idx, proj, s, temperature, True))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
            opt.step()
            loss_total += loss.item() / 32
        with torch.no_grad():
            proj = torch.linalg.qr(learn).Q
            v = evaluate(data, val, proj)
            y = torch.arange(72).repeat(len(val)) % 12
            logits = v[:, :, 2].reshape(-1, 12)
            acc = float((logits.argmax(-1) == y).double().mean())
            ce = F.cross_entropy(logits * log_inv.exp(), y).item()
            info = {
                "epoch": epoch,
                "val/accuracy": acc,
                "val/ce": ce,
                "train/loss": loss_total,
                "inverse_temperature": float(log_inv.exp()),
            }
            run.log(info)
            history.append(info)
            if best is None or (acc, -ce) > best[0]:
                best = ((acc, -ce), epoch)
                torch.save(
                    {
                        "projection": proj,
                        "temperature": log_inv.exp(),
                        "epoch": epoch,
                        "source": (people + 1).tolist(),
                        "validation": (val + 1).tolist(),
                    },
                    folder / "best.pt",
                )
            if epoch == 1 or epoch % 10 == 0:
                progress(f"filter_r{rank}", fold=fold, condition=condition, **info)
            if epoch - best[1] >= 10:
                break
    save(folder / "history.json", history)
    return torch.load(folder / "best.pt", weights_only=True)["projection"], best


def location(method, rank, fold):
    return OUT / f"{method}_r{rank}" / f"f{fold}"


def fit_all(data, rank, which):
    for fold, seed, train_ids, val, test in folds():
        for method in (*which, "pca"):
            path = location(method, rank, fold)
            path.mkdir(exist_ok=True, parents=True)
            if (path / "complete.json").exists():
                continue
            if method == "pca":
                proj = pca(data, train_ids, rank)
                v = evaluate(data, val, proj)[:, :, 2, :].argmax(-1).numpy()
                info = {"val24": float((v == QUERY).mean())}
            else:
                cfg = {
                    "rank": rank,
                    "method": method,
                    "fold": fold,
                    "seed": seed,
                    "protocol": sha(PLAN),
                }
                with init_run(
                    path, f"V6 corrected | {method} rank{rank} fold{fold}", cfg, "filter"
                ) as run:
                    proj, best = train(data, fold, seed, train_ids, val, rank, method, path, run)
                    info = {"val24": best[0][0], "best_epoch": best[1]}
                    run.summary.update(info)
            pred = evaluate(data, test, proj).numpy()
            np.savez(path / "predictions.npz", test_ids=test, values=pred)
            save(path / "complete.json", info)
            progress(f"filter_r{rank}", fold=fold, method=method, **info)


def summarize(data):
    rows = []
    selected = []
    for fold, seed, train_ids, val, test in folds():

        def report(name, rank, pred):
            correct = (pred.argmax(-1) == QUERY[None, :, None]).mean(1)
            for p, acc in zip(test, correct):
                for j, a in enumerate(acc):
                    rows.append(
                        {
                            "subject": p + 1,
                            "fold": fold,
                            "method": name,
                            "rank": rank,
                            "profile": "wet_prior" if j >= 4 else "dry",
                            "budget": [0, 12, 24, 48, 12, 24, 48][j],
                            "accuracy": a,
                        }
                    )

        candidates = {}
        predictions = {}
        for method in (*CONDITIONS, "pca"):
            for rank in RANKS:
                path = location(method, rank, fold)
                res = np.load(path / "predictions.npz")
                if not np.array_equal(res["test_ids"], test):
                    raise ValueError("Wrong split")
                predictions[method, rank] = res["values"]
                report(f"{method}_r{rank}", rank, res["values"])
                candidates[method, rank] = json.loads((path / "complete.json").read_text())["val24"]
            best = max(RANKS, key=lambda r: candidates[method, r])
            report(method, best, predictions[method, best])
        selected_pair = max((p for p in candidates if p[0] != "pca"), key=candidates.get)
        selected.append(
            {"fold": fold, "winner": selected_pair, "validation": candidates[selected_pair]}
        )
        r = selected_pair[1]
        report("selected", r, predictions[selected_pair])
        report("matched_pca", r, predictions["pca", r])
        report("full", 8, evaluate(data, test, torch.eye(8).repeat(5, 1, 1)).numpy())
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "participants.csv", index=False)
    summary = tab.groupby(["profile", "method", "budget"]).accuracy.mean()
    summary.to_csv(OUT / "means.csv")
    save(OUT / "selection.json", selected)
    with init_run(
        OUT,
        "V6 corrected | rank and route on validation",
        {"settings": sha(PLAN)},
        "filter-summary",
    ) as run:
        for (profile, m, k), v in summary.items():
            run.summary[f"{profile}/{m}/{k}"] = v
        for k in (0, 12, 24, 48):
            run.log(
                {
                    "labels": k,
                    **{
                        f"dry/{m}": summary["dry", m, k]
                        for m in (*CONDITIONS, "selected", "matched_pca", "full")
                    },
                }
            )
    save(OUT / "complete.json", {"fits": 30, "users": 97})
    print(summary.loc["dry"].unstack().to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, choices=RANKS)
    p.add_argument("--methods", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    args = p.parse_args()
    torch.set_num_threads(1)
    check()
    data = load()
    check_reference(data)
    if args.rank is not None:
        fit_all(data, args.rank, args.methods)
    else:
        summarize(data)


if __name__ == "__main__":
    main()
