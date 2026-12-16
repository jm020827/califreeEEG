#!/usr/bin/env python3
"""Build participant-level contrasts from recorded predictions and external audits.

All percentages are produced from per-person means. Sessions and replay orders
remain nested in their actual participant. Individual runs never go public.
"""

from _bootstrap import add_src_to_path

add_src_to_path()

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cfeg.embodiment.protocol import ROOT, REPO, LINE, QUERY, save, sha, init_run

BASE = ROOT / "generalization"
STATS = ROOT / "summary"
DOC = REPO / "docs/kr/embodiment_20261215"
SENSORS = ("zhu_dry", "zhu_wet", "wang", "beta", "dong2023", "nakanishi2015")
SEED = 20261215
B = 25000


def paired(first, second):
    if first.index.has_duplicates or second.index.has_duplicates:
        raise ValueError("Each participant must appear just once")
    x, y = first.sort_index(), second.sort_index()
    if not x.index.equals(y.index) or x.isna().any() or y.isna().any():
        raise ValueError("Unmatched participant comparison")
    d = (x - y).to_numpy() * 100
    bs = np.random.default_rng(SEED).choice(d, size=(B, len(d))).mean(1)
    low, high = np.quantile(bs, [0.025, 0.975])
    return {
        "users": len(d),
        "a_pct": 100 * x.mean(),
        "b_pct": 100 * y.mean(),
        "pp": d.mean(),
        "low": low,
        "high": high,
        "better": int(sum(d > 1.0e-7)),
        "tie": int(sum(abs(d) <= 1.0e-7)),
        "worse": int(sum(d < -1.0e-7)),
        "loss_gt_5": int(sum(d < -5.0000001)),
    }


def neural(root):
    records = []
    for name in sorted((root / "neural").iterdir()):
        files = sorted(name.glob("f*/predictions.npz"))
        if len(files) != 5:
            raise ValueError("Incomplete folds")
        for f in files:
            with np.load(f) as raw:
                for view in ["clean", "contact", "pink5"]:
                    z = raw[f"test_{view}"]
                    for e, device in enumerate(["dry", "wet"]):
                        if e and name.name == "dry_only":
                            continue
                        for p, v in zip(raw["test_ids"], (z[:, e].argmax(-1) == QUERY).mean(-1)):
                            records.append(
                                {
                                    "method": name.name,
                                    "view": view,
                                    "electrode": device,
                                    "subject": p + 1,
                                    "accuracy": v,
                                }
                            )
    df = pd.DataFrame(records)
    if not (df.groupby(["method", "view", "electrode"]).subject.nunique() == 97).all():
        raise ValueError("Incomplete V7 participant aggregation")
    return df


def source(path):
    if not (path / "complete.json").exists() and path.name != "classic":
        raise ValueError(f"Incomplete study: {path}")
    return pd.read_csv(path / "participants.csv")


def comparison():
    differences = []

    def compare(study, task, name, ref, a, b):
        differences.append(
            {"study": study, "task": task, "a": str(name), "b": str(ref), **paired(a, b)}
        )

    tab = []

    def record(study, task, name, k, n, x):
        if x.index.has_duplicates or not np.isfinite(x).all():
            raise ValueError("Invalid row")
        tab.append(
            {
                "study": study,
                "task": task,
                "method": name,
                "labeled": k,
                "prior_windows": n,
                "people": len(x),
                "accuracy_pct": 100 * x.mean(),
                "participant_sd_pp": 100 * x.std(),
            }
        )

    a = pd.read_csv(ROOT / "external/wang_remapping.csv", index_col="subject_id")
    compare("audit", "wang34", "corrected", "old", a.corrected, a.before)
    conventional = {}
    nn = {}
    for rt, desc in ((ROOT.parent, "original"), (ROOT, "corrected")):
        cls = source(rt / "classic")
        classic = cls[cls.electrode == "dry"].pivot(
            index="subject", columns=["method", "budget"], values="accuracy"
        )
        conventional[desc] = classic
        for (m, k), x in classic.items():
            record("classic_" + desc, "zhu_dry", m, k, k, x)
        df = neural(rt)
        df.to_csv(STATS / f"v7_{desc}.csv", index=False)
        for (e, v, m), sub in df.groupby(["electrode", "view", "method"]):
            record("V7_" + desc, f"zhu_{e}_{v}", m, 0, 0, sub.set_index("subject").accuracy)
        mat = df[(df.electrode == "dry") & (df.view == "clean")].pivot(
            index="subject", columns="method", values="accuracy"
        )
        nn[desc] = mat
        for m, b in [
            ("paired_noise", "unmatched_noise"),
            ("paired_noise", "stems_noise"),
            ("paired_noise", "paired"),
            ("shared", "bands_only"),
            ("stems", "shared"),
            ("paired_noise", "no_cca"),
            ("paired_noise", "dry_only"),
        ]:
            compare("V7_" + desc, "zhu_dry", m, b, mat[m], mat[b])
        for k in (0, 48):
            compare(
                "V7_" + desc,
                "zhu_dry",
                "paired_noise",
                f"classic{k}",
                mat.paired_noise,
                classic["conventional", k],
            )
    for m, k in (("fbcca", 0), ("ensemble_TRCA", 48), ("trca_fusion", 48)):
        compare(
            "line",
            "zhu_dry",
            m + "_after",
            m + "_before",
            conventional["corrected"][m, k],
            conventional["original"][m, k],
        )
    compare(
        "line",
        "zhu_dry",
        "V7_after",
        "V7_before",
        nn["corrected"].paired_noise,
        nn["original"].paired_noise,
    )
    filt = source(ROOT / "filter")
    fv = filt[filt.profile == "dry"].pivot(
        index="subject", columns=["method", "budget"], values="accuracy"
    )
    for (m, k), x in fv.items():
        record("V6", "zhu_dry", m, k, k, x)
    compare(
        "V6",
        "zhu_dry",
        "selected24",
        "classic48",
        fv["selected", 24],
        conventional["corrected"]["conventional", 48],
    )
    for n, r in (
        ("cross", "same"),
        ("cross_noise", "cross"),
        ("selected", "matched_pca"),
        ("selected", "full"),
    ):
        compare("V6", "zhu_dry", n, r, fv[n, 24], fv[r, 24])
    ctx = source(ROOT / "context")
    for (m, e, k), sub in ctx.groupby(["method", "profile", "budget"]):
        record("V7_context", e, m, k, k, sub.set_index("subject").accuracy)
        if e == "wet_history" and k > 0:
            record(
                "V7_context",
                "confirmed_wet_first",
                m,
                k,
                k,
                sub[sub.wet_first].set_index("subject").accuracy,
            )
    mc = ctx[(ctx.method == "V7_personal") & (ctx.profile == "dry")].pivot(
        index="subject", columns="budget", values="accuracy"
    )
    for k in (0, 12, 24):
        compare("V7_context", "zhu_dry", k, 48, mc[k], mc[48])
    history = source(ROOT / "stream")
    v8 = history[(history.electrode == "dry") & (history.prior_windows == 0)].pivot(
        index="subject", columns="method", values="accuracy"
    )
    compare("V8", "zhu_dry", "pseudo", "frozen", v8.pseudo, v8.frozen)
    compare("V8", "zhu_dry", "pseudo", "V7_48", v8.pseudo, mc[48])
    for (e, m, n), sub in history.groupby(["electrode", "method", "prior_windows"]):
        # The supervised-after-prediction condition consumes feedback during use.
        k = n if m == "prior_supervised" else (72 if m == "supervised" else 0)
        record("V8", "zhu_" + e, m, k, n, sub.set_index("subject").accuracy)
    external = []
    for sensor in SENSORS:
        p = BASE / "evaluated" / sensor.split("_")[0]
        df = source(p)
        d = df[(df.sensor == sensor) & (df.subset == "primary")]
        a = d.pivot(index="subject", columns="method", values="accuracy")
        if len(a) != json.loads((BASE / "cost" / sensor / "complete.json").read_text())["people"]:
            raise ValueError("Missing V9 test user")
        for m, x in a.items():
            record("V9", sensor, m, 0, 0, x)
        for m in [
            "fbcca",
            "fixed_rule",
            "learned_fixed",
            "other_user",
            "random_history",
            "unblocked",
        ]:
            compare("V9", sensor, "learned_stream", m, a.learned_stream, a[m])
        timing = d.groupby("method")[["first", "first12", "last12", "early", "late"]].mean()
        if not np.isclose(
            timing.loc["learned_stream", "first"], timing.loc["learned_fixed", "first"]
        ):
            raise ValueError("First predictions changed")
        external.append(
            {
                "task": sensor,
                "people": len(a),
                "trials_each": int(d.n.iloc[0]),
                **{k: 100 * float(x.mean()) for k, x in a.items()},
                **{k: 100 * v for k, v in timing.loc["learned_stream"].items()},
            }
        )
        if sensor == "zhu_dry":
            for (m, k), sub in df[df.subset == "support"].groupby(["method", "labels"]):
                record("V9_context", sensor, m, k, k, sub.set_index("subject").accuracy)
            for m, sub in df[df.subset == "support"].groupby("method"):
                ct = sub.pivot(index="subject", columns="labels", values="accuracy")
                for k in ct.columns:
                    if k != 48:
                        compare("V9_" + m, sensor, k, 48, ct[k], ct[48])
    pd.DataFrame(external).to_csv(DOC / "held_out.csv", index=False, float_format="%.7f")

    costs = []
    for sensor in (*SENSORS, "lee"):
        df = source(BASE / "cost" / sensor)
        a = df.pivot(index="subject", columns=["method", "labels"], values="accuracy")
        n = int(df.labels.max())
        for (m, k), values in a.items():
            record("V9_cost", sensor, m, int(k), n if m == "unlabeled_prior" else int(k), values)
        for k in (0, n // 4, n // 2):
            compare("V9_cost", sensor, k, n, a["online", k], a["online", n])
        compare("V9_cost", sensor, "unlabeled_prior", n, a["unlabeled_prior", 0], a["online", n])
        costs.append(
            {
                "task": sensor,
                "query_each": int(df.iloc[0]["query"]),
                "max_labels": n,
                "people": len(a),
                "no_prior": a["online", 0].mean(),
                "quarter": a["online", n // 4].mean(),
                "half": a["online", n // 2].mean(),
                "full": a["online", n].mean(),
                "unlabeled_prior": a["unlabeled_prior", 0].mean(),
                "full_frozen": a["frozen", n].mean(),
            }
        )
    pd.DataFrame(costs).to_csv(DOC / "equal_queries.csv", index=False, float_format="%.9f")
    lee = source(BASE / "openbmi/scores")
    for (bank, method, k), sub in lee.groupby(["bank", "method", "labels"]):
        record("Lee", bank, method, k, k, sub.set_index("subject").accuracy)
    low = lee[lee.bank == "low"].pivot(
        index="subject", columns=["method", "labels"], values="accuracy"
    )
    for m, k in (("fbcca", 0), ("fixed_rule", 0), ("learned_fixed", 0), ("prior_stream", 100)):
        compare("Lee", "low", "learned_stream", m, low["learned_stream", 0], low[m, k])
    stress0 = source(BASE / "stress")
    stress = source(BASE / "robust/scored")
    for (v, m), sub in stress0.groupby(["view", "method"]):
        record("V9_stress", v, m, 0, 0, sub.set_index("subject").accuracy)
    for (v, m), sub in stress.groupby(["view", "method"]):
        record("V10", v, m, 0, 0, sub.set_index("subject").accuracy)
    for v, d in stress.groupby("view"):
        a = d.pivot(index="subject", columns="method", values="accuracy")
        ref = stress0[stress0.view == v].pivot(index="subject", columns="method", values="accuracy")
        for m in ["signed_both", "signed_clean", "dual_clean", "relative_only"]:
            compare("V10", v, "dual_both", m, a.dual_both, a[m])
        compare("V10", v, "dual_both", "V9", a.dual_both, ref.learned_stream)
    df = pd.DataFrame(differences)
    df.to_csv(DOC / "paired.csv", index=False, float_format="%.7f")
    metrics = pd.DataFrame(tab)
    metrics.to_csv(DOC / "accuracy.csv", index=False, float_format="%.7f")
    return metrics, df


def audit():
    bundles = []
    for sensor in SENSORS:
        folder = BASE / "incremental" / sensor.split("_")[0]
        item = json.loads((folder / f"{sensor}.json").read_text())
        bundles.append({"task": sensor, **item})
    extra = json.loads((BASE / "openbmi/spectral_audit/complete.json").read_text())
    bundles.append({"task": "lee_low", "trials": extra["n"], "matches": extra["matched"]})
    for b in bundles:
        if b["matches"] != b["trials"]:
            raise ValueError("One-window replay check failed")
    save(DOC / "replay.json", bundles)
    count = 0
    for item in (
        ROOT.parent / "neural",
        ROOT / "neural",
        ROOT / "filter",
        BASE / "models",
        BASE / "robust/models",
    ):
        paths = sorted(item.rglob("best.pt"))
        for p in paths:
            if not p.with_name("complete.json").exists():
                raise ValueError("Incomplete checkpoint")
        count += len(paths)
    save(
        DOC / "coverage.json",
        {
            "training_fits": count,
            "participant_bootstrap": B,
            "seed": SEED,
            "replay_matches": sum(x["matches"] for x in bundles),
            "line_corrected": True,
            "date": "2026-12-15",
            "reuse": "retrospective open EEG",
        },
    )
    if count != 184:
        raise ValueError(f"Check number of models {count}")
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wandb", action="store_true")
    args = p.parse_args()
    if not LINE:
        raise ValueError("Expected line data")
    DOC.mkdir(exist_ok=True, parents=True)
    STATS.mkdir(exist_ok=True)
    metrics, diff = comparison()
    count = audit()
    if args.wandb:
        with init_run(
            STATS,
            "Six SSVEP cohorts | calibration curve and paired effects",
            {"fits": count, "participant_bootstrap": B, "bootstrap_seed": SEED},
            "final-results",
        ) as run:
            z = metrics[metrics.study == "V9_context"].pivot(
                index="labeled", columns="method", values="accuracy_pct"
            )
            run.define_metric("personal_labels")
            run.define_metric("accuracy_pct/*", step_metric="personal_labels")
            for k, r in z.iterrows():
                run.log(
                    {
                        "personal_labels": int(k),
                        "accuracy_pct/online": r.prior_stream,
                        "accuracy_pct/frozen": r.prior_only,
                        "accuracy_pct/reference_48": z.loc[48, "prior_stream"],
                    }
                )
            for _, d in diff.iterrows():
                run.summary[f"delta_pp/{d.study}/{d.task}/{d.a}-{d.b}"] = float(d.pp)
            run.summary["score_table_sha256"] = sha(DOC / "accuracy.csv")
            run.summary["training_fits"] = count
            run.summary["v9_held_out"] = __import__("wandb").Table(
                dataframe=pd.read_csv(DOC / "held_out.csv")
            )
    save(
        STATS / "complete.json",
        {"training_fits": count, "summary_rows": len(metrics), "contrasts": len(diff)},
    )
    print(f"{count} fits. {len(metrics)} aggregate rows. {len(diff)} paired contrasts.")


if __name__ == "__main__":
    main()
