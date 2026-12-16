#!/usr/bin/env python3
"""Paired calibration costs and ablations of the frozen transfer stage."""

from _bootstrap import add_src_to_path

add_src_to_path()
import argparse
import json
import numpy as np
import pandas as pd
from train_episodic_v11 import ALL, PLAN, OUT, BASE
from summarize_embodiment import DOC, paired, B, SEED
from cfeg.embodiment.protocol import init_run, save, sha, LINE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    if not LINE:
        raise RuntimeError("Use corrected inputs")
    frames = []
    checks = {}
    for arm in ALL:
        d = OUT / "evaluated" / arm
        meta = json.loads((d / "complete.json").read_text())
        if meta["protocol"] != sha(PLAN):
            raise ValueError("Different evaluation plan")
        f = pd.read_csv(d / "participants.csv")
        if (
            len(f) != 97 * 6
            or set(f.subject) != set(range(6, 103))
            or f.duplicated(["view", "prior", "subject"]).any()
        ):
            raise ValueError("Participant identity or shape")
        f["model"] = arm
        frames.append(f)
        checks[arm] = meta
    fits = list((OUT / "models").rglob("best.pt"))
    if len(fits) != 51:
        raise ValueError(f"Missing checkpoints {len(fits)}")
    for ckpt in fits:
        desc = json.loads(ckpt.with_name("complete.json").read_text())
        if sha(ckpt) != desc["checkpoint"] or sha(PLAN) != desc["plan"]:
            raise ValueError("Inconsistent checkpoint")
        if "external" != ckpt.parent.name and not desc["frozen_verified"]:
            raise ValueError("Shared decoder changed")
    f = pd.concat(frames, ignore_index=True)
    by = (
        f.groupby(["model", "view", "prior"]).mean(numeric_only=True).drop(columns=["subject"])
        * 100
    )
    by.to_csv(DOC / "v11_accuracy.csv", float_format="%.7f")
    comparisons = []

    def diff(view, first, second, x, y):
        comparisons.append({"view": view, "a": first, "b": second, **paired(x, y)})

    def result(a, v="clean", k=0, name="accuracy"):
        return f.loc[(f.model == a) & (f.view == v) & (f.prior == k)].set_index("subject")[name]

    cost = pd.read_csv(BASE / "cost/zhu_dry/participants.csv")
    older = pd.read_csv(BASE / "stress/participants.csv")
    robust = pd.read_csv(BASE / "robust/scored/participants.csv")
    for view in ("clean", "pink5", "jitter40"):
        for a, b in (
            ("soft", "hard"),
            ("wet", "soft"),
            ("dry", "soft"),
            ("joint", "dry"),
            ("wet", "dry"),
            ("joint", "soft"),
        ):
            diff(view, a, b, result(a, view), result(b, view))
        v9 = (
            older[(older.view == view) & (older.method == "learned_stream")]
            .set_index("subject")
            .accuracy
        )
        v10 = (
            robust[(robust.view == view) & (robust.method == "dual_both")]
            .set_index("subject")
            .accuracy
        )
        for a in ALL:
            x = result(a, view)
            diff(view, a, "V9", x, v9)
            diff(view, a, "V10", x, v10)
            diff(view, a, a + "_fixed", x, result(a, view, name="static"))
            diff(view, a, a + "_pass1", x, result(a, view, name="pass_one"))
    for a in ALL:
        for k in (0, 12, 24, 48):
            x = result(a, k=k)
            comp = (
                cost[(cost.method == "online") & (cost.labels == k)].set_index("subject").accuracy
            )
            diff("cost", f"{a}_{k}", f"V9_{k}", x, comp)
            if k != 48:
                diff("cost", f"{a}_{k}", f"{a}_48", x, result(a, k=48))
        ref = cost[(cost.method == "online") & (cost.labels == 48)].set_index("subject").accuracy
        diff("cost", f"{a}_0", "V9_48", result(a), ref)
    comp = pd.DataFrame(comparisons)
    comp.to_csv(DOC / "v11_paired.csv", index=False, float_format="%.7f")
    detail = {
        "date": "2026-12-15",
        "study": "V11",
        "fits": len(fits),
        "bootstrap": B,
        "bootstrap_seed": SEED,
        "sequences": checks,
        "plan": sha(PLAN),
        "step_decisions": sum(c["decisions"] for c in checks.values()),
        "step_matches": sum(c["matches"] for c in checks.values()),
        "future_checks": sum(c["future_checks"] for c in checks.values()),
    }
    save(DOC / "v11_coverage.json", detail)
    print(
        by.xs("clean", level="view")[["accuracy", "static", "pass_one", "first12", "last12"]].round(
            3
        )
    )
    print(comp[comp.view.eq("clean")].iloc[:6].round(3).to_string(index=False))
    summary = OUT / "summary"
    if args.wandb:
        with init_run(
            summary,
            "V11 | calibration cost across devices",
            {"plan": sha(PLAN), "fits": len(fits), "bootstrap": B},
            "episodic-summary",
        ) as run:
            run.define_metric("personal_labels")
            run.define_metric("accuracy_pct/*", step_metric="personal_labels")
            for k in (0, 12, 24, 48):
                r = {f"accuracy_pct/{a}": float(by.loc[(a, "clean", k), "accuracy"]) for a in ALL}
                r["accuracy_pct/V9"] = float(
                    cost[(cost.method == "online") & (cost.labels == k)].accuracy.mean() * 100
                )
                run.log({"personal_labels": k, **r})
            for r in comp.itertuples():
                run.summary[f"paired_pp/{r.view}/{r.a}-{r.b}"] = float(r.pp)
            run.summary["step_matches"] = detail["step_matches"]
            run.summary["step_decisions"] = detail["step_decisions"]
            run.summary["score_table_sha256"] = sha(DOC / "v11_accuracy.csv")
    save(summary / "complete.json", detail)


if __name__ == "__main__":
    main()
