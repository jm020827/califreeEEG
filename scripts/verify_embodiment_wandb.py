#!/usr/bin/env python3
"""Resolve exact project run IDs, compare final score hashes and record finished rows."""

from _bootstrap import add_src_to_path

add_src_to_path()

import json
import os

import pandas as pd
import wandb

from cfeg.embodiment.protocol import LINE, PLAN, ROOT, save, sha
from summarize_embodiment import DOC


def main():
    if not LINE:
        raise ValueError("Use corrected input root")
    root = ROOT.parent
    local = {}
    for path in root.rglob("wandb.json"):
        spec = json.loads(path.read_text())
        if spec["id"] in local:
            raise ValueError("Duplicate run")
        local[spec["id"]] = str(path.parent.relative_to(root))
    entity = os.getenv("WANDB_ENTITY", "jm020827")
    project = os.getenv("WANDB_PROJECT", "calibration-free-eeg")
    remote = wandb.Api(timeout=90).runs(
        f"{entity}/{project}", filters={"group": PLAN["study"]}, per_page=100
    )
    rows = []
    checks = {
        "line/summary": "accuracy.csv",
        "line/generalization/episodic/summary": "v11_accuracy.csv",
        "line/generalization/episodic/cost": "v11_budget.csv",
    }
    hashes = 0
    for run in remote:
        path = local.get(run.id)
        if path is None or run.state != "finished":
            raise ValueError(f"Unmatched or unfinished {run.id}, {run.state}")
        if path in checks:
            key = "table_sha256" if path.endswith("cost") else "score_table_sha256"
            if run.summary.get(key) != sha(DOC / checks[path]):
                raise ValueError("Summary file differs from W&B")
            hashes += 1
        rows.append(
            {
                "path": path,
                "job": run.job_type,
                "id": run.id,
                "url": run.url,
                "state": run.state,
                "name": run.name,
            }
        )
    if len(rows) != len(local) or len(rows) != 270 or hashes != 3:
        raise ValueError(
            f"Unexpected remote {len(rows)} and local {len(local)} with {hashes} hashes"
        )
    df = pd.DataFrame(rows).sort_values("path")
    if set(df.id) != set(local):
        raise ValueError("Run list discrepancy")
    df.to_csv(DOC / "wandb_runs.csv", index=False)
    v11 = json.loads((DOC / "v11_coverage.json").read_text())
    prior = json.loads((DOC / "coverage.json").read_text())
    fits = prior["training_fits"] + v11["fits"]
    meta = {
        "study": PLAN["study"],
        "runs": len(df),
        "finished": len(df),
        "training_fits": fits,
        "evaluations_and_summaries": len(df) - fits,
        "verified_tables": list(checks.values()),
        "jobs": df.job.value_counts().to_dict(),
        "group_url": f"https://wandb.ai/{entity}/{project}/groups/{PLAN['study']}",
    }
    save(DOC / "completed.json", meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
