"""Exploratory check, added after the results: does a prompt text shared by two task ids leak across the task folds?

The record set has prompt texts that belong to two task ids. The outer folds are drawn by task id, so a test task can
have a twin with the same prompt text in a training fold. This script recomputes the best model's outer-fold pairwise
accuracy (completed stratum) without the pairs of such test tasks.

Usage: python -I check_prompt_twins.py SCRIPTS_DIR OUT_DIR TABLE_CSV
SCRIPTS_DIR holds `p2lib.py` and `p2_metrics.py`; OUT_DIR is the folder `run_part2.sh` wrote (`S/part2/full`).
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
import p2_metrics as M  # noqa: E402
import p2lib as L  # noqa: E402

FAMILIES = ("polaris-53k", "reasoning_gym", "math_tir", "contrastive_solver", "multi_solver", "nemotron-terminal-pivot",
            "swe-rebench-v2-1-repaired", "tasktrove-curriculum_easy", "tasktrove-dcagent-curriculum-easy")
FRACTIONS = (0.5, 0.9)


def twin_tasks(roll: pd.DataFrame) -> set:
    """Task ids that share a prompt text with a task id of another outer fold."""
    tp = roll[["task_id", "prompt_hash", "fold"]].drop_duplicates()
    folds_of_hash = tp.groupby("prompt_hash").fold.agg(set)
    tp = tp.assign(other=[len(folds_of_hash[h] - {f}) > 0 for h, f in zip(tp.prompt_hash, tp.fold)])
    return set(tp[tp.other].task_id)


def main(out: str, table_csv: str) -> None:
    roll = pd.read_parquet(os.path.join(out, "rollouts.parquet"), columns=["task_id", "prompt_hash", "fold"])
    cuts = pd.read_parquet(os.path.join(out, "cuts.parquet"))
    pairs = pd.read_parquet(os.path.join(out, "pairs.parquet"))
    with open(os.path.join(out, "tables", "best_choice.json")) as fh:
        k3_full = json.load(fh)["k3_full"]
    v = M.Scores(out, ["K1", "K1text", "K2", "K3"], cuts).best_vec("outer", k3_full)[0]
    twins = twin_tasks(roll)
    rows = []
    for fam in FAMILIES:
        for f in FRACTIONS:
            key = f"{f:g}"
            p = pairs[(pairs.family == fam) & (pairs.stratum == "completed") & (pairs[f"L_{key}"] > 0)]
            a, b = v[p[f"cp_{key}"].values], v[p[f"cf_{key}"].values]
            ok = np.isfinite(a) & np.isfinite(b)
            p, a, b = p[ok], a[ok], b[ok]
            correct = L.pair_correct(a, b)
            twin = p.task_id.isin(twins).values
            codes = pd.factorize(p.task_id)[0]
            full = L.boot_mean(correct, codes)
            keep = L.boot_mean(correct[~twin], pd.factorize(p.task_id[~twin])[0]) if (~twin).any() else (np.nan,) * 3
            rows.append(dict(family=fam, f=f, n_pairs=len(p), n_pairs_twin_tasks=int(twin.sum()),
                             n_twin_tasks=p.task_id[twin].nunique(), acc=full[0], acc_lo=full[1], acc_hi=full[2],
                             acc_without_twins=keep[0], lo_without_twins=keep[1], hi_without_twins=keep[2]))
    t = pd.DataFrame(rows)
    t.to_csv(table_csv, index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[2], sys.argv[3])
