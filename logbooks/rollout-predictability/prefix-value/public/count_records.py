"""Counts of the record set and the pairs behind the report's tables, from the outputs of `p2_plan.py`.

Usage: python -I count_records.py OUT_DIR TABLE_CSV
OUT_DIR is the folder `p2_plan.py` wrote (`meta.parquet`, `rollouts.parquet`, `pairs.parquet`). Writes one CSV with
columns (scope, family, quantity, value): records, pass or fail rollouts, tasks, groups, mixed groups and their
tasks, pairs by stratum, and the number of rollouts that did not stop normally, by family and label.
"""

import os
import sys

import pandas as pd

SINGLE = ("polaris-53k", "reasoning_gym", "math_tir")


def counts(out_dir: str) -> pd.DataFrame:
    meta = pd.read_parquet(os.path.join(out_dir, "meta.parquet"), columns=["family", "label"])
    roll = pd.read_parquet(os.path.join(out_dir, "rollouts.parquet"),
                           columns=["family", "label", "task_id", "group_id", "stop_reason", "domain"])
    pairs = pd.read_parquet(os.path.join(out_dir, "pairs.parquet"),
                            columns=["family", "domain", "task_id", "group_id", "stratum"])
    rows = [("all", "", "records", len(meta)),
            ("all", "", "goedel records", int((meta.family == "goedel").sum())),
            ("all", "", "partial records", int((meta.label == "partial").sum())),
            ("all", "", "pass or fail rollouts", len(roll)),
            ("all", "", "tasks", roll.task_id.nunique()),
            ("all", "", "groups", roll.group_id.nunique())]
    g = roll.groupby("group_id").label.agg(lambda s: s.nunique() == 2)
    mixed = roll[roll.group_id.isin(g[g].index)]
    rows += [("all", "", "mixed groups", mixed.group_id.nunique()), ("all", "", "tasks of mixed groups", mixed.task_id.nunique())]
    for dom, sub in roll.groupby("domain"):
        rows.append(("domain", dom, "pass or fail rollouts", len(sub)))
    rows += [("all", "", "pairs", len(pairs))]
    for st, sub in pairs.groupby("stratum"):
        rows.append(("all", "", f"pairs {st}", len(sub)))
    for dom, sub in pairs.groupby("domain"):
        rows += [("domain", dom, "pairs", len(sub)), ("domain", dom, "tasks with pairs", sub.task_id.nunique())]
    for (fam, st), sub in pairs.groupby(["family", "stratum"]):
        rows.append(("family", fam, f"pairs {st}", len(sub)))
    for (fam, lab), sub in roll.groupby(["family", "label"]):
        rows += [("family", fam, f"{lab} rollouts", len(sub)),
                 ("family", fam, f"{lab} rollouts not stopping normally", int((sub.stop_reason != "stop").sum()))]
    return pd.DataFrame(rows, columns=["scope", "family", "quantity", "value"])


if __name__ == "__main__":
    t = counts(sys.argv[1])
    t.to_csv(sys.argv[2], index=False)
    print(t.to_string(index=False))
