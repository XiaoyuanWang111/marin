"""Labels from the task grade, compared with outcome.reward, and the mixed-group table.

Usage: python -I rollout_labels.py ATTEMPTS_DIR OUT_PARQUET
ATTEMPTS_DIR holds the 42 rollout_attempts shards, named as dataset paths with '/' replaced by '@'.
Writes one row per attempt (all statuses) with the derived fields, and prints the label tables.
"""

import glob
import json
import os
import sys
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
from rollout_extract import Label, arm_of, family_of, task_grade

COLS = ["attempt_id", "rollout_id", "phase", "policy_step", "group_id", "repetition_index", "retry_index", "task_id",
        "native_uid", "harness", "sampling_json", "stop_reason", "grades", "group_grader", "outcome", "metrics"]


def rows_of(path: str) -> list[dict]:
    run = os.path.basename(path).split("@")[0]
    arm = arm_of(run)
    out = []
    for r in pq.read_table(path, columns=COLS).to_pylist():
        tg = task_grade(r["grades"])
        fam, sub = family_of(r["task_id"])
        sampling = json.loads(r["sampling_json"])
        metrics = {m["name"]: m["value"] for m in r["metrics"]}
        out.append(dict(
            run=run, arm=arm, attempt_id=r["attempt_id"], rollout_id=r["rollout_id"], phase=r["phase"],
            policy_step=r["policy_step"], group_id=r["group_id"], repetition_index=r["repetition_index"],
            retry_index=r["retry_index"], task_id=r["task_id"], family=fam, subtype=sub, native_uid=r["native_uid"],
            harness=r["harness"].split(":")[0], max_tokens=sampling.get("max_tokens"),
            temperature=sampling.get("temperature"), stop_reason=r["stop_reason"],
            grade_sources="+".join(g["source"] for g in r["grades"]), n_task_grades=tg.n_task_grades,
            task_grade=tg.score, task_grade_min=tg.score_min, task_grade_max=tg.score_max, task_verdict=tg.verdict,
            label=tg.label.value, outcome_status=r["outcome"]["status"], outcome_reward=r["outcome"]["reward"],
            outcome_reason=r["outcome"]["reason"], group_grader=r["group_grader"],
            advance_incomplete=metrics.get("advance_incomplete", 0.0),
        ))
    return out


def mixed_table(g: pd.DataFrame, passed: pd.Series, failed: pd.Series) -> pd.DataFrame:
    g = g.assign(p=passed, f=failed, fc=failed & (g.stop_reason == "stop"), fn=failed & (g.stop_reason != "stop"))
    grp = g.groupby("group_id").agg(family=("family", "first"), task=("task_id", "first"), arm=("arm", "first"),
                                    step=("policy_step", "first"), n=("label", "size"), p=("p", "sum"),
                                    f=("f", "sum"), fc=("fc", "sum"), fn=("fn", "sum"))
    grp = grp[(grp.p > 0) & (grp.f > 0)]
    grp = grp.assign(pairs_c=grp.p * grp.fc, pairs_n=grp.p * grp.fn)
    t = grp.groupby("family").agg(mixed_groups=("n", "size"), tasks=("task", "nunique"),
                                  pairs_failure_completed=("pairs_c", "sum"),
                                  pairs_failure_not_completed=("pairs_n", "sum"))
    t.loc["ALL"] = [len(grp), grp.task.nunique(), grp.pairs_c.sum(), grp.pairs_n.sum()]
    return t.sort_values("mixed_groups", ascending=False), grp


def main() -> None:
    attempts_dir, out_path = sys.argv[1], sys.argv[2]
    rows = []
    for path in sorted(glob.glob(os.path.join(attempts_dir, "*.parquet"))):
        rows.extend(rows_of(path))
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_columns", 40)
    print("attempt rows", len(df), "runs", df.run.nunique())
    print("dup (attempt_id, rollout_id):", int(df.duplicated(["attempt_id", "rollout_id"]).sum()),
          "dup rollout_id:", int(df.rollout_id.duplicated().sum()))
    print("\n## grade sources by outcome status and arm")
    print(df.groupby(["arm", "outcome_status", "grade_sources"]).size().to_string())
    print("\nn_task_grades among graded rows:", df[df.outcome_status == "graded"].n_task_grades.value_counts().to_dict())
    g = df[df.outcome_status == "graded"].copy()
    print("\n## graded rows:", len(g), "runs", g.run.nunique(), "tasks", g.task_id.nunique(), "groups", g.group_id.nunique())
    print("task grade bounds:", Counter(zip(g.task_grade_min, g.task_grade_max)))
    print("label by arm:\n", pd.crosstab(g.label, g.arm, margins=True).to_string())
    print("verdict vs label:\n", pd.crosstab(g.task_verdict.fillna("NA"), g.label).to_string())
    print("\n## outcome.reward against the task grade, by arm")
    g["reward_eq_grade"] = (g.outcome_reward - g.task_grade).abs() < 1e-9
    g["reward_kind"] = "equal"
    d = ~g.reward_eq_grade
    g.loc[d & g.outcome_reward.isna(), "reward_kind"] = "reward missing"
    g.loc[d & g.task_grade.isna(), "reward_kind"] = "grade missing"
    dd = d & g.outcome_reward.notna() & g.task_grade.notna()
    g.loc[dd & (g.outcome_reward < g.task_grade), "reward_kind"] = "reward below grade"
    g.loc[dd & (g.outcome_reward > g.task_grade), "reward_kind"] = "reward above grade"
    print(pd.crosstab([g.reward_kind], g.arm, margins=True).to_string())
    x = g[g.reward_kind != "equal"]
    if len(x):
        x = x.assign(pair=x.task_grade.round(3).astype(str) + " -> " + x.outcome_reward.round(3).astype(str))
        print("\ndisagreements by arm, label and (grade -> reward), top 40:")
        print(x.groupby(["arm", "label", "pair"]).size().sort_values(ascending=False).head(40).to_string())
        print("\ndisagreements by arm, family and stop reason:")
        print(x.groupby(["arm", "family", "stop_reason"]).size().to_string())
        print("\nlabel flips: label from reward (>=0.999 pass, <=0.001 fail) vs label from grade")
        rl = pd.Series("partial", index=g.index)
        rl[g.outcome_reward >= 0.999] = "pass"
        rl[g.outcome_reward <= 0.001] = "fail"
        rl[g.outcome_reward.isna()] = "none"
        print(pd.crosstab([g.arm, g.label], rl.rename("reward_label")).to_string())
    print("\n## families (graded rows), every family listed")
    fam = g.groupby("family").agg(rows=("label", "size"), tasks=("task_id", "nunique"), groups=("group_id", "nunique"),
                                  pass_=("label", lambda s: int((s == "pass").sum())),
                                  fail=("label", lambda s: int((s == "fail").sum())),
                                  partial=("label", lambda s: int((s == "partial").sum())),
                                  none=("label", lambda s: int((s == "none").sum())))
    print(fam.sort_values("rows", ascending=False).to_string())
    print("\nsubtypes:", g.groupby(["family", "subtype"]).size().to_string())
    print("\nall attempt rows by family (any status):", df.groupby("family").size().sort_values(ascending=False).to_dict())
    print("\n## generation cap (sampling_json max_tokens) by run, graded rows")
    print(g.groupby(["run"]).agg(max_tokens=("max_tokens", lambda s: sorted(s.unique().tolist())),
                                 temperature=("temperature", lambda s: sorted(s.unique().tolist())),
                                 rows=("label", "size"), steps=("policy_step", "max")).to_string())
    print("\n## stop reasons by label")
    print(pd.crosstab(g.stop_reason, g.label, margins=True).to_string())
    print("\n## mixed groups with the task-grade label (pass and fail in the same group)")
    t_new, grp_new = mixed_table(g, g.label == Label.PASS, g.label == Label.FAIL)
    print(t_new.to_string())
    print("by arm:", grp_new.groupby("arm").agg(groups=("n", "size"), tasks=("task", "nunique")).to_dict())
    print("by policy step:", pd.cut(grp_new.step, [0, 1, 5, 10, 20, 30, 40, 50]).value_counts().sort_index().to_dict())
    print("\n## the same with outcome.reward (rule: >= 0.999 success, <= 0.001 failure)")
    t_old, _ = mixed_table(g, g.outcome_reward >= 0.999, g.outcome_reward <= 0.001)
    print(t_old.to_string())
    print("\n## difference, task grade minus reward")
    print((t_new.reindex(t_old.index.union(t_new.index)).fillna(0) -
           t_old.reindex(t_old.index.union(t_new.index)).fillna(0)).astype(int).to_string())
    grp_new.to_parquet(out_path.replace(".parquet", "_mixed_groups.parquet"))


if __name__ == "__main__":
    main()
