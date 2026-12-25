"""Upstream's group-informative curve against the measured informative share, per bin.

Upstream's curriculum (`vendor/skyrl/skyrl-train/skyrl_train/curriculum.py` at upstream/main e1110e23) weights a bin
by a curve of the bin's pass rate p: `group-informative` is 1 - p^n - (1-p)^n, "the probability a GRPO group has
nonzero advantage variance". That holds when every row of the bin has pass rate p. This table sets the curve's
value at the bin's pooled pass rate beside the measured share of mixed groups, with bins taken as the family and as
family x subtype, on the eligible groups of the public loop-judge set (n = the group's labelled attempts, 6 to 8).
A third column gives the curve at each task's own pass rate (a task is a task id at one cap; its pass rate is over
all its attempts in the scope), evaluated at each group's own n and averaged over the groups: what the curve gives
when the unit is the row, not the bin. It reuses the same attempts, so it is an in-sample reference, not a forecast.
The definition here is the reproduction script's.

Usage: python -I curve_calibration.py BUILD_DIR OUT_CSV
"""
import os
import sys

import numpy as np
import pandas as pd

build, out_csv = sys.argv[1], sys.argv[2]
a = pd.read_parquet(os.path.join(build, "attempts.parquet"),
                    columns=["run", "policy_step", "group_id", "repetition_index", "retry_index", "task_id", "family",
                             "subtype", "label", "max_tokens"])
a = a[a.label.isin(["pass", "fail"])].copy()
a = a.sort_values("retry_index").drop_duplicates(["run", "task_id", "group_id", "repetition_index"], keep="last")
a["subtype"] = a.subtype.fillna("")
g = a.groupby(["run", "family", "subtype", "task_id", "group_id", "policy_step"]).agg(
    n=("label", "size"), k=("label", lambda s: int((s == "pass").sum())), cap=("max_tokens", "first")).reset_index()
g = g[g.n >= 6].copy()
g["mixed"] = (g.k > 0) & (g.k < g.n)


def curve(p, n):
    return 1.0 - p**n - (1.0 - p) ** n


def bin_row(name, level, d):
    p = d.k.sum() / d.n.sum()
    n_mean = d.n.mean()
    by_task = d.groupby(["task_id", "cap"])
    task_rate = (by_task.k.transform("sum") / by_task.n.transform("sum")).to_numpy()
    task_curve = np.mean(curve(task_rate, d.n.to_numpy()))
    return dict(level=level, bin=name, groups=len(d), tasks=d.task_id.nunique(), pass_rate=round(p, 3),
                curve_at_bin_rate=round(float(np.mean(curve(p, d.n.to_numpy()))), 3),
                mixed_share=round(d.mixed.mean(), 3), curve_over_tasks=round(float(task_curve), 3),
                mean_n=round(n_mean, 2))


rows = [bin_row("all", "pooled", g)]
for scope, d0 in (("all steps", g), ("step 1", g[g.policy_step == 1])):
    for fam, d in d0.groupby("family"):
        if len(d) >= 200:
            rows.append(bin_row(f"{fam} [{scope}]", "family", d))
sub = []
for (fam, st), d in g.groupby(["family", "subtype"]):
    if len(d) >= 100 and st != "":
        sub.append(bin_row(f"{fam} / {st}", "subtype", d))
out = pd.DataFrame(rows + sub)
out.to_csv(out_csv, index=False)
pd.set_option("display.width", 220)
print(out[out.level != "subtype"].to_string(index=False))
s = pd.DataFrame(sub)
print("\nsubtype bins with at least 100 groups:", len(s), "| families:", s.bin.str.split(" / ").str[0].nunique())
for label, d in (("families, all steps", out[(out.level == "family") & out.bin.str.contains("all steps")]), ("subtype bins", s)):
    err = (d.curve_at_bin_rate - d.mixed_share)
    w = d.groups / d.groups.sum()
    print(f"{label}: bins {len(d)}, group-weighted mean of (curve - measured) {float((err * w).sum()):.3f}, "
          f"mean absolute {float((err.abs() * w).sum()):.3f}, Spearman of curve vs measured "
          f"{d.curve_at_bin_rate.corr(d.mixed_share, method='spearman'):.3f}, "
          f"of |pass rate - 0.5| vs measured {(d.pass_rate - 0.5).abs().corr(d.mixed_share, method='spearman'):.3f}")
print(s.sort_values("groups", ascending=False).head(12).to_string(index=False))
