"""Rollouts generated per informative group under four ways of using a step-1 screen.

Arithmetic on the reproduction script's `screen.csv` (task weighting; R_k keeps a task when the first k attempts of
its step-1 group in run A are neither all pass nor all fail; the target is the task's group in another run B from the
same checkpoint). With f_k the kept share, m the mixed share of B's groups and q_k the mixed share of B's groups if
kept, and groups of 8:

- uniform: 8 / m (every task gets a full group);
- logged: 8 / q_8 (only tasks whose earlier, already generated group was mixed get a group; the screen costs nothing);
- fresh screen: (k + 8 f_k) / (f_k q_k) (k new attempts for every task, then a full group for the kept ones);
- early stop: (k + (8 - k) f_k) / f_k (the k attempts are the group's first k; it is completed only when they are
  not unanimous, so every completed group is mixed, and mixed groups whose first k agree are lost: f_k / f_8 of the
  mixed groups remain).

A fresh screen is paid once and a kept task can be visited again: with V visits to each kept task (and a state that
holds, the report's (b)) the cost is (k + 8 V f_k) / (V f_k q_k), which equals uniform's at
V* = k / (f_k q_k (8 / m - 8 / q_k)), given as `breakeven_visits`.

Nothing here is a new measurement; `share_of_mixed_groups_reached` says how much of the mixed groups a rule reaches.

Usage: python -I screen_economics.py SCREEN_CSV OUT_CSV
"""
import sys

import pandas as pd

s = pd.read_csv(sys.argv[1])
s = s[s.weighting == "task"]
rows = []
for family, d in s.groupby("family", sort=False):
    r = {x.rule: x for x in d.itertuples()}
    m, f8, q8 = r["R_8"].mixed_share, r["R_8"].kept_share, r["R_8"].mixed_share_if_kept
    rows.append(dict(family=family, tasks=r["R_8"].tasks, rule="uniform", rollouts_per_informative_group=8 / m,
                     share_of_tasks_given_a_full_group=1.0, share_of_mixed_groups_reached=1.0))
    rows.append(dict(family=family, tasks=r["R_8"].tasks, rule="logged group of 8",
                     rollouts_per_informative_group=8 / q8, share_of_tasks_given_a_full_group=f8,
                     share_of_mixed_groups_reached=r["R_8"].share_of_mixed_kept))
    for k in (2, 4):
        x = r[f"R_{k}"]
        gain = 8 / m - 8 / x.mixed_share_if_kept
        rows.append(dict(family=family, tasks=x.tasks, rule=f"fresh screen of {k}",
                         rollouts_per_informative_group=(k + 8 * x.kept_share) / (x.kept_share * x.mixed_share_if_kept),
                         share_of_tasks_given_a_full_group=x.kept_share,
                         share_of_mixed_groups_reached=x.share_of_mixed_kept,
                         breakeven_visits=k / (x.kept_share * x.mixed_share_if_kept * gain) if gain > 0 else float("inf")))
        rows.append(dict(family=family, tasks=x.tasks, rule=f"early stop after {k}",
                         rollouts_per_informative_group=(k + (8 - k) * x.kept_share) / x.kept_share,
                         share_of_tasks_given_a_full_group=x.kept_share,
                         share_of_mixed_groups_reached=x.kept_share / f8))
out = pd.DataFrame(rows)
out["against_uniform"] = out.rollouts_per_informative_group / out.groupby("family").rollouts_per_informative_group.transform("first")
out.round(3).to_csv(sys.argv[2], index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
