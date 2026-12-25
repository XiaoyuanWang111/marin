"""Where the variance of the pass rate and of `mixed` sits: family, task inside family, draw (DEFINITIONS.md section 9).

Data: the step-1 screen groups of DEFINITIONS.md section 7 (one per run and task). A task unit is (task id, cap), because a task
id can carry another prompt under the other cap (`tables/prompt_identity_by_family.csv`). Method of moments, every group weight 1:
- total V: variance of the value over all groups;
- family F: variance of the family means (group-weighted);
- draw D: pooled within-unit variance over units with two or more groups (run to run under one checkpoint and cap,
  plus the sampling of the attempts), sum of squares over degrees of freedom;
- task inside family T = (V - F) - D, the within-family variance less the draw.
For the pass rate the binomial draw variance, the mean of x(1 - x)/(n - 1), is shown beside D.
Intervals: 2,000 resamples of tasks inside families.

Usage: python -I step_a6_variance.py GROUPS ATTEMPTS_DIR TABLES_DIR
"""

import os
import sys

import numpy as np
import pandas as pd

import part1_lib as L
import step_a2 as A


def components(s1: pd.DataFrame, value: str) -> pd.DataFrame:
    d = s1.copy()
    d["v"] = d[value].astype(float)
    d["unit"] = d.task_id + "|" + d.cap.astype(str)
    um = d.groupby("unit").v.transform("mean")
    un = d.groupby("unit").v.transform("size")
    d["ssw"] = (d.v - um) ** 2
    d["dof"] = np.where(un >= 2, (un - 1) / un, 0.0)  # each group carries its share of its unit's n - 1
    d.loc[un < 2, "ssw"] = 0.0
    d["binom"] = d.v * (1 - d.v) / (d.n_pf - 1)
    boot = L.make_boot(d.family.to_numpy(), d.task_id.to_numpy())
    fams = sorted(boot.rows)
    v = d.v.to_numpy(float)
    per = {}
    for fam in fams:
        n = L.boot_sum(boot, np.ones_like(v), fam)
        sx = L.boot_sum(boot, v, fam)
        sxx = L.boot_sum(boot, v * v, fam)
        ssw = L.boot_sum(boot, d.ssw.to_numpy(float), fam)
        dof = L.boot_sum(boot, d.dof.to_numpy(float), fam)
        bn = L.boot_sum(boot, d.binom.to_numpy(float), fam)
        per[fam] = (n, sx, sxx, ssw, dof, bn)
    n = sum(p[0] for p in per.values())
    sx = sum(p[1] for p in per.values())
    sxx = sum(p[2] for p in per.values())
    mean = sx / n
    total = sxx / n - mean**2
    within = sum(p[2] - p[1] ** 2 / p[0] for p in per.values()) / n
    family = total - within
    draw = L.ratio(sum(p[3] for p in per.values()), sum(p[4] for p in per.values()))
    task = within - draw
    binom = sum(p[5] for p in per.values()) / n
    rows = [dict(value=value, family="pooled", groups=int(n[0]), tasks=d.task_id.nunique(),
                 units_with_repeats=int((d.groupby("unit").size() >= 2).sum()),
                 total_variance=total[0], family_share=L.summarise(family / total).fmt(3),
                 task_share=L.summarise(task / total).fmt(3), draw_share=L.summarise(draw / total).fmt(3),
                 binomial_draw_share=L.summarise(binom / total).fmt(3) if value == "pass_rate" else "")]
    for fam in fams:
        fn, fsx, fsxx, fssw, fdof, fbn = per[fam]
        fv = fsxx / fn - (fsx / fn) ** 2
        fd = L.ratio(fssw, fdof)
        sub = d[d.family == fam]
        rows.append(dict(value=value, family=fam, groups=len(sub), tasks=sub.task_id.nunique(),
                         units_with_repeats=int((sub.groupby("unit").size() >= 2).sum()), total_variance=fv[0],
                         family_share="", task_share=L.summarise((fv - fd) / fv).fmt(3),
                         draw_share=L.summarise(fd / fv).fmt(3),
                         binomial_draw_share=L.summarise((fbn / fn) / fv).fmt(3) if value == "pass_rate" else ""))
    return pd.DataFrame(rows)


def main() -> None:
    groups_path, attempts_dir, out = sys.argv[1:4]
    g = pd.read_parquet(groups_path)
    caps = A.run_caps(attempts_dir)
    s1 = A.screen_groups(g).copy()
    s1["cap"] = s1.run.map(caps)
    s1["mixed_f"] = s1.mixed.astype(float)
    t = pd.concat([components(s1, "pass_rate"), components(s1, "mixed_f").assign(value="mixed")], ignore_index=True)
    t.to_csv(os.path.join(out, "variance_family_task_draw.csv"), index=False)
    print(t.set_index(["value", "family"]).to_markdown(floatfmt=".4f"))


if __name__ == "__main__":
    main()
