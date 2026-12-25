"""Decay of a step-1 screen, split by cap, with a matched step-1 reference (DEFINITIONS.md section 9).

For every pair (screen group of task t in run A, eligible group of t at step s >= 2 in run B != A) whose run B also
has a screen group of t, the reference is the same task and run pair at step 1 in both runs. Agreement and Pearson
are computed on the same rows for the later group and for the reference.

Usage: python -I step_a3_decay.py GROUPS ATTEMPTS_DIR TABLES_DIR
"""

import os
import sys

import numpy as np
import pandas as pd

import part1_lib as L
import step_a2 as A


def stats(sub: pd.DataFrame, xa: str, xb: str, ca: str, cb: str) -> tuple[str, str]:
    boot = L.make_boot(sub.family.to_numpy(), sub.task_id.to_numpy())
    agree = (sub[ca] == sub[cb]).to_numpy(float)
    x = sub[xa].to_numpy(float)
    y = sub[xb].to_numpy(float)
    per_r, per_w = {}, {}
    an = ad = 0.0
    for fam in boot.rows:
        an = an + L.boot_sum(boot, agree, fam)
        d = L.boot_sum(boot, np.ones_like(agree), fam)
        ad = ad + d
        per_r[fam] = A.pearson_from(A.boot_moments(boot, fam, x, y))
        per_w[fam] = d[0]
    return L.summarise(L.ratio(an, ad)).fmt(3), L.summarise(A.weighted_family_mean(per_r, per_w)).fmt(3)


def main() -> None:
    groups_path, attempts_dir, out = sys.argv[1:4]
    g = pd.read_parquet(groups_path)
    caps = A.run_caps(attempts_dir)
    s1 = A.screen_groups(g)
    e = g[g.eligible]
    later = e[e.step >= 2][["run", "task_id", "step", "pass_rate", "state"]].rename(
        columns={"run": "run_b", "pass_rate": "x_b", "state": "c_b"})
    scr = s1[["run", "task_id", "pass_rate", "state", "family"]].rename(
        columns={"run": "run_a", "pass_rate": "x_a", "state": "c_a"})
    m = later.merge(scr, on="task_id")
    m = m[m.run_a != m.run_b]
    ref = s1[["run", "task_id", "pass_rate", "state"]].rename(
        columns={"run": "run_b", "pass_rate": "x_b1", "state": "c_b1"})
    m = m.merge(ref, on=["run_b", "task_id"], how="left")
    m["caps"] = np.where([caps[a] == caps[b] for a, b in zip(m.run_a, m.run_b)], "same cap", "different caps")
    m["step_bin"] = [L.bin_label(int(s), A.DECAY_BINS) for s in m.step]
    rows = []
    for cap in ("same cap", "different caps", "all"):
        mc = m if cap == "all" else m[m.caps == cap]
        for sbin in [L.bin_label(lo, A.DECAY_BINS) for lo, _ in A.DECAY_BINS]:
            sub = mc[mc.step_bin == sbin]
            if len(sub) == 0:
                continue
            agree, pear = stats(sub, "x_a", "x_b", "c_a", "c_b")
            matched = sub[sub.x_b1.notna()]
            row = dict(caps=cap, step_bin=sbin, pairs=len(sub), tasks=sub.task_id.nunique(),
                       runs_b=sub.run_b.nunique(), agreement=agree, pearson=pear, matched_pairs=len(matched))
            if len(matched):
                ma, mp = stats(matched, "x_a", "x_b", "c_a", "c_b")
                ra, rp = stats(matched, "x_a", "x_b1", "c_a", "c_b1")
                row.update(matched_agreement_later=ma, matched_agreement_step1=ra, matched_pearson_later=mp,
                           matched_pearson_step1=rp)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "screen_decay_by_cap_matched.csv"), index=False)
    run_b = m.groupby(["run_b", "caps"]).size().unstack(fill_value=0)
    print("Decay across runs (run B != run A), by cap, with the matched step-1 reference (measured):\n")
    print(t.set_index(["caps", "step_bin"]).to_markdown())
    print("\nLater groups by run B and cap combination (measured):\n")
    print(run_b.to_markdown())
    fam_mix = m.groupby(["caps", "family"]).size().unstack(fill_value=0)
    print("\nPairs by family and cap combination (measured):\n")
    print(fam_mix.to_markdown())


if __name__ == "__main__":
    main()
