"""Cross-run yield of a k-attempt screen at step 1, and what dropped tasks become later (DEFINITIONS.md section 9).

Screen: the first k labelled attempts (by repetition index; the last retry of each attempt) of a task's screen group
(DEFINITIONS.md section 7) in run A, k in {2, 4, 8}. Target: the three-way class of the task's screen group in another run B with
the same cap (all its labelled attempts). Both orders of each run pair count.
Plain rule R_k: keep the task if the k attempts are neither all pass nor all fail.
Posterior rule P_k (k = 2, 4): keep if the beta-binomial posterior predictive probability that a group of 8 is mixed
is at least the family's base mixed share; prior Beta(a, b) and base share fitted on the family's screen groups of
tasks in the other four task folds (the folds of DEFINITIONS.md section 3).
Weights: "task" gives each task weight 1 spread over its ordered pairs; "pair" gives each ordered pair weight 1.
Intervals: 2,000 resamples of tasks inside families.

Dropped tasks over time: tasks whose 8-attempt screen in A was all-fail (or all-pass), against every eligible group
of the task at steps 2-50 in another run B with the same cap: class shares by step bin.

Usage: python -I step_a5_screen_yield.py ATTEMPTS_SLIM GROUPS ATTEMPTS_DIR TABLES_DIR
"""

import os
import sys

import numpy as np
import pandas as pd

import part1_lib as L
import step_a2 as A

KS = (2, 4, 8)
POSTERIOR_KS = (2, 4)
GROUP_SIZE = 8
MIN_PAIRED_TASKS = 40
MIN_TASKS_TO_READ = 30


def class_of(n_pass: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.where(n_pass == 0, "all-fail", np.where(n_pass == n, "all-pass", "mixed"))


def screen_with_labels(g: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    s1 = A.screen_groups(g).merge(labels, on=["run", "task_id", "step", "group_id"], how="left")
    assert s1.labels.notna().all()
    assert (s1.labels.str.len() == s1.n_pf).all()
    for k in KS:
        first = s1.labels.str[:k]
        s1[f"s{k}"] = first.str.count("1")
        s1[f"n{k}"] = first.str.len()
    s1["fold"] = s1.task_id.map(L.fold_of)
    return s1


def posterior_keep(s1: pd.DataFrame) -> pd.DataFrame:
    """Per screen group, the posterior rule's decision for k = 2 and 4 (prior from the other folds' tasks)."""
    out = s1.copy()
    for k in POSTERIOR_KS:
        out[f"post{k}"] = np.nan
        out[f"pmix{k}"] = np.nan
    for fam, x in s1.groupby("family"):
        for fold in range(5):
            fit = x[x.fold != fold]
            idx = x.index[x.fold == fold]
            if len(idx) == 0 or len(fit) < 10 or fit.mixed.all() or (~fit.mixed).all():
                continue
            a, b = A.fit_beta_binomial(fit.n_pass.to_numpy(), fit.n_pf.to_numpy())
            base = fit.mixed.mean()
            for k in POSTERIOR_KS:
                s = out.loc[idx, f"s{k}"].to_numpy(float)
                n = out.loc[idx, f"n{k}"].to_numpy(float)
                pm = A.bb_mixed_prob(a + s, b + n - s, GROUP_SIZE)
                out.loc[idx, f"pmix{k}"] = pm
                out.loc[idx, f"post{k}"] = (pm >= base).astype(float)
    return out


def ordered_pairs(s1: pd.DataFrame, caps: dict) -> pd.DataFrame:
    cols = ["run", "task_id", "family", "state", "pass_rate"] + [f"s{k}" for k in KS] + [f"n{k}" for k in KS] + \
        [f"post{k}" for k in POSTERIOR_KS]
    a = s1[cols].rename(columns={c: c + "_a" for c in cols if c not in ("task_id", "family")})
    b = s1[["run", "task_id", "state", "pass_rate"]].rename(columns={"run": "run_b", "state": "state_b",
                                                                     "pass_rate": "pass_rate_b"})
    p = a.merge(b, on="task_id")
    p = p[(p.run_a != p.run_b) & np.array([caps[x] == caps[y] for x, y in zip(p.run_a, p.run_b)], bool)]
    p = p.reset_index(drop=True)
    p["w_task"] = 1.0 / p.groupby("task_id").task_id.transform("size")
    p["mixed_b"] = (p.state_b == "mixed").astype(float)
    return p


def rule_metrics(p: pd.DataFrame, keep: np.ndarray, boot: L.Boot, fams: list, wcol: str) -> dict:
    w = p[wcol].to_numpy(float)
    y = p.mixed_b.to_numpy(float)
    keep = keep.astype(float)
    tot = L.boot_sum_pooled(boot, w, fams)
    kept = L.boot_sum_pooled(boot, w * keep, fams)
    mix = L.boot_sum_pooled(boot, w * y, fams)
    kept_mix = L.boot_sum_pooled(boot, w * keep * y, fams)
    drop_mix = mix - kept_mix
    return dict(
        kept_share=L.summarise(L.ratio(kept, tot)).fmt(3),
        mixed_share_all=L.summarise(L.ratio(mix, tot)).fmt(3),
        mixed_share_if_kept=L.summarise(L.ratio(kept_mix, kept)).fmt(3),
        mixed_retained=L.summarise(L.ratio(kept_mix, mix)).fmt(3),
        mixed_share_if_dropped=L.summarise(L.ratio(drop_mix, tot - kept)).fmt(3),
        yield_kept_over_all=L.summarise(L.ratio(L.ratio(kept_mix, kept), L.ratio(mix, tot))).fmt(3),
    )


def yield_table(p: pd.DataFrame) -> pd.DataFrame:
    tasks = p.groupby("family").task_id.nunique()
    groups = [(f, [f]) for f in sorted(tasks.index) if tasks[f] >= MIN_PAIRED_TASKS] + [("pooled", sorted(tasks.index))]
    rules = [(f"R_{k}", (lambda k: lambda d: ((d[f"s{k}_a"] > 0) & (d[f"s{k}_a"] < d[f"n{k}_a"])).to_numpy())(k), k)
             for k in KS]
    rules += [(f"P_{k}", (lambda k: lambda d: (d[f"post{k}_a"] == 1).to_numpy())(k), k) for k in POSTERIOR_KS]
    rows = []
    for wcol in ("w_task", "w_pair"):
        for name, fams in groups:
            sub_mask = p.family.isin(fams).to_numpy()
            for rule, fn, k in rules:
                keep = fn(p) & sub_mask
                ok = p[f"post{k}_a"].notna().to_numpy() if rule.startswith("P_") else np.ones(len(p), bool)
                # rows without a posterior decision (family too small in the fit folds) are left out of P_k
                pp = p[ok]
                bb = L.make_boot(pp.family.to_numpy(), pp.task_id.to_numpy())
                m = rule_metrics(pp, keep[ok], bb, fams, wcol)
                rows.append(dict(weighting=wcol[2:], family=name, rule=rule, k=k,
                                 ordered_pairs=int(pp.family.isin(fams).sum()),
                                 tasks=int(pp[pp.family.isin(fams)].task_id.nunique()),
                                 screens_with_fewer_than_k=int((pp[pp.family.isin(fams)][f"n{k}_a"] < k).sum()), **m))
    return pd.DataFrame(rows)


def class_table(p: pd.DataFrame) -> pd.DataFrame:
    """B's class given A's class at k = 8 (A's first 8 labelled attempts), pooled and the five forecast families."""
    p = p.copy()
    p["class_a"] = class_of(p.s8_a.to_numpy(), p.n8_a.to_numpy())
    rows = []
    for name, sub in [("pooled", p)] + [(f, p[p.family == f]) for f in sorted(p.family.unique())
                                         if p[p.family == f].task_id.nunique() >= MIN_PAIRED_TASKS]:
        boot = L.make_boot(sub.family.to_numpy(), sub.task_id.to_numpy())
        fams = sorted(sub.family.unique())
        for ca in A.CLASSES:
            m = (sub.class_a == ca).to_numpy(float)
            for wcol in ("w_task", "w_pair"):
                w = sub[wcol].to_numpy(float) * m
                den = L.boot_sum_pooled(boot, w, fams)
                row = dict(family=name, weighting=wcol[2:], class_a=ca, ordered_pairs=int(m.sum()),
                           tasks=int(sub[m == 1].task_id.nunique()))
                for cb in A.CLASSES:
                    num = L.boot_sum_pooled(boot, w * (sub.state_b == cb).to_numpy(float), fams)
                    row[f"B {cb}"] = L.summarise(L.ratio(num, den)).fmt(3)
                rows.append(row)
    return pd.DataFrame(rows)


def dropped_over_time(g: pd.DataFrame, s1: pd.DataFrame, caps: dict) -> pd.DataFrame:
    e = g[g.eligible & (g.step >= 2)][["run", "task_id", "step", "group_id", "state"]].rename(
        columns={"run": "run_b", "state": "state_b"})
    a = s1[["run", "task_id", "family", "s8", "n8"]].copy()
    a["class_a"] = class_of(a.s8.to_numpy(), a.n8.to_numpy())
    m = e.merge(a.rename(columns={"run": "run_a"}), on="task_id")
    m = m[(m.run_a != m.run_b) & np.array([caps[x] == caps[y] for x, y in zip(m.run_a, m.run_b)], bool)]
    m = m.reset_index(drop=True)
    m["step_bin"] = [L.bin_label(int(s), A.DECAY_BINS) for s in m.step]
    rows = []
    for ca in ("all-fail", "all-pass"):
        for fam_name, fams in [("pooled", None)] + [(f, [f]) for f in sorted(m.family.unique())]:
            for lo, hi in A.DECAY_BINS:
                sbin = L.bin_label(lo, A.DECAY_BINS)
                sub = m[(m.class_a == ca) & (m.step_bin == sbin)]
                if fams is not None:
                    sub = sub[sub.family.isin(fams)]
                if len(sub) == 0:
                    continue
                sub = sub.copy()
                sub["w_task"] = 1.0 / sub.groupby("task_id").task_id.transform("size")
                boot = L.make_boot(sub.family.to_numpy(), sub.task_id.to_numpy())
                f_all = sorted(sub.family.unique())
                ntask = sub.task_id.nunique()
                row = dict(class_a=ca, family=fam_name, step_bin=sbin, pairs=len(sub), tasks=ntask,
                           runs_b=sub.run_b.nunique(), readable=ntask >= MIN_TASKS_TO_READ)
                for wcol in ("w_pair", "w_task"):
                    w = np.ones(len(sub)) if wcol == "w_pair" else sub.w_task.to_numpy(float)
                    den = L.boot_sum_pooled(boot, w, f_all)
                    for cb in A.CLASSES:
                        num = L.boot_sum_pooled(boot, w * (sub.state_b == cb).to_numpy(float), f_all)
                        row[f"{cb} ({wcol[2:]})"] = L.summarise(L.ratio(num, den)).fmt(3)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    attempts_path, groups_path, attempts_dir, out = sys.argv[1:5]
    a = pd.read_parquet(attempts_path, columns=["file_run", "group_id", "repetition_index", "retry_index", "task_id",
                                                "policy_step", "label"])
    g = pd.read_parquet(groups_path)
    caps = A.run_caps(attempts_dir)
    labels = A.group_attempt_labels(a)
    del a
    s1 = posterior_keep(screen_with_labels(g, labels))
    p = ordered_pairs(s1, caps)
    p["w_pair"] = 1.0
    print(f"Screen groups {len(s1)}; same-cap ordered pairs {len(p)} over {p.task_id.nunique()} tasks; screens with "
          f"fewer than 8 labelled attempts {int((s1.n8 < 8).sum())}; posterior decisions missing "
          f"{int(s1.post2.isna().sum())}.\n")
    y = yield_table(p)
    y.to_csv(os.path.join(out, "screen_yield_k_attempts.csv"), index=False)
    print(y[y.weighting == "task"].drop(columns="weighting").set_index(["family", "rule"]).to_markdown())
    c = class_table(p)
    c.to_csv(os.path.join(out, "screen_class_given_class_k8.csv"), index=False)
    print("\nB's class given A's class at k = 8:\n")
    print(c.set_index(["family", "weighting", "class_a"]).to_markdown())
    d = dropped_over_time(g, s1, caps)
    d.to_csv(os.path.join(out, "screen_dropped_over_time.csv"), index=False)
    print("\nDropped tasks over time (same cap, other run):\n")
    print(d[d.family == "pooled"].set_index(["class_a", "step_bin"]).to_markdown())
    print("\nBy family (readable cells only):\n")
    print(d[(d.family != "pooled") & d.readable].set_index(["class_a", "family", "step_bin"]).to_markdown())


if __name__ == "__main__":
    main()
