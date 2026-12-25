"""From the attempt tables alone: labels, eligible groups, families, persistence, splits, screen.

Usage: python -I step_a.py ATTEMPTS_SLIM_PARQUET GROUPS_OUT_PARQUET TABLES_DIR
Prints a Markdown summary; writes CSV tables into TABLES_DIR. Definitions: DEFINITIONS.md.
"""

import os
import sys

import numpy as np
import pandas as pd

import part1_lib as L

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
pd.set_option("display.max_columns", 40)
S2_FIT_MAX_STEP = 10
S2_TEST_MIN_STEP = 21
TOO_FEW_TASKS = 30
TOO_FEW_CLASS = 10


def md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    return df.to_markdown(floatfmt=floatfmt)


def reward_class(r) -> str:
    if r is None or (isinstance(r, float) and np.isnan(r)):
        return "null"
    if r == 1.0:
        return "1"
    if r == 0.0:
        return "0"
    return "other"


def label_vs_reward(a: pd.DataFrame, out: str) -> str:
    gr = a[a["status"] == "graded"].copy()
    gr["arm"] = gr["file_run"].map(L.arm_of)
    gr["reward_class"] = gr["reward"].map(reward_class)
    t = pd.crosstab([gr["arm"], gr["label"]], gr["reward_class"])
    t.to_csv(os.path.join(out, "label_vs_reward_by_arm.csv"))
    lines = ["Graded attempts: label (task grade) against `outcome.reward`, by arm (measured):", "", md(t, ".0f"), ""]
    for arm, x in gr.groupby("arm"):
        dis = ((x.label == "pass") & (x.reward_class != "1")) | ((x.label == "fail") & (x.reward_class != "0"))
        lines.append(f"- {arm}: {len(x)} graded attempts; label pass/fail but reward not 1/0 respectively: "
                     f"{int(dis.sum())} ({dis.mean():.2%}); partial label: {int((x.label == 'partial').sum())}.")
    other = gr[(gr.label == "pass") & (gr.reward_class == "other")]
    if len(other):
        lines.append(f"- Rewards of pass-labelled attempts with reward not 1 (top values): "
                     f"{other.reward.round(3).value_counts().head(8).to_dict()}")
    fail_other = gr[(gr.label == "fail") & (gr.reward_class != "0")]
    if len(fail_other):
        lines.append(f"- Rewards of fail-labelled attempts with reward not 0 (top values): "
                     f"{fail_other.reward.round(3).value_counts().head(8).to_dict()}")
    excl = a[a["status"] != "graded"]["status"].value_counts().to_dict()
    lines.append(f"- Attempts left out (status not graded): {excl}.")
    return "\n".join(lines)


def family_tables(g: pd.DataFrame, out: str) -> str:
    e = g[g.eligible]
    t = g.groupby("family").agg(labelled_groups=("eligible", "size"), eligible_groups=("eligible", "sum"))
    t2 = e.groupby("family").agg(tasks=("task_id", "nunique"), runs=("run", "nunique"), mixed=("mixed", "sum"),
                                 mixed_share=("mixed", "mean"),
                                 all_pass_share=("state", lambda s: (s == "all-pass").mean()),
                                 all_fail_share=("state", lambda s: (s == "all-fail").mean()),
                                 mean_pass_rate=("pass_rate", "mean"), partial_attempts=("n_partial", "sum"))
    t = t.join(t2).sort_values("eligible_groups", ascending=False)
    t.to_csv(os.path.join(out, "family_table.csv"))
    arm = e.groupby(["family", "arm"]).agg(groups=("mixed", "size"), mixed_share=("mixed", "mean")).unstack("arm")
    arm.columns = [f"{a}_{b}" for a, b in arm.columns]
    arm = arm.loc[t.index]
    arm.to_csv(os.path.join(out, "family_by_arm.csv"))
    e = e.assign(step_bin=[L.bin_label(int(s), L.STEP_BINS) for s in e.step])
    sb_order = [L.bin_label(lo, L.STEP_BINS) for lo, _ in L.STEP_BINS]
    sb_n = e.pivot_table(index="family", columns="step_bin", values="mixed", aggfunc="size").reindex(
        index=t.index, columns=sb_order)
    sb_m = e.pivot_table(index="family", columns="step_bin", values="mixed", aggfunc="mean").reindex(
        index=t.index, columns=sb_order)
    sb_n.to_csv(os.path.join(out, "family_by_stepbin_groups.csv"))
    sb_m.to_csv(os.path.join(out, "family_by_stepbin_mixed_share.csv"))
    sub = e[e.subtype.notna()].groupby(["family", "subtype"]).agg(
        groups=("mixed", "size"), tasks=("task_id", "nunique"), mixed_share=("mixed", "mean"),
        mean_pass_rate=("pass_rate", "mean"))
    sub.to_csv(os.path.join(out, "solver_subtypes.csv"))
    lines = [
        f"Labelled groups: {len(g)}; eligible (>= 6 pass/fail attempts): {int(g.eligible.sum())}; distribution of "
        f"pass/fail attempts per labelled group: {g.n_pf.value_counts().sort_index().to_dict()} (measured).", "",
        "Families, eligible groups (measured):", "", md(t), "",
        "By arm (eligible groups and mixed share, measured):", "", md(arm), "",
        "Eligible groups by policy-step bin (measured):", "", md(sb_n, ".0f"), "",
        "Mixed share by policy-step bin (measured):", "", md(sb_m), "",
        "Subtypes of the two solver families (measured):", "", md(sub), "",
    ]
    return "\n".join(lines)


def step_structure(g: pd.DataFrame, out: str) -> str:
    e = g[g.eligible]
    r = e.groupby("run").agg(arm=("arm", "first"), max_step=("step", "max"), eligible_groups=("step", "size"),
                             groups_step1=("step", lambda s: int((s == 1).sum())))
    r["tasks_step1"] = e[e.step == 1].groupby("run").task_id.nunique()
    later = e[e.step > 1].groupby(["run", "step"]).size().groupby("run").mean()
    r["mean_groups_per_later_step"] = later
    r = r.sort_values(["max_step", "eligible_groups"], ascending=False)
    r.to_csv(os.path.join(out, "runs_step_structure.csv"))
    fam_run = e[e.step == 1].pivot_table(index="family", columns="run", values="task_id", aggfunc="nunique").fillna(0)
    fam_run.astype(int).to_csv(os.path.join(out, "tasks_with_step1_group_by_family_run.csv"))
    tasks1 = e[e.step == 1].groupby("family").task_id.nunique().rename("tasks_with_step1_group")
    long_runs = r[r.max_step > 1].index
    tasks1_long = e[(e.step == 1) & e.run.isin(long_runs)].groupby("family").task_id.nunique().rename(
        "tasks_with_step1_group_in_runs_past_step1")
    tf = pd.concat([tasks1, tasks1_long], axis=1).fillna(0).astype(int).sort_values("tasks_with_step1_group",
                                                                                     ascending=False)
    lines = ["Runs: steps reached, eligible groups, step-1 groups (measured):", "", md(r, ".1f"), "",
             "Tasks with an eligible step-1 group, by family (all runs, and runs that went past step 1; measured; "
             "per run: `tables/tasks_with_step1_group_by_family_run.csv`):", "", md(tf, ".0f"), ""]
    return "\n".join(lines)


def persistence(g: pd.DataFrame, out: str) -> str:
    p = L.persistence_pairs(g)
    p.to_csv(os.path.join(out, "persistence_pairs.csv"), index=False)
    boot = L.make_boot(p.family.to_numpy(), p.task_id.to_numpy())
    fams = sorted(boot.rows)
    rows = []
    gap_sets = [(lab, p.gap_bin == lab) for lab in L.GAP_LABELS] + [("5+", p.gap >= 5)]
    for glab, gsel in gap_sets:
        for state in ("mixed", "all-pass", "all-fail"):
            sel = (gsel & (p.state1 == state)).to_numpy()
            num_v = np.where(sel, p.mixed2.to_numpy(float), 0.0)
            den_v = np.where(sel, p.ref2.to_numpy(float), 0.0)
            cnt_v = sel.astype(float)
            for fam in fams + ["pooled"]:
                famset = fams if fam == "pooled" else [fam]
                num = L.boot_sum_pooled(boot, num_v, famset)
                den = L.boot_sum_pooled(boot, den_v, famset)
                cnt = L.boot_sum_pooled(boot, cnt_v, famset)
                if cnt[0] == 0:
                    continue
                est = L.summarise(L.ratio(num, den))
                rows.append(dict(gap=glab, state1=state, family=fam, pairs=int(cnt[0]),
                                 tasks=int(p[sel & p.family.isin(famset).to_numpy()].task_id.nunique()),
                                 mixed_share_s2=num[0] / cnt[0], ref_share=den[0] / cnt[0],
                                 ratio=est.point, ratio_lo=est.lo, ratio_hi=est.hi))
    rt = pd.DataFrame(rows)
    rt.to_csv(os.path.join(out, "persistence_ratios.csv"), index=False)
    arows = []
    for glab, gsel in gap_sets:
        sel = gsel.to_numpy()
        for predictor, score in (("mixed at s1", (p.state1 == "mixed").to_numpy(float)),
                                 ("p(1-p) at s1 (descriptive)", (p.pass_rate1 * (1 - p.pass_rate1)).to_numpy())):
            sub = p[sel]
            if len(sub) == 0:
                continue
            b = L.make_boot(sub.family.to_numpy(), sub.task_id.to_numpy())
            per, pooled = L.boot_auc(b, score[sel], sub.mixed2.to_numpy(float))
            for fam, est in list(per.items()) + [("pooled", pooled)]:
                n = len(sub) if fam == "pooled" else int((sub.family == fam).sum())
                arows.append(dict(gap=glab, predictor=predictor, family=fam, pairs=n, auc=est.point, auc_lo=est.lo,
                                  auc_hi=est.hi))
    at = pd.DataFrame(arows)
    at.to_csv(os.path.join(out, "persistence_auc.csv"), index=False)
    pooled_r = rt[rt.family == "pooled"].assign(
        ratio_ci=lambda x: [L.Estimate(a, b, c).fmt(2) for a, b, c in zip(x.ratio, x.ratio_lo, x.ratio_hi)])
    pooled_a = at[at.family == "pooled"].assign(
        auc_ci=lambda x: [L.Estimate(a, b, c).fmt(3) for a, b, c in zip(x.auc, x.auc_lo, x.auc_hi)])
    fam5 = rt[(rt.gap == "5+") & (rt.state1 == "mixed")].assign(
        ratio_ci=lambda x: [L.Estimate(a, b, c).fmt(2) for a, b, c in zip(x.ratio, x.ratio_lo, x.ratio_hi)])
    fam5a = at[(at.gap == "5+") & (at.predictor == "mixed at s1")].assign(
        auc_ci=lambda x: [L.Estimate(a, b, c).fmt(3) for a, b, c in zip(x.auc, x.auc_lo, x.auc_hi)])
    lines = [
        f"Pairs (same run, same task, eligible groups at s1 < s2): {len(p)} over {p.task_id.nunique()} tasks and "
        f"{p.run.nunique()} runs; by gap bin {p.gap_bin.value_counts().reindex(L.GAP_LABELS).fillna(0).astype(int).to_dict()} "
        f"(measured).", "",
        "Observed over expected ratio of mixed at s2, pooled over families (measured):", "",
        md(pooled_r[["gap", "state1", "pairs", "tasks", "mixed_share_s2", "ref_share", "ratio_ci"]].set_index("gap")),
        "",
        "Gap 5 or more, state mixed at s1, by family (measured):", "",
        md(fam5[["family", "pairs", "tasks", "mixed_share_s2", "ref_share", "ratio_ci"]].set_index("family")), "",
        "AUC of the s1 predictor for mixed at s2, inside the family, pooled (measured):", "",
        md(pooled_a[["gap", "predictor", "pairs", "auc_ci"]].set_index("gap")), "",
        "Gap 5 or more, predictor mixed at s1, by family (measured):", "",
        md(fam5a[["family", "pairs", "auc_ci"]].set_index("family")), "",
    ]
    return "\n".join(lines)


def retest(g: pd.DataFrame, out: str) -> str:
    e = g[g.eligible]
    lines = []
    # Same-step retest: two eligible groups of one task at one step of one run.
    rows = []
    for (run, task, step), x in e.groupby(["run", "task_id", "step"]):
        if len(x) < 2:
            continue
        m = x.mixed.to_numpy()
        for i in range(len(x)):
            for j in range(len(x)):
                if i != j:
                    rows.append((x.family.iloc[0], task, float(m[i]), float(m[j])))
    for name, rws in (("same run, same step", rows), ("control vs treatment at step 1", None)):
        if rws is None:
            rws = []
            s1 = e[e.step == 1]
            for (launch, task), x in s1.groupby(["launch", "task_id"]):
                c = x[x.arm == "control"].sort_values("first_finish_ms")
                t = x[x.arm == "treatment"].sort_values("first_finish_ms")
                if len(c) == 0 or len(t) == 0:
                    continue
                mc, mt = float(c.mixed.iloc[0]), float(t.mixed.iloc[0])
                rws += [(x.family.iloc[0], task, mc, mt), (x.family.iloc[0], task, mt, mc)]
        d = pd.DataFrame(rws, columns=["family", "task_id", "a", "b"])
        if len(d) == 0:
            lines.append(f"- {name}: no pairs.")
            continue
        b = L.make_boot(d.family.to_numpy(), d.task_id.to_numpy())
        per, pooled = L.boot_auc(b, d.a.to_numpy(), d.b.to_numpy())
        agree = (d.a == d.b).mean()
        tab = pd.DataFrame([dict(family=f, ordered_pairs=int((d.family == f).sum()), auc=est.fmt(3))
                            for f, est in per.items()] + [dict(family="pooled", ordered_pairs=len(d),
                                                               auc=pooled.fmt(3))]).set_index("family")
        tab.to_csv(os.path.join(out, f"retest_{name.replace(' ', '_').replace(',', '')}.csv"))
        lines += [f"Retest, {name}: {len(d) // 2} task pairs over {d.task_id.nunique()} tasks; agreement of mixed "
                  f"{agree:.3f}; within-family AUC (measured):", "", md(tab), ""]
    return "\n".join(lines)


def split_structure(g: pd.DataFrame, out: str) -> str:
    e = g[g.eligible].copy()
    e["fold"] = e.task_id.map(L.fold_of)
    s1 = e.groupby(["family", "fold"]).agg(test_groups=("mixed", "size"), test_tasks=("task_id", "nunique"),
                                            test_mixed=("mixed", "sum")).unstack("fold")
    s1.to_csv(os.path.join(out, "split_s1_folds.csv"))
    fam_tot = e.groupby("family").agg(groups=("mixed", "size"), tasks=("task_id", "nunique"), mixed=("mixed", "sum"))
    fs1 = e.groupby(["family", "fold"]).task_id.nunique().unstack("fold")
    fam_tot["S1_test_tasks_per_fold_min"] = fs1.min(axis=1)
    fam_tot["S1_test_tasks_per_fold_max"] = fs1.max(axis=1)
    fit = e[e.step <= S2_FIT_MAX_STEP]
    fit_tasks = set(fit.task_id)
    test = e[(e.step >= S2_TEST_MIN_STEP) & ~e.task_id.isin(fit_tasks)]
    later_all = e[e.step >= S2_TEST_MIN_STEP]
    s2 = pd.DataFrame({
        "fit_groups": fit.groupby("family").size(), "fit_tasks": fit.groupby("family").task_id.nunique(),
        "fit_mixed": fit.groupby("family").mixed.sum(),
        "groups_steps_21plus": later_all.groupby("family").size(),
        "test_groups": test.groupby("family").size(), "test_tasks": test.groupby("family").task_id.nunique(),
        "test_mixed": test.groupby("family").mixed.sum(),
    }).fillna(0).astype(int)
    s2["test_runs"] = test.groupby("family").run.nunique()
    s2["too_few_to_say"] = (s2.test_tasks < TOO_FEW_TASKS) | (s2.test_mixed < TOO_FEW_CLASS) | (
        (s2.test_groups - s2.test_mixed) < TOO_FEW_CLASS)
    s2 = s2.sort_values("fit_groups", ascending=False)
    s2.to_csv(os.path.join(out, "split_s2.csv"))
    lines = [
        "S1 (5 folds by task): every eligible group is a test group once (measured):", "",
        md(fam_tot.sort_values("groups", ascending=False), ".0f"), "",
        f"S2 (fit steps 1-{S2_FIT_MAX_STEP}, test steps >= {S2_TEST_MIN_STEP} on tasks absent from the fit set; "
        f"'too few' = under {TOO_FEW_TASKS} test tasks or under {TOO_FEW_CLASS} mixed or non-mixed test groups; "
        "measured):", "", md(s2, ".0f"), "",
        f"S2 test runs: {sorted(test.run.unique())} (measured).", "",
    ]
    return "\n".join(lines)


def screen(g: pd.DataFrame, out: str) -> str:
    e = g[g.eligible]
    s1 = e[e.step == 1].sort_values("first_finish_ms").drop_duplicates(["run", "task_id"], keep="first")
    screen_of = s1.set_index(["run", "task_id"])[["n_pass", "n_pf", "state"]]
    later = e[(e.step >= 6) & (e.step <= 50)].copy()
    later["step_bin"] = [L.bin_label(int(s), L.LATER_STEP_BINS) for s in later.step]
    key = pd.MultiIndex.from_arrays([later.run, later.task_id])
    has = key.isin(screen_of.index)
    lines = [f"Screen groups (eligible step-1 groups, one per run and task): {len(s1)}; with fewer than 8 labelled "
             f"attempts: {int((s1.n_pf < 8).sum())} (measured). Later groups (steps 6 to 50): {len(later)}; of which "
             f"the same run has a screen group for the task: {int(has.sum())} (measured).", ""]
    lt = later[has].copy()
    sc = screen_of.loc[pd.MultiIndex.from_arrays([lt.run, lt.task_id])]
    lt["s_pass"] = sc.n_pass.to_numpy()
    lt["s_n"] = sc.n_pf.to_numpy()
    lt["s_state"] = sc.state.to_numpy()
    lt.to_csv(os.path.join(out, "screen_later_groups.csv"), index=False)
    if len(lt) == 0:
        return "\n".join(lines + ["No later group has a screen group in its run."])
    lines.append(f"Later groups with a screen group: by run {lt.run.value_counts().to_dict()}; by family "
                 f"{lt.family.value_counts().to_dict()}; screen state of their tasks "
                 f"{lt.drop_duplicates(['run', 'task_id']).s_state.value_counts().to_dict()} (measured).")
    lines.append("")
    boot = L.make_boot(lt.family.to_numpy(), lt.task_id.to_numpy())
    fams = sorted(boot.rows)
    mixed = lt.mixed.to_numpy(float)
    allp = (lt.state == "all-pass").to_numpy(float)
    allf = (lt.state == "all-fail").to_numpy(float)
    rows = []
    for rname, a, b in L.SCREEN_RULES:
        keep = np.array([L.screen_keeps(int(k), int(n), a, b) for k, n in zip(lt.s_pass, lt.s_n)], float)
        drop = 1 - keep
        for sbin in ["all"] + [L.bin_label(lo, L.LATER_STEP_BINS) for lo, _ in L.LATER_STEP_BINS]:
            bsel = np.ones(len(lt)) if sbin == "all" else (lt.step_bin == sbin).to_numpy(float)
            for fam in fams + ["pooled"]:
                fs = fams if fam == "pooled" else [fam]

                def s(v):
                    return L.boot_sum_pooled(boot, v * bsel, fs)

                n_all, n_keep, n_drop = s(np.ones(len(lt))), s(keep), s(drop)
                if n_all[0] == 0:
                    continue
                vals = {
                    "mixed_share_kept": L.ratio(s(mixed * keep), n_keep),
                    "mixed_share_dropped": L.ratio(s(mixed * drop), n_drop),
                    "share_of_mixed_lost": L.ratio(s(mixed * drop), s(mixed)),
                    "share_of_all_pass_removed": L.ratio(s(allp * drop), s(allp)),
                    "share_of_all_fail_removed": L.ratio(s(allf * drop), s(allf)),
                    "share_of_groups_kept": L.ratio(n_keep, n_all),
                }
                row = dict(rule=rname, step_bin=sbin, family=fam, later_groups=int(n_all[0]),
                           kept_groups=int(n_keep[0]))
                for k, v in vals.items():
                    est = L.summarise(v)
                    row[k] = est.point
                    row[k + "_ci"] = est.fmt(3)
                rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "screen_table.csv"), index=False)
    show = ["later_groups", "kept_groups", "mixed_share_kept_ci", "mixed_share_dropped_ci", "share_of_mixed_lost_ci",
            "share_of_all_pass_removed_ci", "share_of_all_fail_removed_ci"]
    for rname, _, _ in L.SCREEN_RULES:
        x = t[(t.rule == rname) & (t.family == "pooled")].set_index("step_bin")[show]
        lines += [f"Screen {rname}, pooled over families, by step bin (measured):", "", md(x, ".0f"), ""]
        y = t[(t.rule == rname) & (t.step_bin == "all")].set_index("family")[show]
        lines += [f"Screen {rname}, all later steps, by family (measured):", "", md(y, ".0f"), ""]
    return "\n".join(lines)


def main() -> None:
    attempts_path, groups_out, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    a = pd.read_parquet(attempts_path)
    g = L.build_groups(a)
    g.to_parquet(groups_out)
    parts = [
        ("A.1 Labels against outcome.reward", label_vs_reward(a, out)),
        ("A.2 Families and eligible groups", family_tables(g, out)),
        ("A.3 What policy step 1 is in this data", step_structure(g, out)),
        ("A.4 Persistence on seen prompts", persistence(g, out)),
        ("A.5 Retest ceilings (descriptive)", retest(g, out)),
        ("A.6 Structure of the two splits", split_structure(g, out)),
        ("A.7 Pre-RL screen (descriptive)", screen(g, out)),
    ]
    for title, text in parts:
        print(f"### {title}\n\n{text}\n")


if __name__ == "__main__":
    main()
