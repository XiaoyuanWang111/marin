"""Prefix value models: print Markdown tables from the CSV tables (no computation beyond selection).

Usage: python -I p2_tables_md.py TABLE_DIR
"""

import os
import sys

import numpy as np
import pandas as pd

FR = (0.1, 0.25, 0.5, 0.75, 0.9)
SINGLE = ("polaris-53k", "reasoning_gym", "math_tir")


def ci(x, lo, hi) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def pct(x, lo, hi) -> str:
    return f"{100 * x:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def sel(t, **kw):
    q = t
    for k, v in kw.items():
        q = q[np.isclose(q[k], v)] if isinstance(v, float) else q[q[k] == v]
    return q


def one(t, **kw):
    q = sel(t, **kw)
    return q.iloc[0] if len(q) == 1 else None


def family_order(fams):
    single = [f for f in SINGLE if f in fams]
    agentic = sorted(f for f in fams if f not in SINGLE and not f.startswith("POOLED"))
    pooled = [f for f in ("POOLED single-answer", "POOLED agentic", "POOLED agentic K3-sample", "POOLED all")
              if f in fams]
    return single + agentic + pooled


def by_f(main, stratum, model="best", form="selected", split="outer", min_pairs=50):
    rows = []
    for fam in family_order(set(main.family)):
        r5 = one(main, split=split, family=fam, stratum=stratum, f=0.5, model=model, form=form)
        if r5 is None or r5.n_pairs < min_pairs:
            continue
        row = {"family": fam, "pairs at f=0.5": int(r5.n_pairs), "tasks": int(r5.n_tasks)}
        for f in FR:
            r = one(main, split=split, family=fam, stratum=stratum, f=f, model=model, form=form)
            row[f"f={f:g}"] = ci(r.acc, r.acc_lo, r.acc_hi) if r is not None else "n/a"
        rows.append(row)
    return md(pd.DataFrame(rows))


def models_table(main, stratum, fams, fs=(0.5, 0.9), split="outer"):
    rows = []
    for fam in fams:
        for f in fs:
            row = {"family": fam, "f": f}
            for m in ("K1text", "K1", "K2", "K3", "best"):
                r = one(main, split=split, family=fam, stratum=stratum, f=f, model=m, form="selected")
                row[m] = ci(r.acc, r.acc_lo, r.acc_hi) if r is not None else "n/a"
            rows.append(row)
    return md(pd.DataFrame(rows))


def forms_table(main, stratum, fams, f=0.5):
    rows = []
    for fam in fams:
        for m in ("K1", "K2", "K3"):
            row = {"family": fam, "model": m}
            for form in ("pointwise", "pairwise", "selected"):
                r = one(main, split="outer", family=fam, stratum=stratum, f=f, model=m, form=form)
                row[form] = ci(r.acc, r.acc_lo, r.acc_hi) if r is not None else "n/a"
            rows.append(row)
    return md(pd.DataFrame(rows))


def length_table(main, stratum, fams, fs=(0.5, 0.9)):
    rows = []
    for fam in fams:
        for f in fs:
            r = one(main, split="outer", family=fam, stratum=stratum, f=f, model="best", form="selected")
            if r is None:
                continue
            rows.append({"family": fam, "f": f, "all pairs": ci(r.acc, r.acc_lo, r.acc_hi),
                         "length-matched": ci(r.acc_matched, r.acc_matched_lo, r.acc_matched_hi),
                         "matched pairs": int(r.n_matched), "rule: shorter passes": f"{r.shorter_rule_same_pairs:.3f}"})
    return md(pd.DataFrame(rows))


def variance_table(var, fams, strata=("completed", "all"), fs=(0.5, 0.9)):
    rows = []
    for fam in fams:
        for st in strata:
            row = {"family": fam, "stratum": st}
            for f in fs:
                r = one(var, split="outer", family=fam, stratum=st, f=f, model="best", form="selected")
                row[f"f={f:g}"] = pct(r.r2, r.r2_lo, r.r2_hi) if r is not None else "n/a"
                if r is not None:
                    row["groups"] = int(r.n_groups)
            rows.append(row)
    return md(pd.DataFrame(rows))


def main() -> None:
    d = sys.argv[1]
    main_t = pd.read_csv(os.path.join(d, "main.csv"))
    var = pd.read_csv(os.path.join(d, "variance.csv"))
    pooled = ["POOLED single-answer", "POOLED agentic"]
    print("### T1 best, outer, completed\n")
    print(by_f(main_t, "completed"))
    print("\n### T2 best, outer, not completed (families with at least 50 pairs at f = 0.5)\n")
    print(by_f(main_t, "not_completed"))
    print("\n### T2b best, outer, all pairs\n")
    print(by_f(main_t, "all"))
    print("\n### T3 models, outer, completed\n")
    print(models_table(main_t, "completed", ["polaris-53k", "reasoning_gym"] + pooled
                       + (["POOLED agentic K3-sample"] if "POOLED agentic K3-sample" in set(main_t.family) else [])))
    print("\n### T3b models, outer, not completed\n")
    print(models_table(main_t, "not_completed", ["POOLED agentic", "POOLED all"]))
    print("\n### T3c forms at f = 0.5, completed\n")
    print(forms_table(main_t, "completed", ["polaris-53k", "reasoning_gym", "POOLED agentic"]))
    print("\n### T4 time split, best\n")
    rows = []
    for fam in pooled + ["polaris-53k", "reasoning_gym"]:
        for st in ("completed", "not_completed"):
            for f in (0.5, 0.9):
                r = one(main_t, split="time", family=fam, stratum=st, f=f, model="best", form="selected")
                o = one(main_t, split="outer", family=fam, stratum=st, f=f, model="best", form="selected")
                if r is None or r.n_pairs < 30:
                    continue
                rows.append({"family": fam, "stratum": st, "f": f, "pairs": int(r.n_pairs),
                             "time split": ci(r.acc, r.acc_lo, r.acc_hi),
                             "outer folds (same cell)": ci(o.acc, o.acc_lo, o.acc_hi)})
    print(md(pd.DataFrame(rows)))
    print("\n### T5 length, completed\n")
    print(length_table(main_t, "completed", ["polaris-53k", "reasoning_gym"] + pooled))
    print("\n### T6 within-group variance explained, best\n")
    print(variance_table(var, ["polaris-53k", "reasoning_gym"] + pooled + ["POOLED all"]))
    sh = pd.read_csv(os.path.join(d, "shuffled.csv"))
    print("\n### T7 shuffled labels (selected form)\n")
    q = sh[sh.form == "selected"].copy()
    q["acc"] = [ci(a, b, c) for a, b, c in zip(q.acc, q.acc_lo, q.acc_hi)]
    print(md(q[["model", "family", "f", "n_pairs", "acc", "contains_half"]]))
    print(f"\nshuffled rows, all forms: {len(sh)}, intervals containing 0.5: {int(sh.contains_half.sum())}")
    a1 = pd.read_csv(os.path.join(d, "a1_own.csv"))
    print("\n### T8 A1 own-length protocol, best\n")
    q = a1[(a1.model == "best") & a1.family.isin(pooled + ["polaris-53k", "reasoning_gym"])].copy()
    q["auc"] = [ci(a, b, c) for a, b, c in zip(q.auc, q.auc_lo, q.auc_hi)]
    q["best of group"] = [ci(a, b, c) for a, b, c in zip(q.best_of_group, q.best_lo, q.best_hi)]
    q["worst of group"] = [ci(a, b, c) for a, b, c in zip(q.worst_of_group, q.worst_lo, q.worst_hi)]
    q["group pass rate"] = q.random_baseline.map(lambda x: f"{x:.3f}")
    print(md(q[["family", "g", "n_groups", "auc", "best of group", "worst of group", "group pass rate"]]))
    a2 = pd.read_csv(os.path.join(d, "a2_pooled.csv"))
    print("\n### T9 A2 pooled AUC (pointwise cuts of test tasks, by drawn f), best\n")
    q = a2[(a2.model == "best") & a2.family.isin(pooled + ["polaris-53k", "reasoning_gym", "POOLED all"])].copy()
    for c in ("pooled_auc", "auc_loo_group_rate", "auc_family_rate"):
        q[c] = q[c].map(lambda x: f"{x:.3f}")
    print(md(q[["family", "f", "n_rollouts", "pooled_auc", "auc_loo_group_rate", "auc_family_rate"]]))
    a3 = pd.read_csv(os.path.join(d, "a3_ev.csv"))
    print("\n### T10 A3 explained variance, best\n")
    q = a3[(a3.model == "best") & a3.family.isin(pooled + ["polaris-53k", "reasoning_gym", "POOLED all"])].copy()
    q["EV against LOO group mean"] = [ci(a, b, c) for a, b, c in zip(q.ev_rel_loo, q.ev_rel_lo, q.ev_rel_hi)]
    q["1 - MSE(value)/Var(r)"] = q.ev_value_vs_var.map(lambda x: f"{x:.3f}")
    q["1 - MSE(LOO mean)/Var(r)"] = q.ev_loo_ref_vs_var.map(lambda x: f"{x:.3f}")
    q["slope b"] = q.mean_slope_b.map(lambda x: f"{x:.3f}")
    print(md(q[["family", "f", "n_attempts", "EV against LOO group mean", "1 - MSE(value)/Var(r)",
                "1 - MSE(LOO mean)/Var(r)", "slope b"]]))
    a4 = pd.read_csv(os.path.join(d, "a4_length.csv"))
    print("\n### T11 A4 value against log total length inside (group, label) cells, f = 0.5\n")
    q = a4[a4.family.isin(pooled + ["polaris-53k", "reasoning_gym"])].copy()
    q["corr"] = [ci(a, b, c) for a, b, c in zip(q.corr_value_log_length, q.lo, q.hi)]
    print(md(q[["model", "family", "n_attempts", "corr"]]))
    a5 = pd.read_csv(os.path.join(d, "a5_stated.csv"))
    print("\n### T12 A5 answers stated before the cut, best\n")
    q = a5[a5.model == "best"].copy()
    q["acc without flagged pairs"] = [ci(a, b, c) for a, b, c in zip(q.acc_unflagged, q.lo, q.hi)]
    q["share flagged"] = q.share_flagged.map(lambda x: f"{100 * x:.1f}%")
    print(md(q[["family", "f", "n_pairs", "share flagged", "n_unflagged", "acc without flagged pairs"]]))
    an = pd.read_csv(os.path.join(d, "answers.csv"))
    print("\n### T13 answer side table, best\n")
    q = an[an.model == "best"].copy()
    q["acc, differing answers"] = [ci(a, b, c) for a, b, c in zip(q.acc_diff_answers, q.lo, q.hi)]
    q["same answer"] = q.share_same_answer.map(lambda x: f"{100 * x:.1f}%")
    print(md(q[["family", "stratum", "f", "n_pairs", "both_extracted", "same answer", "n_diff",
                "acc, differing answers"]]))
    ex = pd.read_csv(os.path.join(d, "answer_extraction.csv"))
    print("\n### T13b extraction\n")
    print(md(ex))
    sl = pd.read_csv(os.path.join(d, "selection.csv"))
    print("\n### T16 selection (outer folds and time)\n")
    print(md(sl[["model", "domain", "split", "selected", "best_c_pointwise", "best_c_pairwise", "selected_inner_acc",
                 "n_pointwise", "n_pairs"]].round(3)))


if __name__ == "__main__":
    main()
