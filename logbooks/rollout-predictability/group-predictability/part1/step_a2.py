"""Additions of DEFINITIONS.md section 9: upstream-comparable shares, cross-run reliability of a
step-1 screen and its decay, the oracle ceiling of the AUC of `mixed`, and the k-attempt side of the yardstick.

Usage: python -I step_a2.py ATTEMPTS_SLIM GROUPS ATTEMPTS_DIR TABLES_DIR WORK_DIR
Prints Markdown; writes CSV tables into TABLES_DIR and the yardstick draws into WORK_DIR/yardstick.parquet.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import betaln, gammaln

import part1_lib as L

N_SIM = 200_000
DECAY_BINS = ((2, 5), (6, 10), (11, 20), (21, 30), (31, 40), (41, 50))
CLASSES = ("all-fail", "mixed", "all-pass")
YARD_K = (1, 2, 3)


def md(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt)


def run_caps(attempts_dir: str) -> dict:
    caps = {}
    for f in sorted(glob.glob(os.path.join(attempts_dir, "*.parquet"))):
        run = os.path.basename(f).split("@")[0]
        sj = pq.ParquetFile(f).read(columns=["sampling_json"]).column(0).unique().to_pylist()
        vals = {json.loads(s)["max_tokens"] for s in sj}
        caps.setdefault(run, set()).update(vals)
    out = {}
    for run, vals in caps.items():
        assert len(vals) == 1, (run, vals)
        out[run] = vals.pop()
    return out


# ---------------------------------------------------------------- weighted statistics under the cluster bootstrap


def boot_moments(boot, fam, x, y):
    """Weighted sums (w, x, y, xx, yy, xy) per bootstrap row for the family's rows."""
    return [L.boot_sum(boot, v, fam) for v in (np.ones_like(x), x, y, x * x, y * y, x * y)]


def pearson_from(m):
    w, sx, sy, sxx, syy, sxy = m
    cov = sxy / w - (sx / w) * (sy / w)
    vx = sxx / w - (sx / w) ** 2
    vy = syy / w - (sy / w) ** 2
    return L.ratio(cov, np.sqrt(np.clip(vx * vy, 0, None)))


def weighted_family_mean(per_values: dict, weights: dict) -> np.ndarray:
    """Mean of family statistics (each an array over bootstrap rows), weighted by the family's point count."""
    num = 0.0
    den = 0.0
    for fam, v in per_values.items():
        ok = np.isfinite(v)
        num = num + np.where(ok, v, 0) * weights[fam]
        den = den + np.where(ok, weights[fam], 0)
    return L.ratio(num, den)


# ---------------------------------------------------------------- addition 2.1: upstream-comparable shares


def upstream_shares(g: pd.DataFrame, out: str) -> str:
    e = g[g.eligible].copy()
    e["step_bin"] = [L.bin_label(int(s), L.STEP_BINS) for s in e.step]
    order = [L.bin_label(lo, L.STEP_BINS) for lo, _ in L.STEP_BINS]
    st = pd.crosstab([e.family, e.step_bin], e.state, normalize="index")
    st["groups"] = e.groupby(["family", "step_bin"]).size()
    pooled_bins = pd.crosstab(e.step_bin, e.state, normalize="index").reindex(order)
    pooled_bins["groups"] = e.groupby("step_bin").size().reindex(order)
    pooled_all = e.state.value_counts(normalize=True)
    fam_all = pd.crosstab(e.family, e.state, normalize="index")
    fam_all["groups"] = e.groupby("family").size()
    st.to_csv(os.path.join(out, "upstream_state_shares_family_stepbin.csv"))
    pooled_bins.to_csv(os.path.join(out, "upstream_state_shares_pooled_stepbin.csv"))
    fam_all.to_csv(os.path.join(out, "upstream_state_shares_family.csv"))
    first = e.sort_values(["step", "first_finish_ms"]).drop_duplicates(["run", "task_id"], keep="first")
    e["is_first"] = e.index.isin(first.index)
    first_state = first.set_index(["run", "task_id"]).state
    key = pd.MultiIndex.from_arrays([e.run, e.task_id])
    e["first_state"] = first_state.reindex(key).to_numpy()
    rows = []
    for fam, x in list(e.groupby("family")) + [("pooled", e)]:
        f = x[x.is_first]
        r = x[~x.is_first & (x.first_state == "all-pass")]
        rows.append(dict(family=fam, run_task_first_appearances=len(f),
                         first_all_pass=int((f.state == "all-pass").sum()),
                         share_first_all_pass=(f.state == "all-pass").mean(),
                         share_of_groups_that_are_all_pass_first=((x.is_first) & (x.state == "all-pass")).mean(),
                         repeats_of_first_all_pass=len(r), repeats_all_pass_again=int((r.state == "all-pass").sum()),
                         share_all_pass_again=(r.state == "all-pass").mean() if len(r) else np.nan))
    ft = pd.DataFrame(rows).set_index("family")
    ft.to_csv(os.path.join(out, "upstream_first_appearance.csv"))
    app = e.groupby(["run", "task_id"]).size()
    long_runs = e.groupby("run").step.max()
    long_runs = long_runs[long_runs > 1].index
    app_long = app[app.index.get_level_values(0).isin(long_runs)]
    lines = [
        "All-fail / mixed / all-pass shares of eligible groups, pooled over families, by step bin (measured; "
        "upstream on Big Mochi steps 1-66: all-0 8.8%, mixed 46.9%, all-1 44.4%):", "", md(pooled_bins), "",
        f"Pooled over all steps (measured): {pooled_all.round(3).to_dict()}.", "",
        "By family, all steps (measured; by family and step bin: `tables/upstream_state_shares_family_stepbin.csv`):",
        "", md(fam_all), "",
        "First appearance of a task in a run, and its repeats in the same run (measured; upstream: 32% of groups were "
        "all-1 first appearances, all-1 again on 84.1% (714/849) of repeats):", "", md(ft), "",
        f"Eligible groups per task per run (measured): all runs mean {app.mean():.3f}, distribution "
        f"{app.value_counts().sort_index().to_dict()}; runs that went past step 1 ({len(long_runs)}) mean "
        f"{app_long.mean():.3f}, distribution {app_long.value_counts().sort_index().to_dict()} (upstream: 1.38).", "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- addition 2.2: cross-run reliability of a screen


def screen_groups(g: pd.DataFrame) -> pd.DataFrame:
    e = g[g.eligible]
    return e[e.step == 1].sort_values("first_finish_ms").drop_duplicates(["run", "task_id"], keep="first")


def cross_run_pairs(s1: pd.DataFrame, caps: dict) -> pd.DataFrame:
    rows = []
    for task, x in s1.groupby("task_id"):
        if len(x) < 2:
            continue
        x = x.sort_values("run")
        runs = x.run.to_numpy()
        arms = x.arm.to_numpy()
        pr = x.pass_rate.to_numpy()
        stt = x.state.to_numpy()
        fam = x.family.iloc[0]
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                combo = "-".join(sorted((arms[i], arms[j])))
                cap = "same cap" if caps[runs[i]] == caps[runs[j]] else "different caps"
                rows.append((task, fam, runs[i], runs[j], combo, cap, pr[i], pr[j], stt[i], stt[j]))
    return pd.DataFrame(rows, columns=["task_id", "family", "run_a", "run_b", "arms", "caps", "x_a", "x_b", "state_a",
                                       "state_b"])


def reliability_table(p: pd.DataFrame, s1: pd.DataFrame, label: str) -> pd.DataFrame:
    """Agreement, symmetric Pearson (= pairs stable share) and the binomial-model share, per family and pooled."""
    sym = pd.concat([p.rename(columns={"x_a": "x", "x_b": "y", "state_a": "c1", "state_b": "c2"}),
                     p.rename(columns={"x_b": "x", "x_a": "y", "state_b": "c1", "state_a": "c2"})], ignore_index=True)
    if len(sym) == 0:
        return pd.DataFrame()
    boot = L.make_boot(sym.family.to_numpy(), sym.task_id.to_numpy())
    agree = (sym.c1 == sym.c2).to_numpy(float)
    x = sym.x.to_numpy(float)
    y = sym.y.to_numpy(float)
    rows = []
    per_r = {}
    per_w = {}
    agree_num = agree_den = 0.0
    for fam in boot.rows:
        a_num = L.boot_sum(boot, agree, fam)
        a_den = L.boot_sum(boot, np.ones_like(agree), fam)
        r = pearson_from(boot_moments(boot, fam, x, y))
        agree_num = agree_num + a_num
        agree_den = agree_den + a_den
        per_r[fam] = r
        per_w[fam] = a_den[0] / 2
        runs = set(p.run_a) | set(p.run_b)
        sg = s1[(s1.family == fam) & s1.run.isin(runs)]
        sg = sg[sg.task_id.isin(set(sym.task_id[sym.family == fam]))]
        rows.append(dict(set=label, family=fam, pairs=int(a_den[0] / 2), tasks=int(sym[sym.family == fam].task_id.nunique()),
                         agreement=L.summarise(L.ratio(a_num, a_den)).fmt(3),
                         pearson_pairs_stable_share=L.summarise(r).fmt(3),
                         binomial_model_stable_share=binomial_share(sg)))
    pooled_r = weighted_family_mean(per_r, per_w)
    rows.append(dict(set=label, family="pooled", pairs=int(agree_den[0] / 2), tasks=int(sym.task_id.nunique()),
                     agreement=L.summarise(L.ratio(agree_num, agree_den)).fmt(3),
                     pearson_pairs_stable_share=L.summarise(pooled_r).fmt(3) + " (family-weighted)",
                     binomial_model_stable_share=""))
    return pd.DataFrame(rows)


def binomial_share(sg: pd.DataFrame) -> str:
    """1 - mean(x(1 - x)/(n - 1)) / var(x) over single screen groups (point estimate)."""
    if len(sg) < 10:
        return "n/a"
    x = sg.pass_rate.to_numpy(float)
    n = sg.n_pf.to_numpy(float)
    noise = np.mean(x * (1 - x) / (n - 1))
    v = np.var(x, ddof=1)
    return f"{1 - noise / v:.3f}" if v > 0 else "n/a"


def arms_at_step1(s1: pd.DataFrame) -> str:
    rows = []
    for (launch, task), x in s1.groupby(["launch", "task_id"]):
        c = x[x.arm == "control"]
        t = x[x.arm == "treatment"]
        if len(c) and len(t):
            rows.append((x.family.iloc[0], task, c.pass_rate.iloc[0], t.pass_rate.iloc[0], c.state.iloc[0],
                         t.state.iloc[0]))
    d = pd.DataFrame(rows, columns=["family", "task_id", "pc", "pt", "sc", "st"])
    boot = L.make_boot(d.family.to_numpy(), d.task_id.to_numpy())
    fams = list(boot.rows)
    out = [f"Control against treatment at step 1, the same launch and task ({len(d)} task-launch pairs over "
           f"{d.task_id.nunique()} tasks; difference treatment minus control, pooled over families; measured):"]
    for name, vc, vt in [("pass rate", d.pc, d.pt)] + [(f"share {c}", (d.sc == c).astype(float), (d.st == c).astype(float))
                                                         for c in CLASSES]:
        diff = L.boot_sum_pooled(boot, (vt - vc).to_numpy(float), fams)
        n = L.boot_sum_pooled(boot, np.ones(len(d)), fams)
        mc = vc.mean()
        mt = vt.mean()
        out.append(f"- {name}: control {mc:.3f}, treatment {mt:.3f}, difference "
                   f"{L.summarise(L.ratio(diff, n)).fmt(3)}.")
    return "\n".join(out)


def cross_run(g: pd.DataFrame, caps: dict, out: str) -> str:
    s1 = screen_groups(g)
    p = cross_run_pairs(s1, caps)
    tabs = [reliability_table(p, s1, "all pairs")]
    for combo in ("control-control", "treatment-treatment", "control-treatment"):
        tabs.append(reliability_table(p[p.arms == combo], s1, combo))
    for cap in ("same cap", "different caps"):
        tabs.append(reliability_table(p[p.caps == cap], s1, cap))
    t = pd.concat(tabs, ignore_index=True)
    t.to_csv(os.path.join(out, "cross_run_reliability.csv"), index=False)
    lines = [f"Screen groups at step 1: {len(s1)} over {s1.task_id.nunique()} tasks and {s1.run.nunique()} runs; tasks "
             f"with screen groups in two or more runs: {p.task_id.nunique()}; run pairs: {len(p)} (by arms "
             f"{p.arms.value_counts().to_dict()}, by caps {p.caps.value_counts().to_dict()}) (measured).", "",
             "Three-way agreement, Pearson of pass rates (symmetric, equal to the pairs estimate of the stable share), "
             "and the binomial-model stable share from single screen groups (measured):", "",
             md(t[t.set == "all pairs"].drop(columns="set").set_index("family")), "",
             "Pooled rows by arm combination and by cap (measured; per family in "
             "`tables/cross_run_reliability.csv`):", "",
             md(t[t.family == "pooled"].drop(columns=["family", "binomial_model_stable_share"]).set_index("set")), "",
             arms_at_step1(s1), ""]
    five = t[t.family.isin(L.FIVE_FAMILIES) & t.set.isin(["same cap", "different caps"])]
    lines += ["The five forecast families by cap (measured):", "",
              md(five.drop(columns=["binomial_model_stable_share"]).set_index(["family", "set"])), ""]
    return "\n".join(lines), s1


# ---------------------------------------------------------------- addition 2.3: decay of a screen


def decay(g: pd.DataFrame, s1: pd.DataFrame, caps: dict, out: str) -> str:
    e = g[g.eligible]
    later = e[e.step >= 2]
    scr = s1[["run", "task_id", "pass_rate", "state", "family"]].rename(
        columns={"run": "run_a", "pass_rate": "x_a", "state": "c_a"})
    m = later[["run", "task_id", "step", "pass_rate", "state"]].rename(
        columns={"run": "run_b", "pass_rate": "x_b", "state": "c_b"}).merge(scr, on="task_id")
    m["same_run"] = np.where(m.run_a == m.run_b, "same run", "other run")
    m["step_bin"] = [L.bin_label(int(s), DECAY_BINS) for s in m.step]
    m["caps"] = np.where([caps[a] == caps[b] for a, b in zip(m.run_a, m.run_b)], "same cap", "different caps")
    rows = []
    for which in ("same run", "other run"):
        sub_w = m[m.same_run == which]
        for sbin in [L.bin_label(lo, DECAY_BINS) for lo, _ in DECAY_BINS]:
            sub = sub_w[sub_w.step_bin == sbin]
            if len(sub) == 0:
                continue
            boot = L.make_boot(sub.family.to_numpy(), sub.task_id.to_numpy())
            agree = (sub.c_a == sub.c_b).to_numpy(float)
            x = sub.x_a.to_numpy(float)
            y = sub.x_b.to_numpy(float)
            per_r, per_w = {}, {}
            an = ad = 0.0
            for fam in boot.rows:
                an = an + L.boot_sum(boot, agree, fam)
                d = L.boot_sum(boot, np.ones_like(agree), fam)
                ad = ad + d
                per_r[fam] = pearson_from(boot_moments(boot, fam, x, y))
                per_w[fam] = d[0]
                fs = sub[sub.family == fam]
                rows.append(dict(which=which, step_bin=sbin, family=fam, pairs=len(fs), tasks=fs.task_id.nunique(),
                                 agreement=L.summarise(L.ratio(L.boot_sum(boot, agree, fam), d)).fmt(3),
                                 agreement_from_marginals=chance_agreement(fs), pearson=L.summarise(per_r[fam]).fmt(3)))
            rows.append(dict(which=which, step_bin=sbin, family="pooled", pairs=len(sub), tasks=sub.task_id.nunique(),
                             agreement=L.summarise(L.ratio(an, ad)).fmt(3),
                             agreement_from_marginals=chance_agreement(sub),
                             pearson=L.summarise(weighted_family_mean(per_r, per_w)).fmt(3) + " (family-weighted)"))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "screen_decay.csv"), index=False)
    lines = ["Decay: the step-1 screen group of a task in run A against every eligible group of the task at step s >= 2 "
             "in run B, pooled over families (measured; per family in `tables/screen_decay.csv`):", "",
             md(t[t.family == "pooled"].drop(columns="family").set_index(["which", "step_bin"])), ""]
    five = t[t.family.isin(L.FIVE_FAMILIES) & (t.which == "other run")]
    lines += ["Other run, the five forecast families (measured):", "",
              md(five.drop(columns="which").set_index(["family", "step_bin"])), ""]
    return "\n".join(lines)


def chance_agreement(d: pd.DataFrame) -> str:
    if len(d) == 0:
        return "n/a"
    pa = d.c_a.value_counts(normalize=True)
    pb = d.c_b.value_counts(normalize=True)
    return f"{sum(pa.get(c, 0) * pb.get(c, 0) for c in CLASSES):.3f}"


# ---------------------------------------------------------------- addition 3.1: oracle ceiling


def fit_beta_binomial(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    k = np.asarray(k, float)
    n = np.asarray(n, float)

    def nll(theta):
        a, b = np.exp(theta)
        return -np.sum(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b))

    m = np.clip(k.sum() / n.sum(), 0.02, 0.98)
    res = minimize(nll, x0=np.log([m * 2, (1 - m) * 2]), method="Nelder-Mead",
                   options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
    a, b = np.exp(res.x)
    return float(a), float(b)


def oracle_ceiling(test: pd.DataFrame, seed: int = L.SEED) -> tuple[dict, float, dict]:
    """Per-family and pooled oracle AUC of `mixed` under per-family beta-binomials fitted to the test groups."""
    rng = np.random.default_rng(seed)
    per = {}
    params = {}
    num_tot = den_tot = 0.0
    counts = test.family.value_counts()
    for fam, x in test.groupby("family"):
        if x.mixed.sum() == 0 or (~x.mixed).sum() == 0:
            continue
        a, b = fit_beta_binomial(x.n_pass.to_numpy(), x.n_pf.to_numpy())
        params[fam] = (a, b)
        p = rng.beta(a, b, N_SIM)
        n = rng.choice(x.n_pf.to_numpy(), N_SIM)
        k = rng.binomial(n, p)
        y = ((k > 0) & (k < n)).astype(float)
        score = 1 - p**n - (1 - p) ** n
        num, den = L.auc_parts(score, y, 1 - y, np.ones((1, N_SIM)))
        per[fam] = float(num[0] / den[0])
        w = counts[fam] / N_SIM
        num_tot += num[0] * w * w
        den_tot += den[0] * w * w
    return per, float(num_tot / den_tot), params


def ceilings(g: pd.DataFrame, out: str) -> str:
    e = g[g.eligible]
    fit = e[e.step <= 10]
    s2_test = e[(e.step >= 21) & ~e.task_id.isin(set(fit.task_id))]
    rows = []
    res = {}
    for name, test in (("S1 (all eligible groups)", e), ("S2 test", s2_test)):
        per, pooled, params = oracle_ceiling(test)
        res[name] = (per, pooled)
        for fam, v in per.items():
            a, b = params[fam]
            rows.append(dict(split=name, family=fam, groups=int((test.family == fam).sum()), beta_a=a, beta_b=b,
                             oracle_auc=v))
        five = [f for f in L.FIVE_FAMILIES if f in per]
        _, pooled5, _ = oracle_ceiling(test[test.family.isin(five)])
        rows.append(dict(split=name, family="pooled", groups=len(test), oracle_auc=pooled))
        rows.append(dict(split=name, family="pooled, five forecast families", groups=int(test.family.isin(five).sum()),
                         oracle_auc=pooled5))
        tt = test[test.family.isin(L.FORECAST_FAMILIES["TaskTrove (both sets)"])]
        _, pooled_tt, _ = oracle_ceiling(tt)
        rows.append(dict(split=name, family="TaskTrove (both sets)", groups=len(tt), oracle_auc=pooled_tt))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "oracle_ceiling.csv"), index=False)
    return "\n".join(["Oracle ceiling of the within-family AUC of `mixed` (beta-binomial per family; measured by "
                      "simulation from fitted parameters):", "", md(t.set_index(["split", "family"])), ""])


# ---------------------------------------------------------------- addition 3.4: k-attempt yardstick


def group_attempt_labels(a: pd.DataFrame) -> pd.DataFrame:
    x = a[a.label.isin(["pass", "fail"])]
    x = x.sort_values("retry_index").drop_duplicates(["file_run", "group_id", "repetition_index"], keep="last")
    x = x.sort_values(["file_run", "group_id", "repetition_index"])
    return x.groupby(["file_run", "task_id", "policy_step", "group_id"]).label.agg(
        lambda s: "".join("1" if v == "pass" else "0" for v in s)).rename("labels").reset_index().rename(
        columns={"file_run": "run", "policy_step": "step"})


def bb_mixed_prob(a, b, m):
    """P(0 < K < m) for K ~ BetaBinomial(m, a, b)."""
    p_all_pass = np.exp(betaln(a + m, b) - betaln(a, b))
    p_all_fail = np.exp(betaln(a, b + m) - betaln(a, b))
    return 1 - p_all_pass - p_all_fail


def yardstick_draws(g: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    e = g[g.eligible].merge(labels, on=["run", "task_id", "step", "group_id"], how="left")
    assert e.labels.notna().all()
    assert (e.labels.str.len() == e.n_pf).all()
    rows = []
    for r in e.itertuples(index=False):
        key = f"{r.run}|{r.group_id}"
        rng = np.random.default_rng(L.stable_hash(key) % (2**32))
        lab = np.array([c == "1" for c in r.labels])
        perm = rng.permutation(len(lab))
        for k in YARD_K:
            drawn = lab[perm[:k]]
            rest = lab[perm[k:]]
            rows.append((r.run, r.task_id, int(r.step), r.group_id, r.family, k, int(drawn.sum()), int(rest.sum()),
                         len(rest)))
    return pd.DataFrame(rows, columns=["run", "task_id", "step", "group_id", "family", "k", "s_drawn", "rest_pass",
                                       "rest_n"])


def yardstick(g: pd.DataFrame, labels: pd.DataFrame, out: str, work: str) -> str:
    y = yardstick_draws(g, labels)
    y["rest_rate"] = y.rest_pass / y.rest_n
    y["rest_mixed"] = (y.rest_pass > 0) & (y.rest_pass < y.rest_n)
    y["fold"] = y.task_id.map(L.fold_of)
    e = g[g.eligible].copy()
    e["fold"] = e.task_id.map(L.fold_of)
    fit_s2 = e[e.step <= 10]
    s2_tasks = set(fit_s2.task_id)
    y["in_s2_test"] = (y.step >= 21) & ~y.task_id.isin(s2_tasks)
    # Priors: S1 per held-out fold from the other folds; S2 from steps 1-10.
    prior = {}
    for fam, x in e.groupby("family"):
        for fold in range(5):
            f = x[x.fold != fold]
            if len(f) >= 10:
                prior[("S1", fold, fam)] = fit_beta_binomial(f.n_pass.to_numpy(), f.n_pf.to_numpy())
        f = fit_s2[fit_s2.family == fam]
        if len(f) >= 10:
            prior[("S2", -1, fam)] = fit_beta_binomial(f.n_pass.to_numpy(), f.n_pf.to_numpy())
    pa = np.full(len(y), np.nan)
    pb = np.full(len(y), np.nan)
    qa = np.full(len(y), np.nan)
    qb = np.full(len(y), np.nan)
    for i, (fam, fold) in enumerate(zip(y.family, y.fold)):
        if ("S1", fold, fam) in prior:
            pa[i], pb[i] = prior[("S1", fold, fam)]
        if ("S2", -1, fam) in prior:
            qa[i], qb[i] = prior[("S2", -1, fam)]
    for split, a, b in (("S1", pa, pb), ("S2", qa, qb)):
        s = y.s_drawn.to_numpy(float)
        k = y.k.to_numpy(float)
        y[f"{split}_pred_rate"] = (a + s) / (a + b + k)
        y[f"{split}_pred_mixed"] = bb_mixed_prob(a + s, b + k - s, y.rest_n.to_numpy(float))
    y.to_parquet(os.path.join(work, "yardstick.parquet"))
    rows = []
    for split in ("S1", "S2"):
        sub_all = y if split == "S1" else y[y.in_s2_test]
        for k in YARD_K:
            sub = sub_all[(sub_all.k == k) & sub_all[f"{split}_pred_rate"].notna()]
            rows += yardstick_rows(sub, split, k, f"{split}_pred_rate", f"{split}_pred_mixed")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "yardstick_k_attempts.csv"), index=False)
    show = t[t.family.isin(list(L.FIVE_FAMILIES) + ["pooled"])]
    return "\n".join(["Yardstick: k attempts of the same group as a screen, predicting the remaining attempts "
                      "(measured):", "", md(show.set_index(["split", "k", "family"])), ""])


def yardstick_rows(sub: pd.DataFrame, split: str, k: int, rate_col: str, mixed_col: str, label: str | None = None):
    rows = []
    if len(sub) == 0:
        return rows
    boot = L.make_boot(sub.family.to_numpy(), sub.task_id.to_numpy())
    per, pooled = L.boot_auc(boot, sub[mixed_col].to_numpy(float), sub.rest_mixed.to_numpy(float))
    pear, spear, wts = {}, {}, {}
    for fam, x in sub.groupby("family"):
        if x.rest_rate.nunique() < 2 or x[rate_col].nunique() < 2:
            continue
        pear[fam] = x[rate_col].corr(x.rest_rate)
        spear[fam] = x[rate_col].corr(x.rest_rate, method="spearman")
        wts[fam] = len(x)
    for fam in sorted(set(sub.family)):
        rows.append(dict(split=split, k=k, predictor=label or f"{k} attempts", family=fam,
                         groups=int((sub.family == fam).sum()), auc_rest_mixed=per[fam].fmt(3),
                         pearson=pear.get(fam, np.nan), spearman=spear.get(fam, np.nan)))
    wsum = sum(wts.values())
    rows.append(dict(split=split, k=k, predictor=label or f"{k} attempts", family="pooled", groups=len(sub),
                     auc_rest_mixed=pooled.fmt(3),
                     pearson=sum(pear[f] * wts[f] for f in wts) / wsum if wsum else np.nan,
                     spearman=sum(spear[f] * wts[f] for f in wts) / wsum if wsum else np.nan))
    return rows


def main() -> None:
    attempts_path, groups_path, attempts_dir, out, work = sys.argv[1:6]
    a = pd.read_parquet(attempts_path, columns=["file_run", "group_id", "repetition_index", "retry_index", "task_id",
                                                "policy_step", "label"])
    g = pd.read_parquet(groups_path)
    caps = run_caps(attempts_dir)
    pd.Series(caps).to_csv(os.path.join(out, "run_caps.csv"))
    print("### A.8 Upstream-comparable shares\n\n" + upstream_shares(g, out) + "\n")
    text, s1 = cross_run(g, caps, out)
    print("### A.9 Cross-run reliability of a step-1 screen\n\n" + text + "\n")
    print("### A.10 Decay of a step-1 screen\n\n" + decay(g, s1, caps, out) + "\n")
    print("### A.11 Oracle ceiling\n\n" + ceilings(g, out) + "\n")
    labels = group_attempt_labels(a)
    print("### A.12 Yardstick, k attempts\n\n" + yardstick(g, labels, out, work) + "\n")


if __name__ == "__main__":
    main()
