"""Prompt predictors F0, F1, F2-lin, F2-clu, kNN and the step-aware reference on both splits.

Usage: python -I step_b.py GROUPS RUN_PROMPTS EMB_NPZ YARDSTICK TABLES_DIR WORK_DIR [--shuffle [--shuffle-seed=N]] [--exclude=CSV]
With --exclude, the tasks listed in CSV (columns task_id, family) are dropped and only the CSV's families are fitted
and scored; outputs carry the suffix `_noflag` (the report does not use this option).
RUN_PROMPTS is the per-run prompt table of build_run_prompts.py: each group gets the prompt text of its own run, and
features are computed per prompt unit (task id, text); splits, folds and bootstrap clusters stay by task id.
Definitions: DEFINITIONS.md sections 3 to 5 and 9. Writes the per-group test scores to WORK_DIR and the
metric tables to TABLES_DIR; prints Markdown. With --shuffle, `mixed` is shuffled inside each family (seed 0, or N) and
only the S1 AUC of F1 and F2-lin is reported (the control of DEFINITIONS.md section 8).
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

import part1_lib as L

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
C_GRID = (0.01, 0.1, 1.0)
K_GRID = (5, 10, 25, 50, 100)
KNN_PRIOR = 5.0
CLU_PRIOR = 10.0
N_PCA = 32
MIN_FIT_GROUPS = 30
MIN_FIT_CLASS = 5
INNER_FOLDS = 3
COVERAGE_MIN = 20
PLANNED_GROUP_SIZE = 8  # n of the derived P(mixed): the planned group, not the realised labelled count
EPS = 1e-6
MIXED_MODELS = ("F0", "F1", "F2-lin", "F2-clu", "kNN", "step-aware")
RATE_MODELS = ("F0", "F1", "F2-lin", "F2-clu", "kNN", "step-aware")
UNIT_SEP = "##"


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def binom_loss(k, n, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.sum(k * np.log(p) + (n - k) * np.log(1 - p)) / np.sum(n)


# ---------------------------------------------------------------- features


def task_features(tasks: pd.DataFrame, fit_tasks: np.ndarray, emb: dict, use_subtype: bool) -> dict:
    """Standardised features of every prompt unit, fitted on the fit units: (length, subtype) block and embedding PCA."""
    t = tasks.set_index("unit")
    ll = np.log1p(t["tokens"].to_numpy(float))
    ft = np.isin(t.index.to_numpy(), fit_tasks)
    mu, sd = ll[ft].mean(), ll[ft].std() + 1e-9
    z = (ll - mu) / sd
    blocks = [z[:, None], (z**2)[:, None]]
    if use_subtype:
        subs = sorted(t.loc[ft, "subtype"].fillna("none").unique())
        if len(subs) > 1:
            s = t["subtype"].fillna("none").to_numpy()
            blocks.append(np.stack([(s == v).astype(float) for v in subs[1:]], axis=1))
    x1 = np.concatenate(blocks, axis=1)
    e = np.stack([emb[i] for i in t.index])
    n_comp = int(min(N_PCA, ft.sum() - 1, e.shape[1]))
    pca = PCA(n_components=n_comp, random_state=L.SEED).fit(e[ft])
    pe = pca.transform(e)
    pe = (pe - pe[ft].mean(0)) / (pe[ft].std(0) + 1e-9)
    return dict(index=t.index.to_numpy(), x1=x1, x2=np.concatenate([x1, pe], axis=1), emb=e)


def inner_folds(ids: np.ndarray) -> np.ndarray:
    """Inner folds by task id (a prompt unit id carries its task id before UNIT_SEP)."""
    return np.array([L.stable_hash(t.split(UNIT_SEP)[0], seed=1) % INNER_FOLDS for t in ids])


def fit_logistic(X, y, w=None, C=1.0):
    m = LogisticRegression(C=C, max_iter=3000)
    m.fit(X, y, sample_weight=w)
    return m


def choose_c(X, y, groups_task, kind: str, k=None, n=None) -> float:
    """C by 3-fold task-grouped inner validation on the fit rows (log loss, or binomial log loss)."""
    folds = inner_folds(groups_task)
    best, best_c = np.inf, C_GRID[-1]
    for C in C_GRID:
        losses = []
        for f in range(INNER_FOLDS):
            tr, va = folds != f, folds == f
            if va.sum() == 0 or tr.sum() == 0:
                continue
            if kind == "mixed":
                if len(np.unique(y[tr])) < 2:
                    continue
                m = fit_logistic(X[tr], y[tr], C=C)
                losses.append(log_loss(y[va], m.predict_proba(X[va])[:, 1]))
            else:
                m = fit_binomial(X[tr], k[tr], n[tr], C)
                losses.append(binom_loss(k[va], n[va], m.predict_proba(X[va])[:, 1]))
        if losses and np.mean(losses) < best:
            best, best_c = np.mean(losses), C
    return best_c


def fit_binomial(X, k, n, C):
    Xs = np.concatenate([X, X])
    ys = np.r_[np.ones(len(X)), np.zeros(len(X))]
    ws = np.r_[k, n - k].astype(float)
    keep = ws > 0
    return fit_logistic(Xs[keep], ys[keep], ws[keep], C)


def knn_scores(e_fit, fit_stats, e_test, k, prior_rate, kind: str):
    """Smoothed neighbour rate: (sum of counts of the k most similar fit tasks + prior) / (their totals + prior)."""
    sim = e_test @ e_fit.T
    kk = min(k, e_fit.shape[0])
    idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
    if kind == "mixed":
        num = fit_stats["mixed"][idx].sum(1)
        den = fit_stats["groups"][idx].sum(1)
    else:
        num = fit_stats["passes"][idx].sum(1)
        den = fit_stats["attempts"][idx].sum(1)
    return (num + KNN_PRIOR * prior_rate) / (den + KNN_PRIOR)


def choose_k(e_fit, fit_stats, fit_task_ids, prior_rate, kind, rows_task_idx, y_rows, k_rows=None, n_rows=None):
    """k by 3-fold task-grouped inner validation; rows are fit groups, rows_task_idx maps them to fit tasks."""
    folds = inner_folds(fit_task_ids)
    best, best_k = np.inf, K_GRID[0]
    for k in K_GRID:
        losses = []
        for f in range(INNER_FOLDS):
            tr_t = folds != f
            va_rows = folds[rows_task_idx] == f
            if tr_t.sum() < 2 or va_rows.sum() == 0:
                continue
            st = {c: v[tr_t] for c, v in fit_stats.items()}
            va_tasks = np.unique(rows_task_idx[va_rows])
            s = knn_scores(e_fit[tr_t], st, e_fit[va_tasks], k, prior_rate, kind)
            smap = dict(zip(va_tasks, s))
            p = np.array([smap[i] for i in rows_task_idx[va_rows]])
            if kind == "mixed":
                losses.append(log_loss(y_rows[va_rows], p))
            else:
                losses.append(binom_loss(k_rows[va_rows], n_rows[va_rows], p))
        if losses and np.mean(losses) < best:
            best, best_k = np.mean(losses), k
    return best_k


# ---------------------------------------------------------------- one family, one fit/test split


def fit_predict_family(fit: pd.DataFrame, test: pd.DataFrame, tasks: pd.DataFrame, emb: dict, use_subtype: bool):
    """Scores of every test group for every model (mixed and pass-rate heads), plus cluster coverage."""
    out = pd.DataFrame(index=test.index)
    f0_mixed = fit.mixed.mean()
    f0_rate = fit.n_pass.sum() / fit.n_pf.sum()
    for m in MIXED_MODELS:
        out[f"mixed_{m}"] = f0_mixed
    for m in RATE_MODELS:
        out[f"rate_{m}"] = f0_rate
    out["covered"] = False
    out["cluster_fit_tasks"] = 0
    out["knn_k"] = 0
    ym = fit.mixed.to_numpy(float)
    if len(fit) < MIN_FIT_GROUPS or ym.sum() < MIN_FIT_CLASS or (1 - ym).sum() < MIN_FIT_CLASS:
        out["fallback_F0"] = True
        return out
    out["fallback_F0"] = False
    fit_tasks = np.unique(fit.unit.to_numpy())  # prompt units of the fit set
    ft = task_features(tasks[tasks.unit.isin(set(fit.unit) | set(test.unit))], fit_tasks, emb, use_subtype)
    pos = {t: i for i, t in enumerate(ft["index"])}
    fi = np.array([pos[t] for t in fit.unit])
    ti = np.array([pos[t] for t in test.unit])
    kf = fit.n_pass.to_numpy(float)
    nf = fit.n_pf.to_numpy(float)
    # step-aware reference feature (other tasks, same run, steps within 2)
    ref_m_fit = fit.ref_mixed.fillna(f0_mixed).to_numpy()
    ref_m_test = test.ref_mixed.fillna(f0_mixed).to_numpy()
    ref_r_fit = fit.ref_rate.fillna(f0_rate).to_numpy()
    ref_r_test = test.ref_rate.fillna(f0_rate).to_numpy()
    designs = {
        "F1": (ft["x1"][fi], ft["x1"][ti]),
        "F2-lin": (ft["x2"][fi], ft["x2"][ti]),
    }
    for name, (Xf, Xt) in designs.items():
        C = choose_c(Xf, ym, fit.task_id.to_numpy(), "mixed")
        out[f"mixed_{name}"] = fit_logistic(Xf, ym, C=C).predict_proba(Xt)[:, 1]
        C = choose_c(Xf, ym, fit.task_id.to_numpy(), "rate", kf, nf)
        out[f"rate_{name}"] = fit_binomial(Xf, kf, nf, C).predict_proba(Xt)[:, 1]
    Xf = np.c_[ft["x2"][fi], logit(ref_m_fit)]
    Xt = np.c_[ft["x2"][ti], logit(ref_m_test)]
    C = choose_c(Xf, ym, fit.task_id.to_numpy(), "mixed")
    out["mixed_step-aware"] = fit_logistic(Xf, ym, C=C).predict_proba(Xt)[:, 1]
    Xf = np.c_[ft["x2"][fi], logit(ref_r_fit)]
    Xt = np.c_[ft["x2"][ti], logit(ref_r_test)]
    C = choose_c(Xf, ym, fit.task_id.to_numpy(), "rate", kf, nf)
    out["rate_step-aware"] = fit_binomial(Xf, kf, nf, C).predict_proba(Xt)[:, 1]
    # F2-clu: k-means on the fit tasks' embeddings, smoothed per-cluster mixed rate over fit groups
    e_fit_tasks = ft["emb"][[pos[t] for t in fit_tasks]]
    n_clusters = int(min(32, max(2, round(len(fit_tasks) / 40))))
    km = KMeans(n_clusters=n_clusters, random_state=L.SEED, n_init=10).fit(e_fit_tasks)
    task_cluster_fit = dict(zip(fit_tasks, km.labels_))
    cl_fit = np.array([task_cluster_fit[t] for t in fit.unit])
    mixed_c = np.bincount(cl_fit, weights=ym, minlength=n_clusters)
    groups_c = np.bincount(cl_fit, minlength=n_clusters).astype(float)
    tasks_c = np.bincount(km.labels_, minlength=n_clusters)
    rate_c = (mixed_c + CLU_PRIOR * f0_mixed) / (groups_c + CLU_PRIOR)
    pass_c = np.bincount(cl_fit, weights=kf, minlength=n_clusters)
    att_c = np.bincount(cl_fit, weights=nf, minlength=n_clusters)
    prior_att = CLU_PRIOR * PLANNED_GROUP_SIZE
    cl_test = km.predict(ft["emb"][ti])
    out["mixed_F2-clu"] = rate_c[cl_test]
    out["rate_F2-clu"] = ((pass_c + prior_att * f0_rate) / (att_c + prior_att))[cl_test]
    out["cluster_fit_tasks"] = tasks_c[cl_test]
    out["covered"] = tasks_c[cl_test] >= COVERAGE_MIN
    # kNN on the embedding, neighbours among fit tasks
    tix = {t: i for i, t in enumerate(fit_tasks)}
    rows_task_idx = np.array([tix[t] for t in fit.unit])
    stats = dict(mixed=np.bincount(rows_task_idx, weights=ym, minlength=len(fit_tasks)),
                 groups=np.bincount(rows_task_idx, minlength=len(fit_tasks)).astype(float),
                 passes=np.bincount(rows_task_idx, weights=kf, minlength=len(fit_tasks)),
                 attempts=np.bincount(rows_task_idx, weights=nf, minlength=len(fit_tasks)))
    test_tasks = np.unique(test.unit.to_numpy())
    e_test_tasks = ft["emb"][[pos[t] for t in test_tasks]]
    k_m = choose_k(e_fit_tasks, stats, fit_tasks, f0_mixed, "mixed", rows_task_idx, ym)
    s = dict(zip(test_tasks, knn_scores(e_fit_tasks, stats, e_test_tasks, k_m, f0_mixed, "mixed")))
    out["mixed_kNN"] = [s[t] for t in test.unit]
    k_r = choose_k(e_fit_tasks, stats, fit_tasks, f0_rate, "rate", rows_task_idx, ym, kf, nf)
    s = dict(zip(test_tasks, knn_scores(e_fit_tasks, stats, e_test_tasks, k_r, f0_rate, "rate")))
    out["rate_kNN"] = [s[t] for t in test.unit]
    out["knn_k"] = k_m
    return out


def add_reference(e: pd.DataFrame) -> pd.DataFrame:
    """Family mixed share and pass rate among eligible groups of other tasks, same run, steps within 2."""
    e = e.copy()
    ref_m = np.full(len(e), np.nan)
    ref_r = np.full(len(e), np.nan)
    for (run, fam), x in e.groupby(["run", "family"]):
        st = x.step.to_numpy()
        tk = x.task_id.to_numpy()
        mx = x.mixed.to_numpy(float)
        pr = x.pass_rate.to_numpy(float)
        idx = x.index.to_numpy()
        for j in range(len(x)):
            sel = (np.abs(st - st[j]) <= 2) & (tk != tk[j])
            if sel.any():
                ref_m[e.index.get_loc(idx[j])] = mx[sel].mean()
                ref_r[e.index.get_loc(idx[j])] = pr[sel].mean()
    e["ref_mixed"] = ref_m
    e["ref_rate"] = ref_r
    return e


def run_split(e: pd.DataFrame, tasks: pd.DataFrame, emb: dict, split: str) -> pd.DataFrame:
    parts = []
    if split == "S1":
        for fold in range(5):
            for fam, x in e.groupby("family"):
                fit = x[x.fold != fold]
                test = x[x.fold == fold]
                if len(test) == 0:
                    continue
                sc = fit_predict_family(fit, test, tasks, emb, fam in L.SOLVER_FAMILIES)
                parts.append(test.join(sc).assign(split="S1"))
    else:
        fit_all = e[e.step <= 10]
        fit_tasks = set(fit_all.task_id)
        test_all = e[(e.step >= 21) & ~e.task_id.isin(fit_tasks)]
        for fam, test in test_all.groupby("family"):
            fit = fit_all[fit_all.family == fam]
            sc = fit_predict_family(fit, test, tasks, emb, fam in L.SOLVER_FAMILIES)
            parts.append(test.join(sc).assign(split="S2"))
    return pd.concat(parts)


# ---------------------------------------------------------------- metrics


def derived_mixed(rate, n):
    return 1 - rate**n - (1 - rate) ** n


def strata_boot(sc: pd.DataFrame):
    """Bootstrap over tasks inside strata (S1: family and fold; S2: family), and the strata of each family."""
    boot = L.make_boot(sc.stratum.to_numpy(), sc.task_id.to_numpy())
    fam_strata = {}
    for st in boot.rows:
        fam_strata.setdefault(st.split("|")[0], []).append(st)
    return boot, fam_strata


class StrataScores:
    """AUC, yield and calibration parts of one score column, per stratum, summed over any set of families."""

    def __init__(self, boot, fam_strata, score, target, tiebreak):
        self.fam_strata = fam_strata
        self.auc = {st: L.boot_auc_parts(boot, score, target, st) for st in boot.rows}
        self.yld = {st: L.boot_yield_parts(boot, score, target, tiebreak, st) for st in boot.rows}
        self.cal = {st: L.boot_calibration_parts(boot, score, target, st) for st in boot.rows}

    def _strata(self, families):
        return [st for f in families for st in self.fam_strata.get(f, [])]

    def auc_of(self, families) -> np.ndarray:
        sts = self._strata(families)
        return L.ratio(sum(self.auc[s][0] for s in sts), sum(self.auc[s][1] for s in sts))

    def yield_of(self, families) -> np.ndarray:
        sts = self._strata(families)
        return L.yield_value(*[sum(self.yld[s][i] for s in sts) for i in range(4)])

    def cal_of(self, families):
        sts = self._strata(families)
        return [sum(self.cal[s][i] for s in sts) for i in range(3)]


def metrics_for(sc: pd.DataFrame, split: str, ceil: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    boot, fam_strata = strata_boot(sc)
    y = sc.mixed.to_numpy(float)
    tb = np.array([L.stable_hash(t, seed=2) for t in sc.task_id], float)
    fams = sorted(fam_strata)
    five_entries = {k: [f for f in v if f in fam_strata] for k, v in L.FORECAST_FAMILIES.items()}
    five_flat = [f for fs in five_entries.values() for f in fs]
    rows = []
    rel_rows = []
    score_cols = [f"mixed_{m}" for m in MIXED_MODELS] + [f"derived_{m}" for m in RATE_MODELS]
    for col in score_cols:
        ss = StrataScores(boot, fam_strata, sc[col].to_numpy(float), y, tb)
        sets = [(f, [f]) for f in fams] + [("pooled", fams), ("pooled, five forecast families", five_flat)] + [
            (k, v) for k, v in five_entries.items() if len(v) > 1]
        for name, famlist in sets:
            if not famlist:
                continue
            sel = sc.family.isin(famlist)
            row = dict(split=split, model=col, family=name, groups=int(sel.sum()), tasks=int(sc[sel].task_id.nunique()),
                       base=y[sel.to_numpy()].mean(), auc=L.summarise(ss.auc_of(famlist)),
                       ece=L.summarise(L.ece_value(*ss.cal_of(famlist))))
            if not name.startswith("pooled"):
                row["yield_"] = L.summarise(ss.yield_of(famlist))
            rows.append(row)
            if name == "pooled":
                cnt, pred, obs = (v[0] for v in ss.cal_of(famlist))
                for b in range(len(cnt)):
                    if cnt[b] > 0:
                        rel_rows.append(dict(split=split, model=col, bin=f"{L.ECE_EDGES[b]:.1f}-{L.ECE_EDGES[b + 1]:.1f}",
                                             groups=int(cnt[b]), mean_pred=pred[b] / cnt[b], observed=obs[b] / cnt[b]))
        entries = [ss.yield_of(v) for v in five_entries.values() if v]
        if len(entries) == 5:
            rows.append(dict(split=split, model=col, family="mean yield of the five entries (P1-c)",
                             yield_=L.summarise(np.mean(np.stack(entries), axis=0))))
    t = pd.DataFrame(rows)
    t = t.merge(ceil, on=["split", "family"], how="left")
    return t, pd.DataFrame(rel_rows)


def tercile_table(sc: pd.DataFrame, tasks: pd.DataFrame, split: str) -> pd.DataFrame:
    tok = tasks.set_index("unit").tokens
    cuts = {}
    for fam, x in sc.groupby("family"):
        allt = tok.reindex(x.unit.unique()).to_numpy(float)
        cuts[fam] = np.quantile(allt, [1 / 3, 2 / 3])
    sc = sc.copy()
    sc["tokens"] = tok.reindex(sc.unit).to_numpy()
    sc["tercile"] = [int(np.searchsorted(cuts[f], v, side="right")) + 1 for f, v in zip(sc.family, sc.tokens)]
    rows = []
    for ter in (1, 2, 3):
        sub = sc[sc.tercile == ter]
        boot, fam_strata = strata_boot(sub)
        y = sub.mixed.to_numpy(float)
        tb = np.array([L.stable_hash(t, seed=2) for t in sub.task_id], float)
        fams = sorted(fam_strata)
        for col in ("derived_F1", "derived_F2-lin", "mixed_kNN"):
            ss = StrataScores(boot, fam_strata, sub[col].to_numpy(float), y, tb)
            for name, famlist in [(f, [f]) for f in fams] + [("pooled", fams)]:
                fsub = sub[sub.family.isin(famlist)]
                rows.append(dict(split=split, tercile=ter, model=col, family=name, groups=len(fsub),
                                 mixed_share=fsub.mixed.mean(), tokens_median=fsub.tokens.median(),
                                 auc=L.summarise(ss.auc_of(famlist)).fmt(3),
                                 yield_="" if name == "pooled" else L.summarise(ss.yield_of(famlist)).fmt(2)))
    return pd.DataFrame(rows)


def stratum_correlations(x: pd.DataFrame, pred: str, obs: str) -> tuple[float, float, int]:
    """Pearson and Spearman inside each stratum, averaged with the strata's group counts as weights."""
    vals = []
    for _, s in x.groupby("stratum"):
        if s[pred].nunique() < 2 or s[obs].nunique() < 2:
            continue
        vals.append((len(s), s[pred].corr(s[obs]), s[pred].corr(s[obs], method="spearman")))
    if not vals:
        return np.nan, np.nan, 0
    w = np.array([v[0] for v in vals], float)
    return float(np.dot(w, [v[1] for v in vals]) / w.sum()), float(np.dot(w, [v[2] for v in vals]) / w.sum()), int(w.sum())


def rate_correlations(sc: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for m in RATE_MODELS:
        per = []
        for fam, x in sc.groupby("family"):
            pe, sp, n = stratum_correlations(x, f"rate_{m}", "pass_rate")
            rows.append(dict(split=split, model=m, family=fam, groups=len(x), pearson=pe, spearman=sp))
            if n:
                per.append((n, pe, sp))
        if per:
            w = np.array([p[0] for p in per], float)
            rows.append(dict(split=split, model=m, family="pooled (group-weighted mean)", groups=int(w.sum()),
                             pearson=float(np.dot(w, [p[1] for p in per]) / w.sum()),
                             spearman=float(np.dot(w, [p[2] for p in per]) / w.sum())))
    return pd.DataFrame(rows)


def yard_rows(sub: pd.DataFrame, split: str, k: int, rate_col: str, mixed_col: str, label: str) -> list[dict]:
    if len(sub) == 0:
        return []
    boot, fam_strata = strata_boot(sub)
    tb = np.zeros(len(sub))
    ss = StrataScores(boot, fam_strata, sub[mixed_col].to_numpy(float), sub.rest_mixed.to_numpy(float), tb)
    fams = sorted(fam_strata)
    rows, per = [], []
    for fam in fams:
        x = sub[sub.family == fam]
        pe, sp, n = stratum_correlations(x, rate_col, "rest_rate")
        rows.append(dict(split=split, k=k, predictor=label, family=fam, groups=len(x),
                         auc_rest_mixed=L.summarise(ss.auc_of([fam])).fmt(3), pearson=pe, spearman=sp))
        if n:
            per.append((n, pe, sp))
    w = np.array([p[0] for p in per], float)
    rows.append(dict(split=split, k=k, predictor=label, family="pooled", groups=len(sub),
                     auc_rest_mixed=L.summarise(ss.auc_of(fams)).fmt(3),
                     pearson=float(np.dot(w, [p[1] for p in per]) / w.sum()) if len(w) else np.nan,
                     spearman=float(np.dot(w, [p[2] for p in per]) / w.sum()) if len(w) else np.nan))
    five = [f for f in L.FIVE_FAMILIES if f in fam_strata]
    rows.append(dict(split=split, k=k, predictor=label, family="pooled, five forecast families",
                     groups=int(sub.family.isin(five).sum()), auc_rest_mixed=L.summarise(ss.auc_of(five)).fmt(3)))
    return rows


def yardstick_compare(sc: pd.DataFrame, yard: pd.DataFrame, split: str) -> pd.DataFrame:
    """The k-attempt screen and the prompt predictors, scored on the same remaining-attempt targets."""
    y = yard if split == "S1" else yard[yard.in_s2_test]
    rows = []
    keys = ["run", "task_id", "step", "group_id"]
    cols = keys + ["stratum"] + [f"mixed_{m}" for m in MIXED_MODELS] + [f"rate_{m}" for m in RATE_MODELS] + [
        f"derived_{m}" for m in RATE_MODELS]
    for k in (1, 2, 3):
        yk = y[y.k == k].drop(columns=["family"]).merge(sc[cols + ["family"]], on=keys, how="inner")
        yk["rest_mixed"] = yk.rest_mixed.astype(float)
        rows += yard_rows(yk[yk[f"{split}_pred_rate"].notna()], split, k, f"{split}_pred_rate", f"{split}_pred_mixed",
                          f"{k} screening attempts")
        for m in ("F1", "F2-lin", "kNN", "step-aware"):
            mixed_col = f"derived_{m}" if m in ("F1", "F2-lin") else f"mixed_{m}"
            rows += yard_rows(yk, split, k, f"rate_{m}", mixed_col, f"prompt {m}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- row-level information recovered (DEFINITIONS.md section 9)

YIELD_SCORES = ("mixed_F0", "derived_F1", "derived_F2-lin", "mixed_F2-clu", "derived_F2-clu", "mixed_kNN",
                "derived_kNN", "mixed_F1", "mixed_F2-lin", "mixed_step-aware", "derived_step-aware")
SCREEN_RULES_SHOWN = ("R_2", "R_4", "R_8", "P_2", "P_4")


def within_pearson(boot, strata, f, x) -> np.ndarray:
    """Pearson pooled inside strata (within-stratum centred sums added over the strata), per bootstrap row."""
    sfx = sff = sxx = 0.0
    for st in strata:
        w = L.boot_sum(boot, np.ones_like(f), st)
        a = L.boot_sum(boot, f, st)
        b = L.boot_sum(boot, x, st)
        ww = np.where(w > 0, w, 1.0)
        sfx = sfx + L.boot_sum(boot, f * x, st) - a * b / ww
        sff = sff + L.boot_sum(boot, f * f, st) - a * a / ww
        sxx = sxx + L.boot_sum(boot, x * x, st) - b * b / ww
    sff = np.clip(sff, 0, None)
    r = L.ratio(sfx, np.sqrt(np.clip(sff * sxx, 0, None)))
    return np.where(sff <= 1e-12, 0.0, r)  # a score constant inside every stratum has no within-stratum signal


def stable_shares(tables_dir: str) -> dict:
    t = pd.read_csv(os.path.join(tables_dir, "cross_run_reliability.csv"))
    t = t[(t.set == "same cap") & (t.family != "pooled")]
    out = {}
    for fam, v in zip(t.family, t.pearson_pairs_stable_share):
        if isinstance(v, str) and v[0].isdigit():
            out[fam] = float(v.split()[0])
    return out


def r2_rows(sub, split, subset, fam_strata, boot, pred, obs, label, stable, n_rest=None):
    rows = []
    f = sub[pred].to_numpy(float)
    x = sub[obs].to_numpy(float)
    ratios, weights = [], []
    for fam in sorted(fam_strata):
        r = within_pearson(boot, fam_strata[fam], f, x)
        r2 = r**2
        sv = stable.get(fam)
        if sv is not None and n_rest is not None:
            nr = float(sub.loc[sub.family == fam, n_rest].mean())
            sv = sv / (sv + (1 - sv) * PLANNED_GROUP_SIZE / nr)  # binomial model: stable share for nr attempts
        ratio = r2 / sv if sv else np.full_like(r2, np.nan)
        n = int((sub.family == fam).sum())
        rows.append(dict(split=split, subset=subset, predictor=label, family=fam, groups=n,
                         pearson=L.summarise(r).fmt(3), r2=L.summarise(r2).fmt(3),
                         stable_share=np.nan if sv is None else round(sv, 3),
                         r2_over_stable_share=L.summarise(ratio).fmt(3)))
        if sv:
            ratios.append(ratio)
            weights.append(n)
    allst = [st for v in fam_strata.values() for st in v]
    r = within_pearson(boot, allst, f, x)
    pooled_ratio = (np.sum([w * v for w, v in zip(weights, ratios)], axis=0) / sum(weights)) if weights else np.nan
    rows.append(dict(split=split, subset=subset, predictor=label, family="pooled", groups=len(sub),
                     pearson=L.summarise(r).fmt(3), r2=L.summarise(r**2).fmt(3), stable_share=np.nan,
                     r2_over_stable_share=L.summarise(pooled_ratio).fmt(3) + " (group-weighted)"
                     if weights else "n/a"))
    return rows


def r2_table(sc: pd.DataFrame, yard: pd.DataFrame, split: str, stable: dict) -> pd.DataFrame:
    """r^2 of p-hat against the observed pass rate inside strata, and r^2 over the family's stable share (DEFINITIONS.md section 9)."""
    rows = []
    subsets = [("all test groups", sc)] + ([("step-1 groups", sc[sc.step == 1])] if split == "S1" else [])
    y = yard if split == "S1" else yard[yard.in_s2_test]
    keys = ["run", "task_id", "step", "group_id"]
    for subset, sub in subsets:
        sub = sub.reset_index(drop=True)
        boot, fam_strata = strata_boot(sub)
        for m in RATE_MODELS:
            rows += r2_rows(sub, split, subset, fam_strata, boot, f"rate_{m}", "pass_rate", m, stable)
        for k in (1, 2, 3):
            yk = y[y.k == k].drop(columns=["family"]).merge(sub[keys + ["stratum", "family"]], on=keys, how="inner")
            yk = yk[yk[f"{split}_pred_rate"].notna()].reset_index(drop=True)
            if len(yk) == 0:
                continue
            b2, fs2 = strata_boot(yk)
            rows += r2_rows(yk, split, subset, fs2, b2, f"{split}_pred_rate", "rest_rate",
                            f"{k} screening attempts (target: the other attempts)", stable, n_rest="rest_n")
    return pd.DataFrame(rows)


def screen_q(tables_dir: str) -> tuple[dict, pd.DataFrame]:
    t = pd.read_csv(os.path.join(tables_dir, "screen_yield_k_attempts.csv"))
    t = t[t.weighting == "task"]
    r8 = t[t.rule == "R_8"]
    q = {f: float(v.split()[0]) for f, v in zip(r8.family, r8.kept_share)}
    return q, t[t.rule.isin(SCREEN_RULES_SHOWN)]


def yield_at_q_table(sc: pd.DataFrame, split: str, q: dict, screens: pd.DataFrame) -> pd.DataFrame:
    """Keep the top q of test tasks by predicted P(mixed) inside each stratum, q = the 8-attempt screen's keep share."""
    rows = []
    subsets = [("all test groups", sc)] + ([("step-1 groups", sc[sc.step == 1])] if split == "S1" else [])
    for subset, sub in subsets:
        sub = sub.reset_index(drop=True)
        sub["w"] = 1.0 / sub.groupby(["stratum", "task_id"]).task_id.transform("size")  # each task weight 1
        boot, fam_strata = strata_boot(sub)
        y = sub.mixed.to_numpy(float)
        w = sub.w.to_numpy(float)
        tb = {t: L.stable_hash(t, seed=2) for t in sub.task_id.unique()}
        fams = sorted(fam_strata)
        for col in YIELD_SCORES:
            kept = np.zeros(len(sub), bool)
            for st, x in sub.groupby("stratum"):
                fam = st.split("|")[0]
                qf = q.get(fam, q["pooled"])
                ts = x.groupby("task_id")[col].mean()
                order = sorted(ts.index, key=lambda t: (-ts[t], tb[t]))
                n_keep = max(1, int(round(qf * len(order))))
                kept[x.index[x.task_id.isin(set(order[:n_keep]))]] = True
            kf = kept.astype(float)
            for name, famlist in [(f, [f]) for f in fams] + [("pooled", fams)]:
                sts = [s_ for f in famlist for s_ in fam_strata[f]]
                tot = sum(L.boot_sum(boot, w, s_) for s_ in sts)
                kk = sum(L.boot_sum(boot, w * kf, s_) for s_ in sts)
                mx = sum(L.boot_sum(boot, w * y, s_) for s_ in sts)
                km = sum(L.boot_sum(boot, w * kf * y, s_) for s_ in sts)
                rows.append(dict(split=split, subset=subset, predictor=col, family=name,
                                 q=q.get(name, q["pooled"]) if name != "pooled" else np.nan,
                                 tasks=int(sub[sub.family.isin(famlist)].task_id.nunique()),
                                 kept_share=L.summarise(L.ratio(kk, tot)).fmt(3),
                                 mixed_share_all=L.summarise(L.ratio(mx, tot)).fmt(3),
                                 mixed_share_if_kept=L.summarise(L.ratio(km, kk)).fmt(3),
                                 mixed_retained=L.summarise(L.ratio(km, mx)).fmt(3)))
    t = pd.DataFrame(rows)
    sc_rows = screens.rename(columns={"rule": "predictor"}).assign(split="cross-run screen at step 1", subset="")
    sc_rows["predictor"] = "screen " + sc_rows.predictor
    sc_rows = sc_rows[["split", "subset", "predictor", "family", "tasks", "kept_share", "mixed_share_all",
                       "mixed_share_if_kept", "mixed_retained"]]
    return pd.concat([t, sc_rows], ignore_index=True)


def fmt_table(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for c in ("auc", "yield_", "ece"):
        if c in t:
            t[c] = [v.fmt(3) if isinstance(v, L.Estimate) else "" for v in t[c]]
    return t


def main() -> None:
    groups_path, prompts_path, emb_path, yard_path, out, work = sys.argv[1:7]
    shuffle = "--shuffle" in sys.argv
    exclude = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--exclude=")]
    seeds = [int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--shuffle-seed=")]
    shuffle_seed = seeds[0] if seeds else L.SEED
    shuffle_tag = "_shuffled" if shuffle_seed == L.SEED else f"_shuffled_seed{shuffle_seed}"
    g = pd.read_parquet(groups_path)
    e = g[g.eligible].copy().reset_index(drop=True)
    if exclude:
        ex = pd.read_csv(exclude[0])
        n0 = len(e)
        e = e[e.family.isin(set(ex.family)) & ~e.task_id.isin(set(ex.task_id))].reset_index(drop=True)
        print(f"--exclude: kept {len(e)} of {n0} groups (families {sorted(set(ex.family))}, {ex.task_id.nunique()} "
              f"tasks excluded).")
    rp = pd.read_parquet(prompts_path, columns=["run", "task_id", "text_key", "tokens"])
    z = np.load(emb_path, allow_pickle=False)
    by_key = dict(zip(z["text_key"], z["emb"]))
    n_all, t_all = len(e), e.task_id.nunique()
    e = e.merge(rp, on=["run", "task_id"], how="left")
    e = e[e.text_key.notna() & e.text_key.isin(set(by_key))].reset_index(drop=True)
    e["unit"] = e.task_id + UNIT_SEP + e.text_key
    tasks = e[["unit", "task_id", "tokens", "subtype", "text_key"]].drop_duplicates("unit")
    emb = {u: by_key[k] for u, k in zip(tasks.unit, tasks.text_key)}
    units_per_task = tasks.groupby("task_id").size()
    print(f"Eligible groups {n_all} over {t_all} tasks; with a prompt of their own run and an embedding: {len(e)} "
          f"groups over {e.task_id.nunique()} tasks and {len(tasks)} prompt units (tasks with two or more units: "
          f"{int((units_per_task > 1).sum())}); left out: {n_all - len(e)} groups.\n")
    e = e.drop(columns=["tokens", "text_key"])
    e["fold"] = e.task_id.map(L.fold_of)
    if shuffle:
        # Permute each group's whole label (pass and fail counts, mixed, pass rate, state) inside its family.
        rng = np.random.default_rng(shuffle_seed)
        label_cols = ["n_pass", "n_fail", "n_pf", "mixed", "pass_rate", "state"]
        for fam, idx in e.groupby("family").groups.items():
            perm = rng.permutation(np.asarray(idx))
            e.loc[idx, label_cols] = e.loc[perm, label_cols].to_numpy()
        e["mixed"] = e.mixed.astype(bool)
        for c in ("n_pass", "n_fail", "n_pf"):
            e[c] = e[c].astype(np.int64)
        e["pass_rate"] = e.pass_rate.astype(float)
    e = add_reference(e)
    ceil = pd.read_csv(os.path.join(out, "oracle_ceiling.csv"))
    ceil["split"] = ceil.split.map({"S1 (all eligible groups)": "S1", "S2 test": "S2"})
    ceil = ceil[["split", "family", "oracle_auc"]]
    splits = ("S1",) if shuffle else ("S1", "S2")
    all_rows, rel = [], []
    for split in splits:
        sc = run_split(e, tasks, emb, split)
        sc["stratum"] = sc.family + "|" + sc.fold.astype(str) if split == "S1" else sc.family
        for m in RATE_MODELS:
            sc[f"derived_{m}"] = derived_mixed(sc[f"rate_{m}"].to_numpy(float), PLANNED_GROUP_SIZE)
        tag = shuffle_tag if shuffle else ("_noflag" if exclude else "")
        sc.to_parquet(os.path.join(work, f"scores_{split}{tag}.parquet"))
        t, r = metrics_for(sc, split, ceil)
        all_rows.append(t)
        rel.append(r)
        if shuffle:
            continue
        tercile_table(sc, tasks, split).to_csv(os.path.join(out, f"length_terciles_{split}{tag}.csv"), index=False)
        rate_correlations(sc, split).to_csv(os.path.join(out, f"pass_rate_correlations_{split}{tag}.csv"),
                                            index=False)
        cov = sc.drop_duplicates("unit").groupby("family").agg(test_units=("unit", "size"),
                                                                coverage=("covered", "mean"))
        cov.to_csv(os.path.join(out, f"coverage_{split}{tag}.csv"))
        yard = pd.read_parquet(yard_path)
        yardstick_compare(sc, yard, split).to_csv(os.path.join(out, f"yardstick_compare_{split}{tag}.csv"),
                                                  index=False)
        r2_table(sc, yard, split, stable_shares(out)).to_csv(os.path.join(out, f"pass_rate_r2_{split}{tag}.csv"),
                                                             index=False)
        q, screens = screen_q(out)
        yield_at_q_table(sc, split, q, screens).to_csv(os.path.join(out, f"yield_at_screen_share_{split}{tag}.csv"),
                                                        index=False)
    t = pd.concat(all_rows)
    tag = shuffle_tag if shuffle else ("_noflag" if exclude else "")
    fmt_table(t).to_csv(os.path.join(out, f"prompt_models{tag}.csv"), index=False)
    pd.concat(rel).to_csv(os.path.join(out, f"reliability_pooled{tag}.csv"), index=False)
    show = fmt_table(t[t.model.isin(["mixed_F0", "derived_F1", "derived_F2-lin", "mixed_F2-clu", "mixed_kNN",
                                     "derived_step-aware"])])
    print(show[show.family.str.startswith("pooled") | show.family.isin(L.FIVE_FAMILIES) |
               show.family.isin(list(L.FORECAST_FAMILIES)) | show.family.str.startswith("mean")].to_markdown(
        index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
