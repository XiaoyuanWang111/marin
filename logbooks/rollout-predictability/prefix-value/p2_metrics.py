"""Prefix value models, stage 4: every CSV table from the plan, the features and the score vectors.

Usage: python -I p2_metrics.py OUT_DIR TABLE_DIR [MODEL ...]
Writes CSV tables to TABLE_DIR (main.csv, variance.csv, rules.csv, answers.csv, a1_own.csv, a2_pooled.csv,
a3_ev.csv, a4_length.csv, a5_stated.csv, shuffled.csv, hiding.csv, selection.csv).
"""

import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2lib as L  # noqa: E402

N_BOOT = 2000
FORMS = ("pointwise", "pairwise", "selected")
STRATA = ("completed", "not_completed", "all")
BEST_CANDIDATES = ("K1", "K2", "K3")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), msg, flush=True)


class Boot:
    """Cached multinomial task weights per set of tasks."""

    def __init__(self):
        self.cache = {}

    def weights(self, task_codes: np.ndarray):
        uniq, idx = np.unique(task_codes, return_inverse=True)
        key = hash(uniq.tobytes())
        if key not in self.cache:
            rng = np.random.default_rng(0)
            w = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=N_BOOT).astype(np.float32)
            self.cache[key] = w
        return self.cache[key], idx

    def mean(self, v: np.ndarray, tasks: np.ndarray):
        if len(v) == 0:
            return np.nan, np.nan, np.nan
        w, idx = self.weights(tasks)
        s = np.bincount(idx, weights=v, minlength=w.shape[1])
        n = np.bincount(idx, minlength=w.shape[1]).astype(np.float64)
        b = (w @ s) / np.maximum(w @ n, 1e-12)
        return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    def r2(self, vres: np.ndarray, lres: np.ndarray, tasks: np.ndarray):
        if len(vres) == 0:
            return np.nan, np.nan, np.nan
        w, idx = self.weights(tasks)
        k = w.shape[1]
        sxy = np.bincount(idx, weights=vres * lres, minlength=k)
        sxx = np.bincount(idx, weights=vres * vres, minlength=k)
        syy = np.bincount(idx, weights=lres * lres, minlength=k)

        def f(a, b, c):
            r = a / np.sqrt(np.maximum(b * c, 1e-300))
            return np.where(r > 0, r * r, 0.0)

        bs = f(w @ sxy, w @ sxx, w @ syy)
        return float(f(sxy.sum(), sxx.sum(), syy.sum())), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def ratio(self, num: np.ndarray, den: np.ndarray, tasks: np.ndarray):
        """1 - sum(num) / sum(den) with a task bootstrap."""
        if len(num) == 0:
            return np.nan, np.nan, np.nan
        w, idx = self.weights(tasks)
        k = w.shape[1]
        a = np.bincount(idx, weights=num, minlength=k)
        b = np.bincount(idx, weights=den, minlength=k)
        bs = 1.0 - (w @ a) / np.maximum(w @ b, 1e-12)
        return float(1.0 - a.sum() / b.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def corr(self, x: np.ndarray, y: np.ndarray, tasks: np.ndarray):
        if len(x) < 3:
            return np.nan, np.nan, np.nan
        w, idx = self.weights(tasks)
        k = w.shape[1]
        sxy = np.bincount(idx, weights=x * y, minlength=k)
        sxx = np.bincount(idx, weights=x * x, minlength=k)
        syy = np.bincount(idx, weights=y * y, minlength=k)
        bs = (w @ sxy) / np.sqrt(np.maximum((w @ sxx) * (w @ syy), 1e-300))
        return (float(sxy.sum() / np.sqrt(max(sxx.sum() * syy.sum(), 1e-300))), float(np.percentile(bs, 2.5)),
                float(np.percentile(bs, 97.5)))


def fam_sets(families) -> list[tuple[str, list[str]]]:
    fams = sorted(set(families))
    out = [(f, [f]) for f in fams]
    out.append(("POOLED all", fams))
    out.append(("POOLED single-answer", [f for f in fams if f in L.SINGLE_ANSWER]))
    out.append(("POOLED agentic", [f for f in fams if f not in L.SINGLE_ANSWER]))
    return out


class Scores:
    """Out-of-fold (outer) and time-split score vectors per model and form, and the nested best."""

    def __init__(self, out_dir: str, models, cuts: pd.DataFrame):
        self.n = len(cuts)
        self.dom = cuts.domain.values
        self.fold = cuts.fold.values
        self.raw, self.sel = {}, {}
        for m in models:
            for p in sorted(glob.glob(os.path.join(out_dir, "scores", f"{m}__*.npz"))):
                if p.endswith("_weights.npz"):
                    continue
                d = np.load(p)
                self.raw.setdefault(m, {}).update({tuple(k.split("|")): d[k] for k in d.files})
                with open(p.replace(".npz", "_selection.json")) as f:
                    self.sel.setdefault(m, {}).update(json.load(f))

    def models(self):
        return list(self.raw)

    def vec(self, model: str, form: str, split: str, labels: str = "real") -> np.ndarray:
        """split 'outer' (out of fold) or 'time'."""
        v = np.full(self.n, np.nan, np.float64)
        for dom in ("single", "agentic"):
            splits = [f"o{k}" for k in range(5)] if split == "outer" else ["time"]
            for s in splits:
                sel = self.sel[model].get(f"{dom}|{s}")
                if sel is None:
                    continue
                fm = sel["selected"] if form == "selected" else form
                key = (dom, s, labels, fm)
                if key not in self.raw[model]:
                    continue
                mask = self.dom == dom
                if split == "outer":
                    mask &= self.fold == int(s[1])
                v[mask] = self.raw[model][key][mask]
        return v

    def in_sample(self, model: str, form: str, dom: str, s: str) -> np.ndarray:
        sel = self.sel[model][f"{dom}|{s}"]
        fm = sel["selected"] if form == "selected" else form
        return self.raw[model][(dom, s, "real", fm)].astype(np.float64)

    def best_choice(self, dom: str, s: str, k3_full: dict) -> str | None:
        cands = [m for m in BEST_CANDIDATES if m in self.sel and f"{dom}|{s}" in self.sel[m]
                 and (m != "K3" or k3_full.get(dom, False))]
        if not cands:
            return None
        return max(cands, key=lambda m: self.sel[m][f"{dom}|{s}"]["selected_inner_acc"])

    def best_vec(self, split: str, k3_full: dict) -> tuple[np.ndarray, dict]:
        v = np.full(self.n, np.nan, np.float64)
        chosen = {}
        for dom in ("single", "agentic"):
            for s in ([f"o{k}" for k in range(5)] if split == "outer" else ["time"]):
                m = self.best_choice(dom, s, k3_full)
                if m is None:
                    continue
                chosen[f"{dom}|{s}"] = m
                fm = self.sel[m][f"{dom}|{s}"]["selected"]
                mask = self.dom == dom
                if split == "outer":
                    mask &= self.fold == int(s[1])
                v[mask] = self.raw[m][(dom, s, "real", fm)][mask]
        return v, chosen


def test_mask_pairs(pairs: pd.DataFrame, split: str, early_tasks: set) -> np.ndarray:
    if split == "outer":
        return np.ones(len(pairs), bool)
    return ((pairs.policy_step > 20) & ~pairs.task_id.isin(early_tasks)).values


def main() -> None:
    out_dir, table_dir = sys.argv[1], sys.argv[2]
    models = sys.argv[3:] or ["K1", "K1text", "K2", "K3"]
    os.makedirs(table_dir, exist_ok=True)
    cuts = pd.read_parquet(os.path.join(out_dir, "cuts.parquet"))
    pairs = pd.read_parquet(os.path.join(out_dir, "pairs.parquet"))
    gc = pd.read_parquet(os.path.join(out_dir, "group_cuts.parquet"))
    own = pd.read_parquet(os.path.join(out_dir, "own_cuts.parquet"))
    pw = pd.read_parquet(os.path.join(out_dir, "pointwise.parquet"))
    spairs = pd.read_parquet(os.path.join(out_dir, "shuffled_pairs.parquet"))
    roll = pd.read_parquet(os.path.join(out_dir, "rollouts.parquet"))
    sc = Scores(out_dir, models, cuts)
    boot = Boot()
    early_tasks = set(roll[roll.policy_step <= 10].task_id)
    task_code = {t: i for i, t in enumerate(sorted(roll.task_id.unique()))}
    pairs["tc"] = pairs.task_id.map(task_code).values
    gc["tc"] = gc.task_id.map(task_code).values
    own["tc"] = own.task_id.map(task_code).values
    pw["tc"] = pw.task_id.map(task_code).values
    spairs["tc"] = spairs.task_id.map(task_code).values
    pairs["matched"] = (np.abs(pairs.n_pass - pairs.n_fail) < 0.2 * np.maximum(pairs.n_pass, pairs.n_fail)).values
    short = np.where(pairs.n_pass < pairs.n_fail, 1.0, np.where(pairs.n_pass == pairs.n_fail, 0.5, 0.0))
    pairs["short_rule"] = short
    # K3 coverage: full if every pair of the domain has K3 values at every f
    k3_full = {}
    if "K3" in sc.raw:
        k3v = sc.vec("K3", "selected", "outer")
        for dom in ("single", "agentic"):
            p = pairs[pairs.domain == dom]
            ok = True
            for f in L.FRACTIONS:
                key = f"{f:g}"
                q = p[p[f"L_{key}"] > 0]
                ok &= bool(np.isfinite(k3v[q[f"cp_{key}"].values]).all() and np.isfinite(k3v[q[f"cf_{key}"].values]).all())
            k3_full[dom] = ok
    log(f"models {sc.models()}, K3 full coverage {k3_full}")
    kp = os.path.join(out_dir, "k3_agentic_tasks.parquet")
    k3_tasks = set()
    if os.path.exists(kp) and "K3" in sc.raw and any(k[0] == "agentic" for k in sc.raw["K3"]):
        k3_tasks = set(pd.read_parquet(kp).task_id)
    # ------------------------------------------------ main and variance tables
    main_rows, var_rows, rule_rows = [], [], []
    chosen_best = {}
    for split in ("outer", "time"):
        vecs = {}
        for m in sc.models():
            for form in FORMS:
                vecs[(m, form)] = sc.vec(m, form, split)
        bv, ch = sc.best_vec(split, k3_full)
        vecs[("best", "selected")] = bv
        chosen_best[split] = ch
        tm = test_mask_pairs(pairs, split, early_tasks)
        gmask = np.ones(len(gc), bool) if split == "outer" else ((gc.policy_step > 20) & ~gc.task_id.isin(early_tasks)).values
        sets = fam_sets(pairs.family)
        if k3_tasks:
            sets.append(("POOLED agentic K3-sample", sets[-1][1]))
        for fam_name, fams in sets:
            for stratum in STRATA:
                base = tm & pairs.family.isin(fams).values
                if stratum != "all":
                    base &= (pairs.stratum == stratum).values
                gbase = gmask & gc.family.isin(fams).values & (gc.stratum == stratum).values
                if fam_name.endswith("K3-sample"):
                    base &= pairs.task_id.isin(k3_tasks).values
                    gbase &= gc.task_id.isin(k3_tasks).values
                for f in L.FRACTIONS:
                    key = f"{f:g}"
                    sub = pairs[base & (pairs[f"L_{key}"] > 0).values]
                    if len(sub):
                        acc_s = boot.mean(sub.short_rule.values, sub.tc.values)
                        rule_rows.append(dict(split=split, family=fam_name, stratum=stratum, f=f, n_pairs=len(sub),
                                              n_tasks=sub.task_id.nunique(), shorter_passes=acc_s[0],
                                              shorter_lo=acc_s[1], shorter_hi=acc_s[2], longer_passes=1 - acc_s[0],
                                              n_matched=int(sub.matched.sum()),
                                              lowered_share=float(sub[f"low_{key}"].mean())))
                    gsub = gc[gbase & (gc.f == f).values]
                    for (m, form), v in vecs.items():
                        if len(sub) == 0:
                            continue
                        a, b = v[sub[f"cp_{key}"].values], v[sub[f"cf_{key}"].values]
                        ok = np.isfinite(a) & np.isfinite(b)
                        if ok.sum() == 0:
                            continue
                        corr = L.pair_correct(a[ok], b[ok])
                        tcs = sub.tc.values[ok]
                        acc = boot.mean(corr, tcs)
                        mt = sub.matched.values[ok]
                        accm = boot.mean(corr[mt], tcs[mt])
                        accs = sub.short_rule.values[ok].mean()
                        main_rows.append(dict(split=split, family=fam_name, stratum=stratum, f=f, model=m, form=form,
                                              n_pairs=int(ok.sum()), n_tasks=len(np.unique(tcs)), acc=acc[0],
                                              acc_lo=acc[1], acc_hi=acc[2], above_chance=acc[1] > 0.5,
                                              n_matched=int(mt.sum()), acc_matched=accm[0], acc_matched_lo=accm[1],
                                              acc_matched_hi=accm[2], shorter_rule_same_pairs=accs,
                                              longer_rule_same_pairs=1 - accs))
                        if len(gsub):
                            gv = v[gsub.cut_id.values]
                            okg = np.isfinite(gv)
                            g2 = gsub[okg]
                            if len(g2) and g2.groupby("group_id").y.nunique().max() > 1:
                                vres = L.group_demean(gv[okg], g2.group_id.values)
                                lres = L.group_demean(g2.y.values.astype(float), g2.group_id.values)
                                r2 = boot.r2(vres, lres, g2.tc.values)
                                var_rows.append(dict(split=split, family=fam_name, stratum=stratum, f=f, model=m,
                                                     form=form, n_attempts=len(g2), n_groups=g2.group_id.nunique(),
                                                     r2=r2[0], r2_lo=r2[1], r2_hi=r2[2]))
        log(f"main and variance tables: {split} done")
    pd.DataFrame(main_rows).to_csv(os.path.join(table_dir, "main.csv"), index=False)
    pd.DataFrame(var_rows).to_csv(os.path.join(table_dir, "variance.csv"), index=False)
    pd.DataFrame(rule_rows).to_csv(os.path.join(table_dir, "rules.csv"), index=False)
    with open(os.path.join(table_dir, "best_choice.json"), "w") as fh:
        json.dump(dict(chosen=chosen_best, k3_full=k3_full), fh, indent=1)
    # selection summary
    srows = []
    for m, sel in sc.sel.items():
        for k, s in sel.items():
            dom, split = k.split("|")
            srows.append(dict(model=m, domain=dom, split=split, selected=s["selected"],
                              best_c_pointwise=s["best_c"]["pointwise"], best_c_pairwise=s["best_c"]["pairwise"],
                              selected_inner_acc=s["selected_inner_acc"], n_pointwise=s["n_pointwise"],
                              n_pairs=s["n_pairs"], **{f"inner|{a}": b for a, b in s["inner"].items()}))
    pd.DataFrame(srows).to_csv(os.path.join(table_dir, "selection.csv"), index=False)
    # ------------------------------------------------ shuffled-label control
    rows = []
    shuf_models = [(m, form) for m in sc.models() for form in FORMS]
    for m, form in shuf_models:
        v = sc.vec(m, form, "outer", "shuffled")
        for fam_name, fams in [x for x in fam_sets(spairs.family) if x[0].startswith("POOLED")]:
            for f in (0.5, 0.9):
                key = f"{f:g}"
                sub = spairs[spairs.family.isin(fams) & (spairs[f"L_{key}"] > 0)]
                a, b = v[sub[f"cp_{key}"].values], v[sub[f"cf_{key}"].values]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() == 0:
                    continue
                acc = boot.mean(L.pair_correct(a[ok], b[ok]), sub.tc.values[ok])
                rows.append(dict(model=m, form=form, family=fam_name, f=f, n_pairs=int(ok.sum()), acc=acc[0],
                                 acc_lo=acc[1], acc_hi=acc[2], contains_half=acc[1] <= 0.5 <= acc[2]))
    pd.DataFrame(rows).to_csv(os.path.join(table_dir, "shuffled.csv"), index=False)
    log("shuffled control done")
    # ------------------------------------------------ answer-hiding counts
    rows = []
    for fam in sorted(pairs.family.unique()):
        p = pairs[pairs.family == fam]
        for f in L.FRACTIONS:
            key = f"{f:g}"
            raw_ok = (np.floor(f * np.minimum(p.n_pass, p.n_fail)) >= L.MIN_L)
            rows.append(dict(family=fam, f=f, pairs=len(p), lowered=int(p[f"low_{key}"].sum()),
                             used=int((p[f"L_{key}"] > 0).sum()),
                             dropped_by_hiding=int((raw_ok & (p[f"L_{key}"] < 0)).sum()),
                             dropped_by_min_length=int((~raw_ok).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(table_dir, "hiding.csv"), index=False)
    # ------------------------------------------------ outer-split extras (A1 to A5, answers)
    vecs = {(m, "selected"): sc.vec(m, "selected", "outer") for m in sc.models()}
    vecs[("best", "selected")] = sc.best_vec("outer", k3_full)[0]
    extras(out_dir, table_dir, sc, vecs, pairs, gc, own, pw, roll, boot, k3_full)


def extras(out_dir, table_dir, sc, vecs, pairs, gc, own, pw, roll, boot, k3_full) -> None:
    # A1: own-length protocol
    rows = []
    for (m, form), v in vecs.items():
        for fam_name, fams in fam_sets(own.family):
            for g in sorted(own.g.unique()):
                sub = own[own.family.isin(fams) & (own.g == g)]
                vals = v[sub.cut_id.values]
                sub = sub.assign(v=vals)[np.isfinite(vals)]
                if sub.empty:
                    continue
                per = []
                for gid, x in sub.groupby("group_id"):
                    if x.y.nunique() < 2:
                        continue
                    yv = x.y.values
                    vv = x.v.values
                    hi = vv == vv.max()
                    lo = vv == vv.min()
                    per.append((x.tc.iloc[0], L.auc(vv, yv), yv[hi].mean(), yv[lo].mean(), yv.mean()))
                if not per:
                    continue
                per = np.array(per, dtype=np.float64)
                tcs = per[:, 0]
                a = boot.mean(per[:, 1], tcs)
                bg = boot.mean(per[:, 2], tcs)
                wg = boot.mean(per[:, 3], tcs)
                rows.append(dict(model=m, form=form, family=fam_name, g=g, n_groups=len(per), auc=a[0], auc_lo=a[1],
                                 auc_hi=a[2], best_of_group=bg[0], best_lo=bg[1], best_hi=bg[2], worst_of_group=wg[0],
                                 worst_lo=wg[1], worst_hi=wg[2], random_baseline=float(per[:, 4].mean())))
    pd.DataFrame(rows).to_csv(os.path.join(table_dir, "a1_own.csv"), index=False)
    log("A1 done")
    # A2: pooled AUC at pointwise cuts of test tasks, by drawn f
    rows = []
    roll_g = roll.groupby("group_id").agg(gp=("y", "sum"), gn=("y", "size"))
    p2 = pw.join(roll_g, on="group_id")
    loo = np.where(p2.gn > 1, (p2.gp - p2.y) / np.maximum(p2.gn - 1, 1), np.nan)
    # family base rate on the training tasks of each outer fold
    fam_rate = np.full(len(p2), np.nan)
    for k in range(5):
        tr = roll[roll.fold != k].groupby("family").y.mean()
        sel = (p2.fold == k).values
        fam_rate[sel] = p2.family[sel].map(tr).values
    loo = np.where(np.isnan(loo), fam_rate, loo)
    p2 = p2.assign(loo=loo, fam_rate=fam_rate)
    for (m, form), v in vecs.items():
        vv = v[p2.cut_id.values]
        for fam_name, fams in fam_sets(p2.family):
            for f in L.FRACTIONS:
                sel = p2.family.isin(fams).values & (p2.f == f).values & np.isfinite(vv)
                if sel.sum() < 10:
                    continue
                y = p2.y.values[sel]
                rows.append(dict(model=m, form=form, family=fam_name, f=f, n_rollouts=int(sel.sum()),
                                 pooled_auc=L.auc(vv[sel], y), auc_loo_group_rate=L.auc(p2.loo.values[sel], y),
                                 auc_family_rate=L.auc(p2.fam_rate.values[sel], y)))
    a2 = pd.DataFrame(rows)
    a2.to_csv(os.path.join(table_dir, "a2_pooled.csv"), index=False)
    log("A2 done")
    # A3: explained variance in JustRL II's form, leave-one-out reference
    rows = []
    gall = gc[gc.stratum == "all"]
    for m in sc.models() + ["best"]:
        for f in L.FRACTIONS:
            gf = gall[gall.f == f]
            parts = []
            for k in range(5):
                for dom in ("single", "agentic"):
                    if m == "best":
                        mm = sc.best_choice(dom, f"o{k}", k3_full)
                        if mm is None:
                            continue
                    else:
                        mm = m
                    if f"{dom}|o{k}" not in sc.sel.get(mm, {}):
                        continue
                    s_in = sc.in_sample(mm, "selected", dom, f"o{k}")
                    x = gf[gf.domain == dom].assign(v=s_in[gf[gf.domain == dom].cut_id.values])
                    x = x[np.isfinite(x.v)]
                    if x.empty:
                        continue
                    g = x.groupby("group_id")
                    n = g.y.transform("size").values
                    keep = n > 1
                    x = x[keep]
                    n = n[keep]
                    g = x.groupby("group_id")
                    ref = (g.y.transform("sum").values - x.y.values) / (n - 1)
                    d = x.v.values - (g.v.transform("sum").values - x.v.values) / (n - 1)
                    tr = (x.fold != k).values
                    te = ~tr
                    b = float(np.sum(d[tr] * (x.y.values[tr] - ref[tr])) / max(np.sum(d[tr] ** 2), 1e-12))
                    vhat = np.clip(ref + b * d, 0, 1)
                    parts.append(pd.DataFrame(dict(family=x.family.values[te], tc=x.tc.values[te], y=x.y.values[te],
                                                   ref=ref[te], vhat=vhat[te], b=b)))
            if not parts:
                continue
            allp = pd.concat(parts)
            for fam_name, fams in fam_sets(allp.family):
                q = allp[allp.family.isin(fams)]
                if q.empty:
                    continue
                y = q.y.values.astype(float)
                num = (y - q.vhat.values) ** 2
                den = (y - q.ref.values) ** 2
                ev_rel = boot.ratio(num, den, q.tc.values)
                var = ((y - y.mean()) ** 2).sum()
                rows.append(dict(model=m, family=fam_name, f=f, n_attempts=len(q), ev_rel_loo=ev_rel[0],
                                 ev_rel_lo=ev_rel[1], ev_rel_hi=ev_rel[2], ev_value_vs_var=1 - num.sum() / var,
                                 ev_loo_ref_vs_var=1 - den.sum() / var, mean_slope_b=float(q.b.mean())))
    pd.DataFrame(rows).to_csv(os.path.join(table_dir, "a3_ev.csv"), index=False)
    log("A3 done")
    # A4: value against total length inside (group, label) cells, f = 0.5
    rows = []
    g5 = gall[gall.f == 0.5]
    for (m, form), v in vecs.items():
        x = g5.assign(v=v[g5.cut_id.values], ln=np.log(g5.n.values.astype(float)))
        x = x[np.isfinite(x.v)]
        cell = x.group_id + "|" + x.y.astype(str)
        sizes = cell.map(cell.value_counts())
        x = x[(sizes >= 2).values]
        cell = cell[(sizes >= 2).values]
        if x.empty:
            continue
        x = x.assign(vr=L.group_demean(x.v.values, cell.values), lr=L.group_demean(x.ln.values, cell.values))
        for fam_name, fams in fam_sets(x.family):
            q = x[x.family.isin(fams)]
            c = boot.corr(q.vr.values, q.lr.values, q.tc.values)
            rows.append(dict(model=m, form=form, family=fam_name, n_attempts=len(q), corr_value_log_length=c[0],
                             lo=c[1], hi=c[2]))
    pd.DataFrame(rows).to_csv(os.path.join(table_dir, "a4_length.csv"), index=False)
    log("A4 done")
    # A5 and the answer side table (single-answer families)
    states = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "feat", "*.npz"))):
        d = np.load(f)
        states.update(zip(d["cut_id"].tolist(), d["states"].tolist()))
    st = np.zeros(len(sc.dom), bool)
    for k, val in states.items():
        st[k] = val
    ans = [pd.read_parquet(f) for f in glob.glob(os.path.join(out_dir, "feat", "*.answers.parquet"))]
    ans = pd.concat(ans).drop_duplicates("rollout_id").set_index("rollout_id") if ans else pd.DataFrame()
    rows5, rowsa = [], []
    single = pairs[pairs.domain == "single"]
    for (m, form), v in vecs.items():
        for fam in sorted(single.family.unique()):
            p = single[single.family == fam]
            for f in L.FRACTIONS:
                key = f"{f:g}"
                q = p[p[f"L_{key}"] > 0]
                if q.empty:
                    continue
                flag = st[q[f"cp_{key}"].values] | st[q[f"cf_{key}"].values]
                a, b = v[q[f"cp_{key}"].values], v[q[f"cf_{key}"].values]
                ok = np.isfinite(a) & np.isfinite(b)
                keep = ok & ~flag
                acc = boot.mean(L.pair_correct(a[keep], b[keep]), q.tc.values[keep]) if keep.any() else (np.nan,) * 3
                rows5.append(dict(model=m, form=form, family=fam, f=f, n_pairs=len(q), share_flagged=float(flag.mean()),
                                  n_unflagged=int(keep.sum()), acc_unflagged=acc[0], lo=acc[1], hi=acc[2]))
                if ans.empty:
                    continue
                for stratum in ("completed", "all"):
                    qq = q if stratum == "all" else q[q.stratum == "completed"]
                    na = ans.reindex(qq.rid_pass).norm.values
                    nb = ans.reindex(qq.rid_fail).norm.values
                    both = pd.notna(na) & pd.notna(nb)
                    same = both & (na == nb)
                    diff = both & ~same
                    aa, bb = v[qq[f"cp_{key}"].values], v[qq[f"cf_{key}"].values]
                    ok2 = diff & np.isfinite(aa) & np.isfinite(bb)
                    acc2 = boot.mean(L.pair_correct(aa[ok2], bb[ok2]), qq.tc.values[ok2]) if ok2.any() else (np.nan,) * 3
                    rowsa.append(dict(model=m, form=form, family=fam, stratum=stratum, f=f, n_pairs=len(qq),
                                      both_extracted=int(both.sum()), share_same_answer=float(same.sum() / max(both.sum(), 1)),
                                      n_diff=int(ok2.sum()), acc_diff_answers=acc2[0], lo=acc2[1], hi=acc2[2]))
    pd.DataFrame(rows5).to_csv(os.path.join(table_dir, "a5_stated.csv"), index=False)
    pd.DataFrame(rowsa).to_csv(os.path.join(table_dir, "answers.csv"), index=False)
    if not ans.empty:
        r = roll[roll.domain == "single"].set_index("rollout_id")
        e = ans.reindex(r.index)
        ext = pd.DataFrame(dict(family=r.family, extracted=e.answer.notna().values, label=r.label))
        ext.groupby(["family", "label"]).extracted.agg(["size", "mean"]).rename(
            columns={"size": "rollouts", "mean": "share_extracted"}).to_csv(os.path.join(table_dir, "answer_extraction.csv"))
    log("A5 and answers done")


if __name__ == "__main__":
    main()
