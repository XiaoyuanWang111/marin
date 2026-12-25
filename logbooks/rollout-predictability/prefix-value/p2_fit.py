"""Prefix value models, stage 3: fit K1, K1-text, K2 and K3 in both training forms, select by inner folds, score every cut.

Usage: python -I p2_fit.py OUT_DIR DOMAIN MODEL [MODEL ...]     (DOMAIN single or agentic; MODEL K1, K1text, K2, K3)
Writes OUT_DIR/scores/<model>__<domain>.npz with one score vector per (domain, split, labels, form) over all cut
ids, and OUT_DIR/scores/<model>__<domain>_selection.json with every inner-fold accuracy and the chosen C and form.
Splits: o0..o4 (outer folds by task) and time (fit steps 1-10). Labels: real, and shuffled for the control (which
reuses the real run's chosen C and form of the same domain and split, refitted on the shuffled labels).
"""

import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2lib as L  # noqa: E402

CS = (0.03, 0.3, 3.0)
FORMS = ("pointwise", "pairwise")
SPLITS = ("o0", "o1", "o2", "o3", "o4", "time")
N_INNER = 3
CLIP = 5.0
# sklearn 1.10 deprecates liblinear (kept: it is the sparse solver these fits were planned with)
warnings.filterwarnings("ignore", message="The solver 'liblinear' was deprecated")
K1_TEXT_DIM = len(L.K1_TEXT_NAMES)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), msg, flush=True)


# ---------------------------------------------------------------- features


class Dense:
    """Dense features by cut id (K1, K1-text, K3), standardised on the training rows of each fit."""

    sparse = False

    def __init__(self, x: np.ndarray, row_of: np.ndarray):
        self.x = x
        self.row_of = row_of  # cut id -> row, -1 when missing

    def has(self, cut_ids: np.ndarray) -> np.ndarray:
        return self.row_of[cut_ids] >= 0

    def rows(self, cut_ids: np.ndarray) -> np.ndarray:
        return self.x[self.row_of[cut_ids]].astype(np.float64)

    def scaler(self, cut_ids: np.ndarray):
        z = self.rows(cut_ids)
        mu = z.mean(0)
        sd = z.std(0)
        sd[sd < 1e-9] = 1.0
        return mu, sd

    def z(self, cut_ids: np.ndarray, sc) -> np.ndarray:
        mu, sd = sc
        return np.clip((self.rows(cut_ids) - mu) / sd, -CLIP, CLIP)


class Sparse:
    """K2 rows held in memory for the training cuts; scoring of all cuts streams the part files."""

    sparse = True

    def __init__(self, out_dir: str, need: np.ndarray, n_cuts: int):
        self.out_dir = out_dir
        mats, ids = [], []
        need_mask = np.zeros(n_cuts, bool)
        need_mask[need] = True
        for f in sorted(glob.glob(os.path.join(out_dir, "feat", "*.npz"))):
            d = np.load(f)
            cid = d["cut_id"]
            sel = np.flatnonzero(need_mask[cid])
            if len(sel) == 0:
                continue
            m = sp.csr_matrix((d["k2_data"], d["k2_indices"], d["k2_indptr"]), shape=tuple(d["k2_shape"]))
            mats.append(m[sel])
            ids.append(cid[sel])
        self.m = sp.vstack(mats, format="csr")
        self.row_of = np.full(n_cuts, -1, np.int64)
        self.row_of[np.concatenate(ids)] = np.arange(self.m.shape[0])
        log(f"K2 training rows in memory: {self.m.shape}, nnz {self.m.nnz}")

    def has(self, cut_ids: np.ndarray) -> np.ndarray:
        return self.row_of[cut_ids] >= 0

    def scaler(self, cut_ids: np.ndarray):
        return None

    def z(self, cut_ids: np.ndarray, sc) -> sp.csr_matrix:
        return self.m[self.row_of[cut_ids]]


def load_dense(out_dir: str, n_cuts: int, which: str) -> Dense:
    xs, ids = [], []
    if which in ("K1", "K1text"):
        for f in sorted(glob.glob(os.path.join(out_dir, "feat", "*.npz"))):
            d = np.load(f)
            xs.append(d["k1"] if which == "K1" else d["k1"][:, :K1_TEXT_DIM])
            ids.append(d["cut_id"])
    else:
        for f in sorted(glob.glob(os.path.join(out_dir, "k3", "*.npz"))):
            if f.endswith(".tmp.npz"):  # a file still being written by an embedding worker
                continue
            d = np.load(f)
            xs.append(d["emb"])
            ids.append(d["cut_id"])
    x = np.concatenate(xs)
    row_of = np.full(n_cuts, -1, np.int64)
    row_of[np.concatenate(ids)] = np.arange(len(x))
    return Dense(x, row_of)


# ---------------------------------------------------------------- training sets


def covariates(pw: pd.DataFrame, families: list[str]) -> np.ndarray:
    oh = np.stack([(pw.family.values == f).astype(np.float64) for f in families], axis=1)
    return np.column_stack([oh, pw.g_logit.values, np.log(pw.L.values)])


def fit_lr(x, y, c: float, intercept: bool) -> np.ndarray:
    solver = "liblinear" if sp.issparse(x) else "lbfgs"
    lr = LogisticRegression(alpha=1.0 / c, solver=solver, fit_intercept=intercept, max_iter=1000)
    lr.fit(x, y)
    return lr.coef_.ravel()


def fit_form(feat, form: str, c: float, pw: pd.DataFrame, pr: pd.DataFrame, families: list[str], sc,
             rng_seed: int) -> np.ndarray:
    """Weights on the features (covariates dropped) for one form and C."""
    if form == "pointwise":
        z = feat.z(pw.cut_id.values, sc)
        cov = covariates(pw, families)
        x = sp.hstack([z, sp.csr_matrix(cov)], format="csr") if feat.sparse else np.column_stack([z, cov])
        w = fit_lr(x, pw.y.values, c, True)
        return w[: z.shape[1]]
    zp = feat.z(pr.cp.values, sc)
    zf = feat.z(pr.cf.values, sc)
    sign = np.where(np.random.default_rng(rng_seed).random(len(pr)) < 0.5, 1.0, -1.0)
    d = zp - zf
    x = sp.diags(sign) @ d if feat.sparse else d * sign[:, None]
    return fit_lr(x, (sign > 0).astype(int), c, False)


def score(feat, cut_ids: np.ndarray, w: np.ndarray, sc) -> np.ndarray:
    z = feat.z(cut_ids, sc)
    return np.asarray(z @ w).ravel()


def pair_accuracy(feat, pr: pd.DataFrame, w: np.ndarray, sc) -> float:
    sp_ = score(feat, pr.cp.values, w, sc)
    sf = score(feat, pr.cf.values, w, sc)
    return float(L.pair_correct(sp_, sf).mean())


def train_sets(pw_all: pd.DataFrame, pairs_all: pd.DataFrame, domain: str, split: str, ylab: str):
    pw = pw_all[pw_all.domain == domain]
    pr = pairs_all[(pairs_all.domain == domain) & (pairs_all.train_f > 0)]
    if split == "time":
        pw = pw[pw.policy_step <= 10]
        pr = pr[pr.policy_step <= 10]
    else:
        k = int(split[1])
        pw = pw[pw.fold != k]
        pr = pr[pr.fold != k]
    pw = pw.assign(y=pw[ylab].values)
    return pw, pr


def train_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per pair at its drawn f: cut ids of the passing and failing attempt."""
    cp = np.full(len(pairs), -1, np.int64)
    cf = np.full(len(pairs), -1, np.int64)
    for f in sorted(pairs.train_f.unique()):
        if f <= 0:
            continue
        sel = (pairs.train_f == f).values
        key = f"{f:g}"
        cp[sel] = pairs[f"cp_{key}"].values[sel]
        cf[sel] = pairs[f"cf_{key}"].values[sel]
    return pairs.assign(cp=cp, cf=cf)


def inner_folds(tasks: np.ndarray, seed: int) -> dict:
    t = np.array(sorted(set(tasks)))
    t = t[np.random.default_rng(seed).permutation(len(t))]
    return {x: i % N_INNER for i, x in enumerate(t)}


# ---------------------------------------------------------------- driver


def run_model(out_dir: str, name: str, domains: tuple[str, ...]) -> None:
    cuts = pd.read_parquet(os.path.join(out_dir, "cuts.parquet"))
    n_cuts = len(cuts)
    pw_all = pd.read_parquet(os.path.join(out_dir, "pointwise.parquet"))
    shuf = pd.read_parquet(os.path.join(out_dir, "shuffled_labels.parquet")).set_index("rollout_id").y_shuf
    pw_all["y_real"] = pw_all.y.values
    pw_all["y_shuf"] = pw_all.rollout_id.map(shuf).values
    pairs = train_pairs(pd.read_parquet(os.path.join(out_dir, "pairs.parquet")))
    spairs = train_pairs(pd.read_parquet(os.path.join(out_dir, "shuffled_pairs.parquet")))
    if name == "K2":
        need = np.unique(np.concatenate([pw_all.cut_id.values, pairs.cp.values, pairs.cf.values, spairs.cp.values,
                                         spairs.cf.values]))
        need = need[need >= 0]
        need = need[np.isin(cuts.domain.values[need], domains)]  # only the domains fitted here (memory)
        feat = Sparse(out_dir, need, n_cuts)
    else:
        feat = load_dense(out_dir, n_cuts, name)
    fams = {d: sorted(pw_all[pw_all.domain == d].family.unique()) for d in ("single", "agentic")}
    weights, scalers, selection = {}, {}, {}
    for domain in domains:
        for split in SPLITS:
            for labels in ("real", "shuffled"):
                if labels == "shuffled" and split == "time":
                    continue
                pr_src = pairs if labels == "real" else spairs
                pw, pr = train_sets(pw_all, pr_src, domain, split, "y_real" if labels == "real" else "y_shuf")
                pw = pw[feat.has(pw.cut_id.values)]
                pr = pr[feat.has(pr.cp.values) & feat.has(pr.cf.values) & (pr.cp >= 0)]
                if len(pr) < 50 or pw.y.nunique() < 2:
                    log(f"{name} {domain} {split} {labels}: too few rows ({len(pw)} pointwise, {len(pr)} pairs)")
                    continue
                sc = feat.scaler(pw.cut_id.values) if not feat.sparse else None
                key = (domain, split, labels)
                scalers[key] = sc
                if labels == "real":
                    inner = inner_folds(pr.task_id.values, 5 + SPLITS.index(split))
                    acc = {}
                    for form in FORMS:
                        for c in CS:
                            vals = []
                            for j in range(N_INNER):
                                in_pw = pw[pw.task_id.map(inner).fillna(-1).values != j]
                                in_pr = pr[pr.task_id.map(inner).values != j]
                                out_pr = pr[pr.task_id.map(inner).values == j]
                                w = fit_form(feat, form, c, in_pw, in_pr, fams[domain], sc, 11 + j)
                                vals.append(pair_accuracy(feat, out_pr, w, sc))
                            acc[(form, c)] = float(np.mean(vals))
                    best_c = {form: max(CS, key=lambda c: acc[(form, c)]) for form in FORMS}
                    sel_form = max(FORMS, key=lambda form: acc[(form, best_c[form])])
                    selection[f"{domain}|{split}"] = dict(
                        inner={f"{f}|{c}": a for (f, c), a in acc.items()}, best_c=best_c, selected=sel_form,
                        selected_inner_acc=acc[(sel_form, best_c[sel_form])], n_pointwise=len(pw), n_pairs=len(pr))
                    for form in FORMS:
                        weights[key + (form,)] = fit_form(feat, form, best_c[form], pw, pr, fams[domain], sc, 21)
                else:
                    s = selection[f"{domain}|{split}"]
                    for form in FORMS:
                        weights[key + (form,)] = fit_form(feat, form, s["best_c"][form], pw, pr, fams[domain], sc,
                                                          21)
                log(f"{name} {domain} {split} {labels}: fitted ({len(pw)} pointwise rows, {len(pr)} pairs)")
    # score every cut of each domain with every model
    dom_of_cut = cuts.domain.values
    keys = sorted(weights)
    out = {}
    if feat.sparse:
        wm = np.stack([weights[k] for k in keys], axis=1)
        scores = np.full((n_cuts, len(keys)), np.nan, np.float32)
        for f in sorted(glob.glob(os.path.join(out_dir, "feat", "*.npz"))):
            d = np.load(f)
            m = sp.csr_matrix((d["k2_data"], d["k2_indices"], d["k2_indptr"]), shape=tuple(d["k2_shape"]))
            scores[d["cut_id"]] = np.asarray(m @ wm, dtype=np.float32)
        for j, k in enumerate(keys):
            v = scores[:, j].copy()
            v[dom_of_cut != k[0]] = np.nan
            out[k] = v
    else:
        have = np.flatnonzero(feat.row_of >= 0)
        for k in keys:
            v = np.full(n_cuts, np.nan, np.float32)
            idx = have[dom_of_cut[have] == k[0]]
            v[idx] = score(feat, idx, weights[k], scalers[k[:3]])
            out[k] = v
    os.makedirs(os.path.join(out_dir, "scores"), exist_ok=True)
    tag = f"{name}__{'+'.join(domains)}"
    np.savez_compressed(os.path.join(out_dir, "scores", f"{tag}.npz"), **{"|".join(k): v for k, v in out.items()})
    with open(os.path.join(out_dir, "scores", f"{tag}_selection.json"), "w") as f:
        json.dump(selection, f, indent=1)
    # weights of the real-label fits (on standardised features for K1, K1-text and K3), for `p2_coef.py`
    np.savez_compressed(os.path.join(out_dir, "scores", f"{tag}_weights.npz"),
                        **{"|".join(k): np.asarray(w, np.float32) for k, w in weights.items() if k[2] == "real"})
    log(f"{name}: wrote {len(out)} score vectors")


if __name__ == "__main__":
    doms = ("single", "agentic") if sys.argv[2] == "both" else (sys.argv[2],)
    for model in sys.argv[3:]:
        run_model(sys.argv[1], model, doms)
