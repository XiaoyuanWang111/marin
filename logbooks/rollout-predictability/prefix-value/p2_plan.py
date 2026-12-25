"""Prefix value models, stage 1: metadata, pairs, cuts, folds, the grader-noise sample and the K2 vocabulary.

Usage:
  python -I p2_plan.py meta BUILD_DIR OUT_DIR
  python -I p2_plan.py plan OUT_DIR
  python -I p2_plan.py vocab BUILD_DIR OUT_DIR

Reads the build's rollout parts (no text in meta and plan), writes parquet tables under OUT_DIR.
"""

import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2lib as L  # noqa: E402

META_COLS = ["rollout_id", "run", "arm", "task_id", "family", "subtype", "group_id", "policy_step", "label",
             "stop_reason", "n_model_tokens", "answer_token", "visible_start_token", "answer_marker",
             "conversation_index", "prompt_hash"]
SHUFFLE_FRACTIONS = (0.5, 0.9)
OWN_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
STRATA = ("all", "completed", "not_completed")
NOISE_SAMPLE = 40
NOISE_SEED = 20261225
DF_SAMPLE = 4000
DF_THRESHOLDS = (0.005, 0.01, 0.02, 0.05)
DF_MAX_NNZ = 1500


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), msg, flush=True)


def meta(build_dir: str, out_dir: str) -> None:
    rows = []
    for f in sorted(glob.glob(os.path.join(build_dir, "rollouts", "*.parquet"))):
        t = pq.read_table(f, columns=META_COLS).to_pandas()
        t["part"] = os.path.basename(f)
        t["row"] = np.arange(len(t))
        rows.append(t)
    m = pd.concat(rows, ignore_index=True)
    dup = int(m.rollout_id.duplicated().sum())
    log(f"meta: {len(m)} records, {m.part.nunique()} parts, duplicated rollout ids {dup}")
    if dup:
        raise ValueError("a rollout has more than one conversation record; the join rule must be applied")
    m.to_parquet(os.path.join(out_dir, "meta.parquet"), index=False)


def domain_of(family: str) -> str:
    return "single" if family in L.SINGLE_ANSWER else "agentic"


def task_folds(tasks: np.ndarray, k: int, seed: int) -> dict:
    t = np.array(sorted(set(tasks)))
    rng = np.random.default_rng(seed)
    t = t[rng.permutation(len(t))]
    return {x: i % k for i, x in enumerate(t)}


class CutIndex:
    """Unique (rollout_id, L) pairs, numbered."""

    def __init__(self):
        self.ids: dict = {}

    def get(self, rid: str, L: int) -> int:
        key = (rid, int(L))
        if key not in self.ids:
            self.ids[key] = len(self.ids)
        return self.ids[key]

    def frame(self) -> pd.DataFrame:
        keys = list(self.ids.keys())
        return pd.DataFrame({"cut_id": np.arange(len(keys)), "rollout_id": [k[0] for k in keys],
                             "L": [k[1] for k in keys]})


def build_pairs(g: pd.DataFrame, label_col: str, fractions, cuts: CutIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Every (pass, fail) pair inside each group, with its cut at each f."""
    out = []
    for gid, x in g.groupby("group_id", sort=True):
        p = x[x[label_col] == 1]
        q = x[x[label_col] == 0]
        if p.empty or q.empty:
            continue
        for a in p.itertuples(index=False):
            for b in q.itertuples(index=False):
                rec = dict(group_id=gid, task_id=a.task_id, family=a.family, domain=a.domain, run=a.run,
                           policy_step=a.policy_step, fold=a.fold, rid_pass=a.rollout_id, rid_fail=b.rollout_id,
                           n_pass=a.n_model_tokens, n_fail=b.n_model_tokens,
                           stratum="completed" if b.stop_reason == "stop" else "not_completed")
                usable = []
                for f in fractions:
                    Lf, lowered = L.pair_L(f, a.n_model_tokens, b.n_model_tokens, a.answer_token, b.answer_token)
                    key = f"{f:g}"
                    rec[f"L_{key}"] = Lf
                    rec[f"low_{key}"] = lowered
                    rec[f"cp_{key}"] = cuts.get(a.rollout_id, Lf) if Lf > 0 else -1
                    rec[f"cf_{key}"] = cuts.get(b.rollout_id, Lf) if Lf > 0 else -1
                    if Lf > 0:
                        usable.append(f)
                rec["train_f"] = float(rng.choice(usable)) if usable else -1.0
                out.append(rec)
    return pd.DataFrame(out)


def plan(out_dir: str) -> None:
    m = pd.read_parquet(os.path.join(out_dir, "meta.parquet"))
    m = m[m.label.isin(["pass", "fail"]) & ~m.family.isin(L.EXCLUDED_FAMILIES)].copy()
    m["y"] = (m.label == "pass").astype(int)
    m["domain"] = m.family.map(domain_of)
    folds = task_folds(m.task_id.values, 5, 0)
    m["fold"] = m.task_id.map(folds)
    gstat = m.groupby("group_id").agg(g_n=("y", "size"), g_pass=("y", "sum"))
    m = m.join(gstat, on="group_id")
    m["g_logit"] = np.log((m.g_pass + 0.5) / (m.g_n - m.g_pass + 0.5))
    log(f"plan: {len(m)} pass/fail rollouts, {m.task_id.nunique()} tasks, {m.group_id.nunique()} groups")
    cuts = CutIndex()
    # pairs at the five fractions
    pairs = build_pairs(m, "y", L.FRACTIONS, cuts, np.random.default_rng(3))
    pairs["pair_id"] = np.arange(len(pairs))
    log(f"pairs: {len(pairs)} ({pairs.stratum.value_counts().to_dict()})")
    # pointwise cuts: one per rollout in a group of at least two
    rng = np.random.default_rng(2)
    pw = []
    for gid, x in m.groupby("group_id", sort=True):
        if len(x) < 2:
            continue
        mixed = 0 < x.y.sum() < len(x)
        recs = list(x.itertuples(index=False))
        for a in recs:
            others = [b for b in recs if b.rollout_id != a.rollout_id and (not mixed or b.y != a.y)]
            f = float(rng.choice(L.FRACTIONS))
            b = others[int(rng.integers(len(others)))]
            Lf, lowered = L.pair_L(f, a.n_model_tokens, b.n_model_tokens, a.answer_token, b.answer_token)
            if Lf < 0:
                continue
            pw.append(dict(rollout_id=a.rollout_id, group_id=gid, task_id=a.task_id, family=a.family,
                           domain=a.domain, fold=a.fold, policy_step=a.policy_step, y=a.y, g_logit=a.g_logit,
                           g_n=a.g_n, g_pass=a.g_pass, mixed=mixed, f=f, L=Lf, cut_id=cuts.get(a.rollout_id, Lf)))
    pw = pd.DataFrame(pw)
    log(f"pointwise cuts: {len(pw)} of {len(m)} rollouts")
    # group cuts (variance explained, A3, A4) by stratum and f, mixed groups only
    gc = []
    for gid, x in m.groupby("group_id", sort=True):
        if not (0 < x.y.sum() < len(x)):
            continue
        for stratum in STRATA:
            if stratum == "all":
                keep = x
            elif stratum == "completed":
                keep = x[(x.y == 1) | (x.stop_reason == "stop")]
            else:
                keep = x[(x.y == 1) | (x.stop_reason != "stop")]
            if not (0 < keep.y.sum() < len(keep)):
                continue
            for f in L.FRACTIONS:
                Lg = L.group_L(f, keep.n_model_tokens.tolist(), keep.answer_token.tolist())
                if Lg < 0:
                    continue
                for a in keep.itertuples(index=False):
                    gc.append(dict(group_id=gid, task_id=a.task_id, family=a.family, domain=a.domain, fold=a.fold,
                                   policy_step=a.policy_step, stratum=stratum, f=f, L=Lg, rollout_id=a.rollout_id,
                                   y=a.y, n=a.n_model_tokens, cut_id=cuts.get(a.rollout_id, Lg)))
    gc = pd.DataFrame(gc)
    log(f"group cuts: {len(gc)}")
    # own-length cuts (A1), mixed groups, all attempts
    own = []
    for gid, x in m.groupby("group_id", sort=True):
        if not (0 < x.y.sum() < len(x)):
            continue
        for a in x.itertuples(index=False):
            for g in OWN_FRACTIONS:
                Lo = L.own_L(g, a.n_model_tokens, a.answer_token)
                if Lo < 0:
                    continue
                own.append(dict(group_id=gid, task_id=a.task_id, family=a.family, domain=a.domain, fold=a.fold,
                                policy_step=a.policy_step, g=g, L=Lo, rollout_id=a.rollout_id, y=a.y,
                                cut_id=cuts.get(a.rollout_id, Lo)))
    own = pd.DataFrame(own)
    log(f"own-length cuts: {len(own)}")
    # shuffled-label control: labels permuted inside groups, pairs rebuilt at two fractions
    srng = np.random.default_rng(1)
    ms = m.copy()
    ys = ms.y.values.copy()
    for _, idx in ms.groupby("group_id", sort=True).indices.items():
        ys[idx] = ys[idx][srng.permutation(len(idx))]
    ms["y_shuf"] = ys
    # stop reasons stay with their rollouts; the stratum is the shuffled failing attempt's
    spairs = build_pairs(ms, "y_shuf", SHUFFLE_FRACTIONS, cuts, np.random.default_rng(4))
    spairs["pair_id"] = np.arange(len(spairs))
    log(f"shuffled pairs: {len(spairs)}")
    m[["rollout_id", "y"]].assign(y_shuf=ms.y_shuf.values).to_parquet(os.path.join(out_dir, "shuffled_labels.parquet"),
                                                                     index=False)
    cf = cuts.frame().merge(m[["rollout_id", "part", "row", "family", "domain", "fold", "task_id"]], on="rollout_id")
    cf = cf.sort_values("cut_id").reset_index(drop=True)
    log(f"cuts: {len(cf)} distinct (rollout, L), rollouts {cf.rollout_id.nunique()}")
    for name, df in (("rollouts", m), ("pairs", pairs), ("pointwise", pw), ("group_cuts", gc), ("own_cuts", own),
                     ("shuffled_pairs", spairs), ("cuts", cf)):
        df.to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=False)
    # grader-noise sample: failing completed attempts of mixed groups, drawn before any fit
    mixed_groups = set(pairs.group_id)
    rows = []
    for fam in ("polaris-53k", "reasoning_gym"):
        cand = m[(m.family == fam) & (m.y == 0) & (m.stop_reason == "stop") & m.group_id.isin(mixed_groups)]
        ids = np.array(sorted(cand.rollout_id))
        pick = np.random.default_rng(NOISE_SEED).choice(ids, size=min(NOISE_SAMPLE, len(ids)), replace=False)
        rows += [dict(family=fam, rollout_id=r, drawn_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      n_candidates=len(ids)) for r in pick]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "grader_noise_sample.csv"), index=False)
    log(f"grader-noise sample: {len(rows)}")


def vocab(build_dir: str, out_dir: str) -> None:
    m = pd.read_parquet(os.path.join(out_dir, "rollouts.parquet"))
    rng = np.random.default_rng(0)
    pick = m.iloc[np.sort(rng.choice(len(m), size=min(DF_SAMPLE, len(m)), replace=False))]
    dfa = np.zeros(1 << L.HASH_BITS, np.int64)
    dfb = np.zeros(1 << L.HASH_BITS, np.int64)
    preps = []
    for part, x in pick.groupby("part"):
        pf = pq.ParquetFile(os.path.join(build_dir, "rollouts", part))
        want = set(x.row.tolist())
        base = 0
        for rg in range(pf.metadata.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            idx = [r - base for r in want if base <= r < base + n]
            if idx:
                t = pf.read_row_group(rg, columns=["segments"]).to_pylist()
                for i in idx:
                    p = L.prepare(t[i])
                    a, b = L.k2_full_buckets(p)
                    dfa[a] += 1
                    dfb[b] += 1
                    if len(preps) < 600:
                        preps.append(p)
            base += n
    chosen = None
    report = []
    for thr in DF_THRESHOLDS:
        v = L.k2_vocab(dfa, dfb, max(1, int(np.ceil(thr * len(pick)))))
        nnz = float(np.mean([L.k2_features(L.k2_context(p, v), v, [len(p.p_text)]).nnz for p in preps]))
        report.append(dict(threshold=thr, dim_a=v.dim_a, dim=v.dim, mean_nnz_full_text=nnz))
        log(f"vocab threshold {thr}: dim {v.dim}, mean nnz on full texts {nnz:.0f}")
        if nnz <= DF_MAX_NNZ:
            chosen = thr
            break
    if chosen is None:
        chosen = DF_THRESHOLDS[-1]
        log(f"no threshold reaches {DF_MAX_NNZ} nonzeros; the last of the list ({chosen}) is used")
    v = L.k2_vocab(dfa, dfb, max(1, int(np.ceil(chosen * len(pick)))))
    np.savez_compressed(os.path.join(out_dir, "k2_vocab.npz"), map_a=v.map_a, map_b=v.map_b)
    with open(os.path.join(out_dir, "k2_vocab.json"), "w") as f:
        json.dump(dict(sample=len(pick), chosen=chosen, report=report), f, indent=1)


def pair_cut_ids(pairs: pd.DataFrame, fractions) -> np.ndarray:
    ids = [pairs[f"{c}_{f:g}"].values for f in fractions for c in ("cp", "cf") if f"{c}_{f:g}" in pairs]
    ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
    return ids[ids >= 0]


def k3sets(out_dir: str) -> None:
    """K3 coverage by priority (definition 0.3): 1 single-answer main rows (all pair cuts, group cuts,
    pointwise cuts of mixed groups and of a 20% sample of the other groups' rollouts); 2 single-answer shuffled
    control at f = 0.5; 3 single-answer own-length cuts (A1); 4 shuffled control at f = 0.9; 5 a 10% sample of the
    agentic tasks that have pairs, with all their cuts."""
    pairs = pd.read_parquet(os.path.join(out_dir, "pairs.parquet"))
    pw = pd.read_parquet(os.path.join(out_dir, "pointwise.parquet"))
    gc = pd.read_parquet(os.path.join(out_dir, "group_cuts.parquet"))
    own = pd.read_parquet(os.path.join(out_dir, "own_cuts.parquet"))
    sp_ = pd.read_parquet(os.path.join(out_dir, "shuffled_pairs.parquet"))
    rng = np.random.default_rng(6)
    single = lambda d: d[d.domain == "single"]  # noqa: E731
    pws = single(pw)
    keep_pw = pws.mixed.values | (rng.random(len(pws)) < 0.2)
    sets = {1: np.concatenate([pair_cut_ids(single(pairs), L.FRACTIONS), single(gc).cut_id.values,
                               pws.cut_id.values[keep_pw]]),
            2: pair_cut_ids(single(sp_), (0.5,)),
            3: single(own).cut_id.values,
            4: pair_cut_ids(single(sp_), (0.9,))}
    ag_tasks = np.array(sorted(pairs[pairs.domain == "agentic"].task_id.unique()))
    pick = set(ag_tasks[np.random.default_rng(7).random(len(ag_tasks)) < 0.10])
    ag = lambda d: d[(d.domain == "agentic") & d.task_id.isin(pick)]  # noqa: E731
    sets[5] = np.concatenate([pair_cut_ids(ag(pairs), L.FRACTIONS), ag(gc).cut_id.values, ag(pw).cut_id.values])
    seen = set()
    rows = []
    for k in sorted(sets):
        for c in np.unique(sets[k]):
            if c not in seen:
                seen.add(c)
                rows.append((int(c), k))
    df = pd.DataFrame(rows, columns=["cut_id", "priority"])
    df.to_parquet(os.path.join(out_dir, "k3_cut_ids.parquet"), index=False)
    pd.DataFrame({"task_id": sorted(pick)}).to_parquet(os.path.join(out_dir, "k3_agentic_tasks.parquet"), index=False)
    log(f"K3 cuts by priority: {df.priority.value_counts().sort_index().to_dict()}; agentic sample tasks {len(pick)} "
        f"of {len(ag_tasks)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "meta":
        meta(sys.argv[2], sys.argv[3])
    elif cmd == "plan":
        plan(sys.argv[2])
    elif cmd == "vocab":
        vocab(sys.argv[2], sys.argv[3])
    elif cmd == "k3sets":
        k3sets(sys.argv[2])
    else:
        raise ValueError(cmd)
