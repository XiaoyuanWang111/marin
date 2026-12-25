"""Shared code of the group-predictability analysis: families, groups, bootstrap metrics over tasks, persistence and the pre-RL screen.

Definitions are those of DEFINITIONS.md. Every bootstrap resamples tasks (clusters) with replacement
inside each family, written as integer weights on the clusters, so no model is refitted. Row 0 of every weight
matrix is the point estimate (all weights 1).
"""

import hashlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_LABELLED = 6
N_BOOT = 2000
SEED = 0
HASH_SUFFIX = re.compile(r"[-_:][0-9a-f]{16,}$")
INDEX_SUFFIX = re.compile(r"[-_:]\d+$")
SOLVER_FAMILIES = ("contrastive_solver", "multi_solver")
SOLVER_DOMAIN = re.compile(r"^(?:contrastive_solver|multi_solver)/(.+?)_\d{8}_")
GAP_BINS = ((1, 4), (5, 9), (10, 19), (20, 10**6))
GAP_LABELS = ("1-4", "5-9", "10-19", "20+")
STEP_BINS = ((1, 1), (2, 5), (6, 10), (11, 20), (21, 30), (31, 40), (41, 50))
LATER_STEP_BINS = ((6, 10), (11, 20), (21, 30), (31, 40), (41, 50))
FORECAST_FAMILIES = {
    "reasoning_gym": ("nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym",),
    "polaris-53k": ("polaris-53k",),
    "swe-rebench-v2": ("swe-rebench-v2-1-repaired",),
    "nemotron-terminal-pivot": ("nemotron-terminal-pivot",),
    "TaskTrove (both sets)": ("TaskTrove:DCAgent__exp_rpt_curriculum-easy", "tasktrove-curriculum_easy"),
}
FIVE_FAMILIES = tuple(f for fams in FORECAST_FAMILIES.values() for f in fams)


def family_of(task_id: str) -> str:
    for prefix in SOLVER_FAMILIES:
        if task_id.startswith(prefix + "/"):
            return prefix
    return INDEX_SUFFIX.sub("", HASH_SUFFIX.sub("", task_id))


def subtype_of(task_id: str) -> str | None:
    m = SOLVER_DOMAIN.match(task_id)
    return m.group(1) if m else None


def arm_of(run: str) -> str:
    if "-control-" in run:
        return "control"
    if "-treatment-" in run:
        return "treatment"
    raise ValueError(f"run name has no arm: {run}")


def launch_of(run: str) -> str:
    """The run name without its arm and without the `-in-...` suffix: control and treatment of one launch share it."""
    return re.sub(r"-in-[0-9a-f]+$", "", run.replace("-control-", "-").replace("-treatment-", "-"))


def stable_hash(text: str, seed: int = SEED) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{text}".encode()).digest()[:8], "big")


def fold_of(task_id: str, n_folds: int = 5) -> int:
    return stable_hash(task_id) % n_folds


def build_groups(attempts: pd.DataFrame) -> pd.DataFrame:
    """One row per group (run, task, step, group id) from labelled attempts (pass, fail or partial)."""
    a = attempts[attempts["label"].isin(["pass", "fail", "partial"])]
    a = a.sort_values("retry_index").drop_duplicates(["file_run", "group_id", "repetition_index"], keep="last")
    a = a.assign(is_pass=a["label"] == "pass", is_fail=a["label"] == "fail", is_partial=a["label"] == "partial")
    keys = ["file_run", "task_id", "policy_step", "group_id"]
    g = a.groupby(keys, sort=False).agg(
        n_pass=("is_pass", "sum"), n_fail=("is_fail", "sum"), n_partial=("is_partial", "sum"),
        first_finish_ms=("finished_at_ms", "min"),
    ).reset_index()
    g = g.rename(columns={"file_run": "run", "policy_step": "step"})
    g[["n_pass", "n_fail", "n_partial"]] = g[["n_pass", "n_fail", "n_partial"]].astype(np.int64)
    g["n_pf"] = g["n_pass"] + g["n_fail"]
    g["eligible"] = g["n_pf"] >= MIN_LABELLED
    g["mixed"] = (g["n_pass"] > 0) & (g["n_fail"] > 0)
    g["pass_rate"] = np.where(g["n_pf"] > 0, g["n_pass"] / g["n_pf"].clip(lower=1), np.nan)
    g["state"] = np.select([g["mixed"], g["n_fail"] == 0], ["mixed", "all-pass"], "all-fail")
    g["family"] = g["task_id"].map(family_of)
    g["subtype"] = g["task_id"].map(subtype_of)
    g["arm"] = g["run"].map(arm_of)
    g["launch"] = g["run"].map(launch_of)
    return g


def bin_label(value: int, bins) -> str | None:
    for lo, hi in bins:
        if lo <= value <= hi:
            return f"{lo}" if lo == hi else f"{lo}-{hi}"
    return None


def gap_bin(gap: int) -> str:
    for (lo, hi), lab in zip(GAP_BINS, GAP_LABELS):
        if lo <= gap <= hi:
            return lab
    raise ValueError(gap)


# ---------------------------------------------------------------- bootstrap over clusters inside families


@dataclass(frozen=True)
class Estimate:
    point: float
    lo: float
    hi: float

    def fmt(self, digits: int = 3) -> str:
        if not np.isfinite(self.point):
            return "n/a"
        if not np.isfinite(self.lo):
            return f"{self.point:.{digits}f} [n/a]"
        return f"{self.point:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def summarise(values: np.ndarray) -> Estimate:
    """values[0] is the point estimate, values[1:] the bootstrap replicates (NaN replicates are dropped)."""
    values = np.asarray(values, float)
    reps = values[1:][np.isfinite(values[1:])]
    if len(reps) == 0:
        return Estimate(float(values[0]), np.nan, np.nan)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return Estimate(float(values[0]), float(lo), float(hi))


def ratio(num, den) -> np.ndarray:
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


@dataclass
class Boot:
    """Rows of a table split by family; inside each family, rows map to clusters and clusters get bootstrap weights."""

    rows: dict  # family -> row indices
    codes: dict  # family -> cluster code of each of those rows
    weights: dict  # family -> (n_boot + 1, clusters)


def make_boot(families, clusters, n_boot: int = N_BOOT, seed: int = SEED) -> Boot:
    families = np.asarray(families)
    clusters = np.asarray(clusters)
    rows, codes, weights = {}, {}, {}
    for fam in sorted(set(families.tolist())):
        idx = np.flatnonzero(families == fam)
        uniq, inv = np.unique(clusters[idx], return_inverse=True)
        rng = np.random.default_rng(stable_hash(fam, seed) % (2**32))
        w = np.ones((n_boot + 1, len(uniq)))
        w[1:] = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot)
        rows[fam], codes[fam], weights[fam] = idx, inv, w
    return Boot(rows, codes, weights)


def boot_sum(boot: Boot, values, fam: str) -> np.ndarray:
    """Weighted sum of the values of the family's rows, per weight row."""
    idx = boot.rows[fam]
    per_cluster = np.bincount(boot.codes[fam], weights=np.asarray(values, float)[idx],
                              minlength=boot.weights[fam].shape[1])
    return boot.weights[fam] @ per_cluster


def boot_sum_pooled(boot: Boot, values, families) -> np.ndarray:
    out = 0.0
    for fam in families:
        if fam in boot.rows:
            out = out + boot_sum(boot, values, fam)
    return np.asarray(out, float)


def auc_parts(score: np.ndarray, pos: np.ndarray, neg: np.ndarray, weights: np.ndarray):
    """Concordance numerator and pair count for every row of weights (rows, units); ties count half.

    A unit holds pos positive and neg negative observations that share one score; pairs inside a unit are ties.
    """
    order = np.argsort(score, kind="stable")
    s = score[order]
    wp = weights[:, order] * pos[order]
    wn = weights[:, order] * neg[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    P = np.add.reduceat(wp, starts, axis=1)
    N = np.add.reduceat(wn, starts, axis=1)
    below = np.cumsum(N, axis=1) - N
    num = (P * below).sum(axis=1) + 0.5 * (P * N).sum(axis=1)
    den = P.sum(axis=1) * N.sum(axis=1)
    return num, den


def boot_auc_parts(boot: Boot, score, target, fam: str):
    """AUC numerator and denominator of the family's rows (one observation per row, target 0/1)."""
    idx = boot.rows[fam]
    s = np.asarray(score, float)[idx]
    y = np.asarray(target, float)[idx]
    code = boot.codes[fam]
    # Units: distinct (cluster, score); a cluster's rows with one score are tied with each other anyway.
    unit, uinv = np.unique(np.c_[code, s], axis=0, return_inverse=True)
    uinv = uinv.ravel()
    pos = np.bincount(uinv, weights=y, minlength=len(unit))
    neg = np.bincount(uinv, weights=1 - y, minlength=len(unit))
    w = boot.weights[fam][:, unit[:, 0].astype(int)]
    return auc_parts(unit[:, 1], pos, neg, w)


def boot_auc(boot: Boot, score, target, families=None) -> tuple[dict, Estimate]:
    """Per-family AUC and the pooled within-family AUC over `families` (default: all of the boot's families)."""
    per = {}
    num_tot = den_tot = 0.0
    for fam in boot.rows:
        num, den = boot_auc_parts(boot, score, target, fam)
        per[fam] = summarise(ratio(num, den))
        if families is None or fam in families:
            num_tot = num_tot + num
            den_tot = den_tot + den
    return per, summarise(ratio(num_tot, den_tot))


def boot_yield_parts(boot: Boot, score, target, tiebreak, fam: str):
    """Top-half mixed groups, top-half groups, all mixed groups, all groups per weight row.

    Rows are groups; the ranking unit is the task (cluster), ranked by the mean score of its rows (prompt-only
    models give every row of a task one score). The top half is the first floor(n/2) task copies of the resample
    ranked by score (descending), ties broken by the tie-break key.
    """
    idx = boot.rows[fam]
    code = boot.codes[fam]
    ncl = boot.weights[fam].shape[1]
    s = np.asarray(score, float)[idx]
    y = np.asarray(target, float)[idx]
    pos = np.bincount(code, weights=y, minlength=ncl)
    tot = np.bincount(code, minlength=ncl).astype(float)
    smin = np.bincount(code, weights=s, minlength=ncl) / tot
    tb = np.zeros(ncl)
    tb[code] = np.asarray(tiebreak, float)[idx]
    order = np.lexsort((tb, -smin))
    w = boot.weights[fam][:, order]
    p = pos[order]
    t = tot[order]
    half = np.floor(w.sum(axis=1, keepdims=True) / 2)
    before = np.cumsum(w, axis=1) - w
    top = np.clip(np.minimum(w, half - before), 0, None)
    return (top * p).sum(1), (top * t).sum(1), (w * p).sum(1), (w * t).sum(1)


def yield_value(tp, tn, ap, an) -> np.ndarray:
    return ratio(ratio(tp, tn), ratio(ap, an))


ECE_EDGES = np.linspace(0, 1, 11)


def bin_index(prob) -> np.ndarray:
    return np.clip(np.digitize(np.asarray(prob, float), ECE_EDGES[1:-1]), 0, len(ECE_EDGES) - 2)


def boot_calibration_parts(boot: Boot, prob, target, fam: str):
    """Per ECE bin: weighted group count, predicted mass, observed positives; each (n_boot + 1, 10)."""
    idx = boot.rows[fam]
    code = boot.codes[fam]
    ncl = boot.weights[fam].shape[1]
    b = bin_index(np.asarray(prob, float)[idx])
    p = np.asarray(prob, float)[idx]
    y = np.asarray(target, float)[idx]
    nb = len(ECE_EDGES) - 1
    flat = code * nb + b
    cnt = np.bincount(flat, minlength=ncl * nb).reshape(ncl, nb)
    pred = np.bincount(flat, weights=p, minlength=ncl * nb).reshape(ncl, nb)
    obs = np.bincount(flat, weights=y, minlength=ncl * nb).reshape(ncl, nb)
    w = boot.weights[fam]
    return w @ cnt, w @ pred, w @ obs


def ece_value(cnt, pred, obs) -> np.ndarray:
    gap = np.abs(ratio(obs, cnt) - ratio(pred, cnt))
    gap = np.where(cnt > 0, gap, 0.0)
    return ratio((cnt * gap).sum(-1), cnt.sum(-1))


# ---------------------------------------------------------------- persistence on seen prompts


def run_family_reference(eligible: pd.DataFrame) -> dict:
    """(run, family, step) -> the family's mixed share among the run's eligible groups at steps within 2."""
    cnt = eligible.groupby(["run", "family", "step"]).agg(n=("mixed", "size"), m=("mixed", "sum")).reset_index()
    ref = {}
    for (run, fam), x in cnt.groupby(["run", "family"]):
        steps = x["step"].to_numpy()
        n = x["n"].to_numpy()
        m = x["m"].to_numpy()
        for s in steps:
            sel = np.abs(steps - s) <= 2
            ref[(run, fam, int(s))] = m[sel].sum() / n[sel].sum()
    return ref


def persistence_pairs(groups: pd.DataFrame) -> pd.DataFrame:
    """Every ordered pair of eligible groups of one task in one run at steps s1 < s2, with the s2 reference."""
    e = groups[groups["eligible"]]
    ref = run_family_reference(e)
    rows = []
    for (run, task), x in e.groupby(["run", "task_id"], sort=False):
        if len(x) < 2:
            continue
        st = x["step"].to_numpy()
        mx = x["mixed"].to_numpy()
        state = x["state"].to_numpy()
        pr = x["pass_rate"].to_numpy()
        fam = x["family"].iloc[0]
        for i in range(len(x)):
            for j in range(len(x)):
                if st[i] < st[j]:
                    rows.append((run, task, fam, int(st[i]), int(st[j]), state[i], pr[i], bool(mx[j]),
                                 ref[(run, fam, int(st[j]))]))
    p = pd.DataFrame(rows, columns=["run", "task_id", "family", "s1", "s2", "state1", "pass_rate1", "mixed2", "ref2"])
    p["gap"] = p["s2"] - p["s1"]
    p["gap_bin"] = [gap_bin(int(v)) for v in p["gap"]]
    return p


# ---------------------------------------------------------------- pre-RL screen


SCREEN_RULES = (("R(1/8,7/8)", 1 / 8, 7 / 8), ("R(1/8,1)", 1 / 8, 1.0), ("R(0,7/8)", 0.0, 7 / 8))


def screen_keeps(n_pass: int, n_labelled: int, a: float, b: float) -> bool:
    """Rule R(a, b) on count bounds rounded outward; a > 0 needs >= 1 pass, b < 1 needs >= 1 fail (DEFINITIONS.md section 7)."""
    lo = np.floor(a * n_labelled + 1e-9)
    hi = np.ceil(b * n_labelled - 1e-9)
    if a > 0:
        lo = max(lo, 1)
    if b < 1:
        hi = min(hi, n_labelled - 1)
    return bool(lo <= n_pass <= hi)
