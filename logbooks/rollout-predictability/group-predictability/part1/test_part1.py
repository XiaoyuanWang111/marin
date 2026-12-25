"""Tests of the group-predictability metrics and definitions. Run: python -I -m pytest -q test_part1.py (from any folder)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import part1_lib as L  # noqa: E402


def test_family_and_subtype():
    assert L.family_of("polaris-53k-" + "ab" * 32) == "polaris-53k"
    assert L.family_of("TaskTrove:DCAgent__exp_rpt_curriculum-easy-" + "0f" * 32) == \
        "TaskTrove:DCAgent__exp_rpt_curriculum-easy"
    assert L.family_of("goedel-iter1-123") == "goedel-iter1"
    tid = "contrastive_solver/software-engineering_20260604_002443_17"
    assert L.family_of(tid) == "contrastive_solver"
    assert L.subtype_of(tid) == "software-engineering"
    assert L.subtype_of("multi_solver/data-science_20260418_190236_3") == "data-science"
    assert L.subtype_of("polaris-53k-" + "ab" * 32) is None
    assert L.launch_of("mochi-loop-judge-control-805ebafc4e-in-a45fbd4e") == \
        L.launch_of("mochi-loop-judge-treatment-805ebafc4e-in-a45fbd4e")


def test_build_groups_labels_and_retries():
    rows = []
    for rep in range(8):
        rows.append(dict(file_run="r-control-x", group_id="g1", repetition_index=rep, retry_index=0, task_id="t",
                         policy_step=3, finished_at_ms=rep, label="pass" if rep < 3 else "fail"))
    # A retry of repetition 0 that failed replaces the first attempt.
    rows.append(dict(file_run="r-control-x", group_id="g1", repetition_index=0, retry_index=1, task_id="t",
                     policy_step=3, finished_at_ms=9, label="fail"))
    rows.append(dict(file_run="r-control-x", group_id="g2", repetition_index=0, retry_index=0, task_id="t",
                     policy_step=4, finished_at_ms=1, label="partial"))
    g = L.build_groups(pd.DataFrame(rows)).set_index("group_id")
    assert g.loc["g1", "n_pass"] == 2 and g.loc["g1", "n_fail"] == 6
    assert bool(g.loc["g1", "eligible"]) and bool(g.loc["g1", "mixed"])
    assert g.loc["g1", "pass_rate"] == pytest.approx(0.25)
    assert not bool(g.loc["g2", "eligible"]) and g.loc["g2", "n_partial"] == 1


def test_auc_parts_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    score = rng.integers(0, 6, 300).astype(float)
    y = (rng.random(300) < 0.2 + 0.1 * score).astype(float)
    num, den = L.auc_parts(score, y, 1 - y, np.ones((1, 300)))
    assert num[0] / den[0] == pytest.approx(roc_auc_score(y, score))


def test_boot_auc_pooled_is_within_family():
    # Family A: perfect ranking; family B: reversed. Between-family pairs must not count.
    fam = np.array(["A"] * 4 + ["B"] * 4)
    task = np.arange(8)
    score = np.array([0, 1, 2, 3, 10, 11, 12, 13], float)
    y = np.array([0, 0, 1, 1, 1, 1, 0, 0], float)
    boot = L.make_boot(fam, task, n_boot=50)
    per, pooled = L.boot_auc(boot, score, y)
    assert per["A"].point == pytest.approx(1.0)
    assert per["B"].point == pytest.approx(0.0)
    assert pooled.point == pytest.approx(0.5)


def test_boot_auc_clusters_rows_of_one_task():
    # Two groups of one task share its score: their pair is a tie.
    fam = np.array(["A"] * 4)
    task = np.array([0, 0, 1, 1])
    score = np.array([0.2, 0.2, 0.9, 0.9])
    y = np.array([1, 0, 1, 0], float)
    _, pooled = L.boot_auc(L.make_boot(fam, task, n_boot=10), score, y)
    assert pooled.point == pytest.approx(roc_auc_score(y, score))


def test_yield_top_half():
    # 4 tasks, one group each; top two by score hold both mixed groups: yield = 1.0 / 0.5 = 2.
    fam = np.array(["A"] * 4)
    task = np.arange(4)
    score = np.array([0.9, 0.8, 0.2, 0.1])
    y = np.array([1, 1, 0, 0], float)
    boot = L.make_boot(fam, task, n_boot=200)
    tp, tn, ap, an = L.boot_yield_parts(boot, score, y, task, "A")
    v = L.yield_value(tp, tn, ap, an)
    assert v[0] == pytest.approx(2.0)
    assert np.all(v[1:][np.isfinite(v[1:])] <= 2.0 + 1e-9)


def test_ece():
    prob = np.array([0.05, 0.05, 0.95, 0.95])
    y = np.array([0, 0, 1, 1], float)
    boot = L.make_boot(np.array(["A"] * 4), np.arange(4), n_boot=5)
    cnt, pred, obs = L.boot_calibration_parts(boot, prob, y, "A")
    assert L.ece_value(cnt, pred, obs)[0] == pytest.approx(0.05)


def test_screen_rule_counts():
    # n = 8: R(1/8, 7/8) keeps 1..7 passes.
    assert [L.screen_keeps(k, 8, 1 / 8, 7 / 8) for k in range(9)] == [False] + [True] * 7 + [False]
    # n = 6: bounds rounded outward would be [0, 6]; the reading keeps 1..5 (at least one pass and one fail).
    assert [L.screen_keeps(k, 6, 1 / 8, 7 / 8) for k in range(7)] == [False] + [True] * 5 + [False]
    assert [L.screen_keeps(k, 8, 1 / 8, 1.0) for k in range(9)] == [False] + [True] * 8
    assert [L.screen_keeps(k, 7, 0.0, 7 / 8) for k in range(8)] == [True] * 7 + [False]


def test_persistence_pairs_reference():
    rows = []

    def grp(task, step, n_pass, gid):
        rows.append(dict(run="r-control-x", task_id=task, step=step, group_id=gid, n_pass=n_pass, n_fail=8 - n_pass))

    grp("polaris-53k-" + "a" * 64, 1, 3, "a1")
    grp("polaris-53k-" + "a" * 64, 9, 8, "a2")
    grp("polaris-53k-" + "b" * 64, 9, 4, "b2")
    grp("polaris-53k-" + "c" * 64, 12, 0, "c2")
    g = pd.DataFrame(rows)
    g["n_partial"] = 0
    g["n_pf"] = 8
    g["eligible"] = True
    g["mixed"] = (g.n_pass > 0) & (g.n_fail > 0)
    g["pass_rate"] = g.n_pass / 8
    g["state"] = np.select([g["mixed"], g["n_fail"] == 0], ["mixed", "all-pass"], "all-fail")
    g["family"] = g.task_id.map(L.family_of)
    p = L.persistence_pairs(g)
    assert len(p) == 1
    r = p.iloc[0]
    assert (r.s1, r.s2, r.state1, bool(r.mixed2), r.gap_bin) == (1, 9, "mixed", False, "5-9")
    # Steps 7..11 of the run: groups a2 (not mixed) and b2 (mixed) -> 0.5; c2 at step 12 is outside.
    assert r.ref2 == pytest.approx(0.5)


def test_beta_binomial_fit_and_mixed_probability():
    import step_a2 as A

    rng = np.random.default_rng(3)
    p = rng.beta(0.6, 0.3, 20000)
    k = rng.binomial(8, p)
    a, b = A.fit_beta_binomial(k, np.full(20000, 8))
    assert a == pytest.approx(0.6, rel=0.08) and b == pytest.approx(0.3, rel=0.08)
    # P(0 < K < m) of the beta-binomial against simulation.
    m = 6
    sim = rng.binomial(m, rng.beta(2.0, 1.5, 200000))
    assert A.bb_mixed_prob(2.0, 1.5, m) == pytest.approx(((sim > 0) & (sim < m)).mean(), abs=0.005)


def test_oracle_ceiling_is_above_a_noisy_predictor():
    import step_a2 as A

    rng = np.random.default_rng(4)
    p = rng.beta(0.8, 0.5, 4000)
    k = rng.binomial(8, p)
    test = pd.DataFrame(dict(family="F", n_pass=k, n_pf=8, mixed=(k > 0) & (k < 8)))
    per, pooled, _ = A.oracle_ceiling(test)
    # The oracle's AUC from the generating p of the same data, computed directly.
    score = 1 - p**8 - (1 - p) ** 8
    y = test.mixed.to_numpy(float)
    assert per["F"] == pytest.approx(roc_auc_score(y, score), abs=0.02)
    assert pooled == pytest.approx(per["F"])


def _synthetic_family(seed=5, n_tasks=600, groups_per_task=2):
    """Tasks with a planted signal: the pass probability depends on an embedding direction and on length."""
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(n_tasks, 48))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    tokens = rng.lognormal(6, 0.8, n_tasks).astype(int) + 10
    lin = 6 * emb[:, 0] + 0.8 * (np.log(tokens) - 6)
    p_task = 1 / (1 + np.exp(-lin))
    tids = [f"polaris-53k-{i:064x}" for i in range(n_tasks)]
    rows = []
    for i, t in enumerate(tids):
        for j in range(groups_per_task):
            k = rng.binomial(8, p_task[i])
            rows.append(dict(run="r-control-x", task_id=t, step=1 + j, group_id=f"{i}-{j}", n_pass=k, n_fail=8 - k,
                             n_pf=8, family="polaris-53k", subtype=None))
    g = pd.DataFrame(rows)
    g["mixed"] = (g.n_pass > 0) & (g.n_fail > 0)
    g["pass_rate"] = g.n_pass / 8
    g["unit"] = g.task_id + "##a"
    units = [t + "##a" for t in tids]
    tasks = pd.DataFrame(dict(unit=units, task_id=tids, tokens=tokens, subtype=None))
    oracle = 1 - p_task**8 - (1 - p_task) ** 8
    return g, tasks, dict(zip(units, emb)), dict(zip(tids, oracle)), dict(zip(tids, p_task))


def test_step_b_recovers_planted_signal():
    import step_b as B

    g, tasks, emb, oracle, p_task = _synthetic_family()
    g = B.add_reference(g)
    g["fold"] = g.task_id.map(L.fold_of)
    fit, test = g[g.fold != 0], g[g.fold == 0]
    sc = B.fit_predict_family(fit, test, tasks, emb, use_subtype=False)
    y = test.mixed.to_numpy(float)
    planted = roc_auc_score(y, test.task_id.map(oracle))
    assert planted > 0.65
    assert sc["mixed_F0"].nunique() == 1
    derived = {m: B.derived_mixed(sc[f"rate_{m}"].to_numpy(), 8) for m in ("F1", "F2-lin")}
    auc = roc_auc_score(y, derived["F2-lin"])
    assert auc > 0.5 + 0.6 * (planted - 0.5), (auc, planted)
    # A linear head on `mixed` itself cannot represent the inverted U of `mixed` against difficulty.
    assert roc_auc_score(y, sc["mixed_F2-lin"]) < roc_auc_score(y, derived["F2-lin"]) - 0.1
    # The pass-rate head recovers the planted probability.
    assert np.corrcoef(sc["rate_F2-lin"], test.task_id.map(p_task))[0, 1] > 0.8
    # F1 sees length only; it must beat chance but stay below the embedding model here.
    assert 0.5 < roc_auc_score(y, derived["F1"]) < roc_auc_score(y, derived["F2-lin"])


def test_step_b_shuffled_labels_give_chance():
    import step_b as B

    g, tasks, emb, _, _ = _synthetic_family(seed=6)
    rng = np.random.default_rng(0)
    g["mixed"] = rng.permutation(g.mixed.to_numpy())
    g = B.add_reference(g)
    g["fold"] = g.task_id.map(L.fold_of)
    aucs = []
    for fold in range(5):
        fit, test = g[g.fold != fold], g[g.fold == fold]
        sc = B.fit_predict_family(fit, test, tasks, emb, use_subtype=False)
        aucs.append(roc_auc_score(test.mixed.to_numpy(float), B.derived_mixed(sc["rate_F2-lin"].to_numpy(), 8)))
    assert abs(np.mean(aucs) - 0.5) < 0.05


def test_knn_and_clusters_recover_cluster_difficulty():
    import step_b as B

    rng = np.random.default_rng(7)
    n_tasks, n_clusters = 600, 12
    centres = rng.normal(size=(n_clusters, 48))
    c = rng.integers(0, n_clusters, n_tasks)
    emb = centres[c] + 0.3 * rng.normal(size=(n_tasks, 48))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    p_task = 1 / (1 + np.exp(-rng.normal(0, 2.5, n_clusters)[c]))
    tids = [f"polaris-53k-{i:064x}" for i in range(n_tasks)]
    rows = []
    for i, t in enumerate(tids):
        for j in range(2):
            k = rng.binomial(8, p_task[i])
            rows.append(dict(run="r-control-x", task_id=t, step=1 + j, group_id=f"{i}-{j}", n_pass=k, n_fail=8 - k,
                             n_pf=8, family="polaris-53k", subtype=None))
    g = pd.DataFrame(rows)
    g["mixed"] = (g.n_pass > 0) & (g.n_fail > 0)
    g["pass_rate"] = g.n_pass / 8
    g["unit"] = g.task_id + "##a"
    units = [t + "##a" for t in tids]
    tasks = pd.DataFrame(dict(unit=units, task_id=tids, tokens=200, subtype=None))
    g = B.add_reference(g)
    g["fold"] = g.task_id.map(L.fold_of)
    fit, test = g[g.fold != 0], g[g.fold == 0]
    sc = B.fit_predict_family(fit, test, tasks, dict(zip(units, emb)), use_subtype=False)
    y = test.mixed.to_numpy(float)
    oracle = dict(zip(tids, 1 - p_task**8 - (1 - p_task) ** 8))
    planted = roc_auc_score(y, test.task_id.map(oracle))
    for col in ("mixed_kNN", "mixed_F2-clu"):
        auc = roc_auc_score(y, sc[col])
        assert auc > 0.5 + 0.6 * (planted - 0.5), (col, auc, planted)
    assert sc.covered.mean() > 0.5


def test_features_follow_each_runs_prompt():
    """A task id whose prompt differs between runs gets the features, and the prediction, of each run's prompt."""
    import step_b as B

    rng = np.random.default_rng(11)
    n_tasks = 500
    emb_a = rng.normal(size=(n_tasks, 48))
    emb_b = emb_a.copy()
    changed = np.arange(n_tasks) % 2 == 0
    emb_b[changed, 0] = -emb_b[changed, 0] - 1.0  # the second run's text of half the tasks is harder
    tids = [f"polaris-53k-{i:064x}" for i in range(n_tasks)]
    rows, units, embs, p_unit = [], [], {}, {}
    for i, t in enumerate(tids):
        for run, e, tag in (("r-control-x", emb_a[i], "a"), ("r-control-y", emb_b[i], "b" if changed[i] else "a")):
            u = f"{t}##{tag}"
            v = e / np.linalg.norm(e)
            embs[u] = v
            p_unit[u] = 1 / (1 + np.exp(-6 * v[0]))
            k = rng.binomial(8, p_unit[u])
            rows.append(dict(run=run, task_id=t, unit=u, step=1, group_id=f"{run}-{i}", n_pass=k, n_fail=8 - k, n_pf=8,
                             family="polaris-53k", subtype=None))
    g = pd.DataFrame(rows)
    g["mixed"] = (g.n_pass > 0) & (g.n_fail > 0)
    g["pass_rate"] = g.n_pass / 8
    tasks = g[["unit", "task_id"]].drop_duplicates("unit").assign(tokens=200, subtype=None)
    g = B.add_reference(g)
    g["fold"] = g.task_id.map(L.fold_of)
    fit, test = g[g.fold != 0], g[g.fold == 0]
    sc = B.fit_predict_family(fit, test, tasks, embs, use_subtype=False)
    assert np.corrcoef(sc["rate_F2-lin"], test.unit.map(p_unit))[0, 1] > 0.8
    two = test[test.task_id.map(dict(zip(tids, changed)))]
    rates = sc.loc[two.index, "rate_F2-lin"].groupby(two.task_id).agg(["min", "max"])
    assert (rates["max"] - rates["min"]).mean() > 0.1


def test_within_pearson_matches_numpy_and_is_zero_for_constants():
    import step_b as B

    rng = np.random.default_rng(3)
    f = rng.normal(size=300)
    x = f + rng.normal(size=300)
    boot = L.make_boot(np.array(["A|0"] * 300), np.arange(300), n_boot=5)
    r = B.within_pearson(boot, ["A|0"], f, x)
    assert r[0] == pytest.approx(np.corrcoef(f, x)[0, 1])
    # Two strata with different intercepts: the pooled-within value ignores the intercepts.
    fam = np.array(["A|0"] * 150 + ["A|1"] * 150)
    x2 = x + np.where(fam == "A|1", 5.0, 0.0)
    f2 = f - np.where(fam == "A|1", 5.0, 0.0)
    boot2 = L.make_boot(fam, np.arange(300), n_boot=5)
    r2 = B.within_pearson(boot2, ["A|0", "A|1"], f2, x2)
    assert r2[0] > 0.5
    assert B.within_pearson(boot2, ["A|0", "A|1"], np.where(fam == "A|1", 0.3, 0.7), x2)[0] == 0.0
