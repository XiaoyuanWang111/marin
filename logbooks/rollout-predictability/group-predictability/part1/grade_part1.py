"""Grade the forecast rows P1-a1 to P1-g (DEFINITIONS.md section 10) by the rule of section 9.

Usage: python -I grade_part1.py WORK_DIR TABLES_DIR
Reads WORK_DIR/scores_S1.parquet, scores_S2.parquet and TABLES_DIR/persistence_*.csv; prints a Markdown table and
writes TABLES_DIR/forecast_grades.csv.
"""

import os
import sys

import numpy as np
import pandas as pd

import part1_lib as L
from step_b import StrataScores, strata_boot

GRADED = "derived_F2-lin"
F1 = "derived_F1"
RANGE_ROWS = {
    "P1-a1": ("reasoning_gym", 0.72, 0.62, 0.82),
    "P1-a2": ("polaris-53k", 0.60, 0.54, 0.66),
    "P1-a3": ("swe-rebench-v2", 0.58, 0.52, 0.65),
    "P1-a4": ("nemotron-terminal-pivot", 0.60, 0.53, 0.68),
    "P1-a5": ("TaskTrove (both sets)", 0.62, 0.54, 0.70),
}


def scores(sc: pd.DataFrame, col: str) -> StrataScores:
    boot, fam_strata = strata_boot(sc)
    tb = np.array([L.stable_hash(t, seed=2) for t in sc.task_id], float)
    return StrataScores(boot, fam_strata, sc[col].to_numpy(float), sc.mixed.to_numpy(float), tb)


def range_grade(point, lo, hi) -> str:
    return "held" if lo <= point <= hi else "missed"


def prob_grade(occurred: bool, prob: float) -> str:
    return "held" if occurred == (prob >= 0.5) else "missed"


def main() -> None:
    work, tables = sys.argv[1:3]
    s1 = pd.read_parquet(os.path.join(work, "scores_S1.parquet"))
    s2 = pd.read_parquet(os.path.join(work, "scores_S2.parquet"))
    g1 = scores(s1, GRADED)
    rows = []
    above = 0
    yields = []
    for rid, (entry, f, lo, hi) in RANGE_ROWS.items():
        fams = list(L.FORECAST_FAMILIES[entry])
        est = L.summarise(g1.auc_of(fams))
        above += int(est.lo > 0.5)
        yields.append(g1.yield_of(fams))
        rows.append(dict(row=rid, quantity=f"AUC of mixed, {entry}, S1, F2-lin", forecast=f"{f:.2f} [{lo:.2f}, {hi:.2f}]",
                         measured=est.fmt(3), grade=range_grade(est.point, lo, hi)))
    rows.append(dict(row="P1-b", quantity="at least 3 of the 5 above chance", forecast="80%",
                     measured=f"{above} of 5 above chance", grade=prob_grade(above >= 3, 0.80)))
    yl = L.summarise(np.mean(np.stack(yields), axis=0))
    rows.append(dict(row="P1-c", quantity="mean yield of the 5 entries, S1, F2-lin", forecast="1.20 [1.08, 1.45]",
                     measured=yl.fmt(3), grade=range_grade(yl.point, 1.08, 1.45)))
    eight = sorted(set(s2.family))
    a_s1 = g1.auc_of(eight)
    a_s2 = scores(s2, GRADED).auc_of(eight)
    diff = L.summarise(a_s1 - a_s2)
    rows.append(dict(row="P1-d", quantity=f"pooled AUC S1 minus S2 under 0.05 ({len(eight)} families with S2 tests)",
                     forecast="60%", measured=f"S1 {L.summarise(a_s1).fmt(3)}, S2 {L.summarise(a_s2).fmt(3)}, "
                                              f"difference {diff.fmt(3)}",
                     grade=prob_grade(diff.point < 0.05, 0.60)))
    fams_all = sorted(set(s1.family))
    a_f2 = L.summarise(g1.auc_of(fams_all))
    a_f1 = L.summarise(scores(s1, F1).auc_of(fams_all))
    if a_f2.point <= 0.5:
        grade_e, meas_e = "undefined", f"F2-lin {a_f2.fmt(3)} not above 0.5; F1 {a_f1.fmt(3)}"
    else:
        share = (a_f1.point - 0.5) / (a_f2.point - 0.5)
        grade_e = prob_grade(share >= 2 / 3, 0.55)
        meas_e = f"F1 {a_f1.fmt(3)}, F2-lin {a_f2.fmt(3)}, share of the gain {share:.2f}"
    rows.append(dict(row="P1-e", quantity="length and subtype reach 2/3 of the embedding model's gain (pooled S1)",
                     forecast="55%", measured=meas_e, grade=grade_e))
    pr = pd.read_csv(os.path.join(tables, "persistence_ratios.csv"))
    r = pr[(pr.gap == "5+") & (pr.state1 == "mixed") & (pr.family == "pooled")].iloc[0]
    rows.append(dict(row="P1-f", quantity="persistence ratio, mixed at s1, gap 5+, pooled (TaskTrove sets only)",
                     forecast="2.0 [1.5, 3.0]", measured=L.Estimate(r.ratio, r.ratio_lo, r.ratio_hi).fmt(2),
                     grade=range_grade(r.ratio, 1.5, 3.0)))
    pa = pd.read_csv(os.path.join(tables, "persistence_auc.csv"))
    a = pa[(pa.gap == "5+") & (pa.predictor == "mixed at s1") & (pa.family == "pooled")].iloc[0]
    rows.append(dict(row="P1-g", quantity="persistence AUC, gap 5+, pooled (TaskTrove sets only)",
                     forecast="0.70 [0.62, 0.78]", measured=L.Estimate(a.auc, a.auc_lo, a.auc_hi).fmt(3),
                     grade=range_grade(a.auc, 0.62, 0.78)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(tables, "forecast_grades.csv"), index=False)
    print(t.to_markdown(index=False))


if __name__ == "__main__":
    main()
