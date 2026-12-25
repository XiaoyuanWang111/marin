"""Prefix value models, stage 5: headline numbers and the grading of forecast rows P2-a to P2-k from the tables.

Usage: python -I p2_report.py OUT_DIR TABLE_DIR
Prints the headline rows and writes TABLE_DIR/forecast_grades.csv and TABLE_DIR/headline.csv.
Reading of the forecasts (`DEFINITIONS.md` 0.9): an interval is an 80% range for the point, so a point row holds
when the measured point lies inside it; a probability row names an event, which holds when the event occurred (the
stated probability is kept beside it for scoring).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2lib as L  # noqa: E402

N_BOOT = 2000


def row(main: pd.DataFrame, family: str, stratum: str, f: float, model: str = "best", form: str = "selected",
        split: str = "outer") -> pd.Series:
    q = main[(main.split == split) & (main.family == family) & (main.stratum == stratum) & np.isclose(main.f, f)
             & (main.model == model) & (main.form == form)]
    assert len(q) == 1, (family, stratum, f, model, form, split, len(q))
    return q.iloc[0]


def vrow(var: pd.DataFrame, family: str, stratum: str, f: float) -> pd.Series:
    q = var[(var.split == "outer") & (var.family == family) & (var.stratum == stratum) & np.isclose(var.f, f)
            & (var.model == "best") & (var.form == "selected")]
    assert len(q) == 1, (family, stratum, f, len(q))
    return q.iloc[0]


def fmt(x: float, lo: float, hi: float, nd: int = 3) -> str:
    return f"{x:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def shorter_share(pairs: pd.DataFrame, family: str) -> tuple[float, float, float, int]:
    p = pairs[(pairs.family == family) & (pairs.stratum == "completed")]
    v = np.where(p.n_pass < p.n_fail, 1.0, np.where(p.n_pass == p.n_fail, 0.5, 0.0))
    uniq, idx = np.unique(p.task_id.values, return_inverse=True)
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=N_BOOT)
    s = np.bincount(idx, weights=v, minlength=len(uniq))
    n = np.bincount(idx, minlength=len(uniq))
    b = (w @ s) / (w @ n)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(p)


def main() -> None:
    out_dir, table_dir = sys.argv[1], sys.argv[2]
    main_t = pd.read_csv(os.path.join(table_dir, "main.csv"))
    var = pd.read_csv(os.path.join(table_dir, "variance.csv"))
    pairs = pd.read_parquet(os.path.join(out_dir, "pairs.parquet"))
    grades = []

    def point(rid, what, forecast, lo80, hi80, r, extra=""):
        x = float(r.acc)
        grades.append(dict(id=rid, quantity=what, forecast=forecast, measured=fmt(r.acc, r.acc_lo, r.acc_hi),
                           n_pairs=int(r.n_pairs), n_tasks=int(r.n_tasks),
                           point_held=lo80 <= x <= hi80, event="", event_occurred="", note=extra))

    def event(rid, what, forecast, occurred, measured, note=""):
        grades.append(dict(id=rid, quantity=what, forecast=forecast, measured=measured, n_pairs="", n_tasks="",
                           point_held="", event=forecast, event_occurred=bool(occurred), note=note))

    r = row(main_t, "polaris-53k", "completed", 0.5)
    point("P2-a", "polaris-53k completed f=0.5", "0.54 [0.50, 0.59]", 0.50, 0.59, r)
    event("P2-a", "above chance", "above chance 45%", r.acc_lo > 0.5, fmt(r.acc, r.acc_lo, r.acc_hi))
    r = row(main_t, "polaris-53k", "completed", 0.9)
    point("P2-b", "polaris-53k completed f=0.9", "0.58 [0.52, 0.65]", 0.52, 0.65, r)
    event("P2-b", "above chance", "above chance 70%", r.acc_lo > 0.5, fmt(r.acc, r.acc_lo, r.acc_hi))
    r5 = row(main_t, "reasoning_gym", "completed", 0.5)
    r9 = row(main_t, "reasoning_gym", "completed", 0.9)
    point("P2-c", "reasoning_gym completed f=0.5", "0.57 [0.51, 0.64]", 0.51, 0.64, r5)
    point("P2-c", "reasoning_gym completed f=0.9", "0.63 [0.55, 0.72]", 0.55, 0.72, r9)
    event("P2-c", "above chance at f=0.5", "above chance at 0.5: 65%", r5.acc_lo > 0.5,
          fmt(r5.acc, r5.acc_lo, r5.acc_hi))
    r = row(main_t, "POOLED agentic", "completed", 0.5)
    point("P2-d", "agentic pooled completed f=0.5", "0.60 [0.54, 0.67]", 0.54, 0.67, r)
    event("P2-d", "above chance", "above chance 85%", r.acc_lo > 0.5, fmt(r.acc, r.acc_lo, r.acc_hi))
    r = row(main_t, "POOLED all", "not_completed", 0.5)
    point("P2-e", "all families not completed f=0.5", "0.72 [0.62, 0.82]", 0.62, 0.82, r)
    k1 = row(main_t, "POOLED all", "not_completed", 0.5, model="K1")
    event("P2-e", "K1 alone within 0.04 of the best", "K1 alone within 0.04 of the best: 60%",
          r.acc - k1.acc < 0.04, f"best {r.acc:.3f}, K1 {k1.acc:.3f}, difference {r.acc - k1.acc:+.3f}")
    # P2-f: families with at least 1,000 completed pairs
    comp = pairs[pairs.stratum == "completed"].groupby("family").size()
    big = sorted(comp[comp >= 1000].index)
    falls, detail = [], []
    for fam in big:
        accs = [float(row(main_t, fam, "completed", f).acc) for f in L.FRACTIONS]
        steps = np.diff(accs)
        down = [f"{L.FRACTIONS[i]}->{L.FRACTIONS[i + 1]} {steps[i]:+.3f}" for i in range(len(steps))
                if steps[i] <= -0.02]
        falls.append(bool(down))
        detail.append(f"{fam} ({int(comp[fam])} pairs): " + ", ".join(f"{a:.3f}" for a in accs)
                      + (f"; falls {'; '.join(down)}" if down else ""))
    event("P2-f", "no fall of 0.02 or more between successive f, every family with >= 1,000 completed pairs",
          "80%", not any(falls), " | ".join(detail))
    grades.append(dict(id="P2-g", quantity="K4 gain", forecast="+0.03 to +0.10; more than +0.02: 65%",
                       measured="not run (K4 was not fitted)", n_pairs="", n_tasks="",
                       point_held="", event="", event_occurred="", note="not run"))
    v = vrow(var, "polaris-53k", "all", 0.5)
    event("P2-h", "polaris-53k f=0.5 within-group variance explained < 5% (stratum all)", "70%", v.r2 < 0.05,
          f"{100 * v.r2:.2f}% [{100 * v.r2_lo:.2f}%, {100 * v.r2_hi:.2f}%]",
          note=f"{int(v.n_attempts)} attempts, {int(v.n_groups)} groups")
    s = shorter_share(pairs, "polaris-53k")
    grades.append(dict(id="P2-i", quantity="polaris-53k completed: share of pairs where the passing attempt is shorter "
                       "(ties half), all completed pairs", forecast="0.60 [0.52, 0.68]",
                       measured=fmt(s[0], s[1], s[2]), n_pairs=s[3], n_tasks="",
                       point_held=0.52 <= s[0] <= 0.68, event="", event_occurred="", note=""))
    r = row(main_t, "polaris-53k", "completed", 0.9)
    event("P2-j", "polaris-53k completed f=0.9: length-matched accuracy lower by less than 0.03", "60%",
          r.acc - r.acc_matched < 0.03,
          f"all pairs {r.acc:.3f}, matched {fmt(r.acc_matched, r.acc_matched_lo, r.acc_matched_hi)} "
          f"({int(r.n_matched)} pairs), drop {r.acc - r.acc_matched:+.3f}")
    for fam, fc, lo, hi in (("polaris-53k", "3% [0%, 8%]", 0.0, 0.08), ("POOLED agentic", "8% [2%, 18%]", 0.02, 0.18)):
        v = vrow(var, fam, "completed", 0.9)
        grades.append(dict(id="P2-k", quantity=f"{fam} f=0.9 completed: within-group variance explained",
                           forecast=fc, measured=f"{100 * v.r2:.2f}% [{100 * v.r2_lo:.2f}%, {100 * v.r2_hi:.2f}%]",
                           n_pairs="", n_tasks="", point_held=lo <= v.r2 <= hi, event="", event_occurred="",
                           note=f"{int(v.n_attempts)} attempts, {int(v.n_groups)} groups"))
    g = pd.DataFrame(grades)
    g.to_csv(os.path.join(table_dir, "forecast_grades.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(g[["id", "quantity", "forecast", "measured", "point_held", "event_occurred"]].to_string())
        for d in detail:
            print(d)
    # headline
    rows = []
    for split in ("outer", "time"):
        for fam in ("POOLED single-answer", "POOLED agentic", "polaris-53k", "reasoning_gym"):
            for stratum in ("completed", "not_completed"):
                for f in (0.5, 0.9):
                    q = main_t[(main_t.split == split) & (main_t.family == fam) & (main_t.stratum == stratum)
                               & np.isclose(main_t.f, f) & (main_t.form == "selected")]
                    for _, r in q.iterrows():
                        rows.append(dict(split=split, family=fam, stratum=stratum, f=f, model=r.model,
                                         acc=r.acc, lo=r.acc_lo, hi=r.acc_hi, n_pairs=r.n_pairs, n_tasks=r.n_tasks,
                                         acc_matched=r.acc_matched, shorter_rule=r.shorter_rule_same_pairs))
    h = pd.DataFrame(rows)
    h.to_csv(os.path.join(table_dir, "headline.csv"), index=False)
    with pd.option_context("display.width", 250):
        print(h[h.model == "best"].to_string())


if __name__ == "__main__":
    main()
