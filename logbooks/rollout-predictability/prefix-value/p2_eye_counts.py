"""Prefix value models: counts over the pairs read by eye (no rollout text is printed).

Usage: python -I p2_eye_counts.py OUT_DIR
Reads OUT_DIR/pairs.parquet, the scores and the eye_<family>.txt files written by `p2_eye.py pairs`, and prints, for
the 15 most confidently right and 15 most confidently wrong completed pairs at f = 0.5 of each family read: distinct
tasks, groups and rollouts, and how often the passing prefix has more doubt words, a larger reasoning share, less
4-gram repetition, and a stop reason other than `stop` than the failing prefix.
"""

import ast
import json
import os
import re
import sys

import numpy as np
import pandas as pd

import p2_metrics as M

FAMILIES = ("polaris-53k", "reasoning_gym", "contrastive_solver")
N_READ = 15
ROW = re.compile(r"  (PASS|FAIL) stop=(\S+) (\{.*\})")


def feature_dict(text: str) -> dict:
    return ast.literal_eval(re.sub(r"np\.float64\(([^)]*)\)", r"\1", text))


def tallies(eye_path: str) -> None:
    with open(eye_path) as fh:
        txt = fh.read()
    for half in txt.split("##### ")[1:]:
        title = half.split("\n")[0].split(" (")[0]
        rows = ROW.findall(half)
        stats = {"pass_more_doubt": 0, "pass_more_reasoning": 0, "pass_less_rep4": 0, "pass_not_stop": 0}
        for (_, p_stop, p_txt), (_, _, f_txt) in zip(rows[0::2], rows[1::2]):
            p, f = feature_dict(p_txt), feature_dict(f_txt)
            stats["pass_more_doubt"] += p["doubt_total"] > f["doubt_total"]
            stats["pass_more_reasoning"] += p["share_reasoning"] > f["share_reasoning"]
            stats["pass_less_rep4"] += p["rep4"] < f["rep4"]
            stats["pass_not_stop"] += p_stop != "stop"
        print(f"  {title}: {len(rows) // 2} pairs, {stats}")


def main(out: str) -> None:
    cuts = pd.read_parquet(os.path.join(out, "cuts.parquet"))
    pr = pd.read_parquet(os.path.join(out, "pairs.parquet"))
    sc = M.Scores(out, ["K1", "K1text", "K2", "K3"], cuts)
    with open(os.path.join(out, "tables", "best_choice.json")) as fh:
        k3_full = json.load(fh)["k3_full"]
    v = sc.best_vec("outer", k3_full)[0]
    for fam in FAMILIES:
        p = pr[(pr.family == fam) & (pr["L_0.5"] > 0) & (pr.stratum == "completed")].copy()
        a, b = v[p["cp_0.5"].values], v[p["cf_0.5"].values]
        ok = np.isfinite(a) & np.isfinite(b)
        p = p[ok].assign(d=(a - b)[ok])
        print(fam)
        for name, sub in (("right", p.sort_values("d", ascending=False).head(N_READ)),
                          ("wrong", p.sort_values("d").head(N_READ))):
            print(f"  {name}: tasks {sub.task_id.nunique()}, groups {sub.group_id.nunique()}, "
                  f"failing rollouts {sub.rid_fail.nunique()}, passing rollouts {sub.rid_pass.nunique()}")
        k = max(1, len(p) // 20)
        for name, sub in (("top 5%", p.sort_values("d", ascending=False).head(k)), ("bottom 5%", p.sort_values("d").head(k))):
            vc = sub.task_id.value_counts()
            print(f"  {name}: {k} pairs on {vc.size} tasks (of {p.task_id.nunique()}), "
                  f"three most frequent tasks hold {vc.head(3).sum() / k:.3f}")
        tallies(os.path.join(out, f"eye_{fam}.txt"))


if __name__ == "__main__":
    main(sys.argv[1])
