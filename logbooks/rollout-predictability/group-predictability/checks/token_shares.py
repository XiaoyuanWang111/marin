"""Where the generated tokens go, by the class of the group (all-fail, mixed, all-pass).

Upstream counts waste in tokens (dlwh's comment of 2026-12-16 on #13495: "43.8% of loss tokens had zero final advantage" in Big Mochi updates 36-45).
This gives the same kind of number on the public loop-judge set: the share of model tokens generated in groups whose
labelled attempts all pass or all fail. Tokens = `n_model_tokens` of the build's rollout records (model-generated
tokens of the conversation). Groups = eligible groups (at least 6 pass/fail attempts); a group's tokens are those of
its pass/fail attempts that have a rollout record.

Usage: python -I token_shares.py BUILD_DIR OUT_CSV
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

build, out_csv = sys.argv[1], sys.argv[2]
parts = []
for folder in ("rollouts", "rollouts_submission_failure"):
    for path in sorted(glob.glob(os.path.join(build, folder, "*.parquet"))):
        parts.append(pq.read_table(path, columns=["rollout_id", "n_model_tokens", "stop_reason"]).to_pandas())
tok = pd.concat(parts, ignore_index=True).drop_duplicates("rollout_id")
print("rollout records with tokens:", len(tok))
a = pd.read_parquet(os.path.join(build, "attempts.parquet"),
                    columns=["run", "rollout_id", "policy_step", "group_id", "repetition_index", "retry_index", "task_id",
                             "family", "label", "outcome_status", "max_tokens"])
a = a[a.label.isin(["pass", "fail"])].copy()
a = a.sort_values("retry_index").drop_duplicates(["run", "task_id", "group_id", "repetition_index"], keep="last")
a = a.merge(tok, on="rollout_id", how="left")
print("pass/fail attempts:", len(a), "with a token count:", int(a.n_model_tokens.notna().sum()))
g = a.groupby(["run", "family", "task_id", "group_id", "policy_step"]).agg(
    n=("label", "size"), k=("label", lambda s: int((s == "pass").sum())), tokens=("n_model_tokens", "sum"),
    with_tokens=("n_model_tokens", "count"), cap=("max_tokens", "first")).reset_index()
g = g[g.n >= 6].copy()
g["cls"] = np.where(g.k == 0, "all_fail", np.where(g.k == g.n, "all_pass", "mixed"))
print("eligible groups:", len(g), "attempts in them:", int(g.n.sum()), "with tokens:", int(g.with_tokens.sum()))
rows = []


def table(d, name):
    tot_g, tot_t = len(d), d.tokens.sum()
    r = {"scope": name, "groups": tot_g, "tokens_M": round(tot_t / 1e6, 1)}
    for c in ("all_fail", "mixed", "all_pass"):
        x = d[d.cls == c]
        r[f"{c}_group_share"] = round(len(x) / tot_g, 3) if tot_g else np.nan
        r[f"{c}_token_share"] = round(x.tokens.sum() / tot_t, 3) if tot_t else np.nan
        r[f"{c}_tokens_per_attempt"] = round(x.tokens.sum() / max(1, x.with_tokens.sum()))
    return r


for scope, d in (("all steps", g), ("step 1", g[g.policy_step == 1]), ("steps 2+", g[g.policy_step >= 2])):
    rows.append(table(d, f"pooled, {scope}"))
    for fam, x in d.groupby("family"):
        if len(x) >= 200:
            rows.append(table(x, f"{fam[:40]}, {scope}"))
out = pd.DataFrame(rows)
out.to_csv(out_csv, index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(out.to_string(index=False))
