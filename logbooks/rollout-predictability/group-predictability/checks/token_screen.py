"""The cross-run screen of the report's (b) counted in generated tokens.

For every ordered pair of runs (A, B) with the same generation cap and every task both ran at policy step 1 with the
same prompt text, B's step-1 group is "kept" if A's step-1 group of the same task was mixed (rule R_8: no attempt is
spent on screening; A's rollouts already exist). Where a run has several eligible step-1 groups of a task, the group
is the one in SCREEN_GROUPS_CSV (from screen_group_ids.py: the first to finish, as in the report); without that file it is
the one with the first group id. Tokens are B's `n_model_tokens` over the group's pass/fail attempts.
Reported with every ordered pair at weight 1: the share of B's tokens kept, the share of kept tokens that sit in mixed
groups (against the share without selection), and the share of B's mixed-group tokens that are kept.
Intervals: 1,000 resamples of tasks inside families.

Usage: python -I token_screen.py BUILD_DIR RUN_PROMPTS_PARQUET OUT_CSV [SCREEN_GROUPS_CSV]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

build, run_prompts, out_csv = sys.argv[1:4]
screen_groups_csv = sys.argv[4] if len(sys.argv) > 4 else None
parts = []
for folder in ("rollouts", "rollouts_submission_failure"):
    for path in sorted(glob.glob(os.path.join(build, folder, "*.parquet"))):
        parts.append(pq.read_table(path, columns=["rollout_id", "n_model_tokens"]).to_pandas())
tok = pd.concat(parts, ignore_index=True).drop_duplicates("rollout_id")
a = pd.read_parquet(os.path.join(build, "attempts.parquet"),
                    columns=["run", "rollout_id", "policy_step", "group_id", "repetition_index", "retry_index", "task_id",
                             "family", "label", "max_tokens"])
a = a[a.label.isin(["pass", "fail"]) & (a.policy_step == 1)].copy()
a = a.sort_values("retry_index").drop_duplicates(["run", "task_id", "group_id", "repetition_index"], keep="last")
a = a.merge(tok, on="rollout_id", how="left")
g = a.groupby(["run", "family", "task_id", "group_id"]).agg(
    n=("label", "size"), k=("label", lambda s: int((s == "pass").sum())), tokens=("n_model_tokens", "sum"),
    with_tokens=("n_model_tokens", "count"), cap=("max_tokens", "first")).reset_index()
g = g[g.n >= 6].copy()
g["cls"] = np.where(g.k == 0, "all_fail", np.where(g.k == g.n, "all_pass", "mixed"))
multi = int(g.duplicated(["run", "task_id"], keep=False).sum())
if screen_groups_csv:
    chosen = pd.read_csv(screen_groups_csv, usecols=["run", "task_id", "group_id"])
    before = len(g.drop_duplicates(["run", "task_id"]))
    g = g.merge(chosen, on=["run", "task_id", "group_id"])
    assert len(g) == before == len(chosen), (len(g), before, len(chosen))
else:
    g = g.sort_values("group_id").drop_duplicates(["run", "task_id"], keep="first")
rp = pd.read_parquet(run_prompts, columns=["run", "task_id", "pkey"]).drop_duplicates(["run", "task_id"])
g = g.merge(rp, on=["run", "task_id"], how="left")
print("step-1 eligible groups:", len(g), "| rows in a (run, task) with more than one step-1 group:", multi,
      "| without a prompt key:", int(g.pkey.isna().sum()), "| attempts without a token count:",
      int((g.n - g.with_tokens).sum()), "of", int(g.n.sum()))
g = g[g.pkey.notna()]
p = g.merge(g, on=["task_id", "pkey", "cap", "family"], suffixes=("_a", "_b"))
p = p[p.run_a != p.run_b].copy()
print("ordered pairs:", len(p), "| tasks:", p.task_id.nunique(), "| runs:", p.run_b.nunique())
p["keep"] = p.cls_a == "mixed"
p["mixed_b"] = p.cls_b == "mixed"


def stats(d):
    t = d.tokens_b.to_numpy(float)
    keep, mixed = d.keep.to_numpy(), d.mixed_b.to_numpy()
    return dict(
        kept_token_share=t[keep].sum() / t.sum(),
        mixed_token_share_all=t[mixed].sum() / t.sum(),
        mixed_token_share_kept=t[keep & mixed].sum() / max(1.0, t[keep].sum()),
        mixed_tokens_kept=t[keep & mixed].sum() / max(1.0, t[mixed].sum()),
        kept_group_share=keep.mean(), mixed_group_share_all=mixed.mean(),
        mixed_group_share_kept=(keep & mixed).sum() / max(1, keep.sum()))


def boot(d, n=1000, seed=20261225):
    rng = np.random.default_rng(seed)
    by_fam = {f: x.task_id.unique() for f, x in d.groupby("family")}
    idx = {t: x for t, x in d.groupby("task_id")}
    draws = []
    for _ in range(n):
        pick = np.concatenate([rng.choice(ts, len(ts)) for ts in by_fam.values()])
        draws.append(stats(pd.concat([idx[t] for t in pick], ignore_index=True)))
    return pd.DataFrame(draws).quantile([0.025, 0.975])


rows = []
for name, d in [("pooled", p)] + [(f, x) for f, x in p.groupby("family") if x.task_id.nunique() >= 40]:
    s = stats(d)
    q = boot(d, 1000 if name == "pooled" else 400)
    r = {"scope": name, "pairs": len(d), "tasks": d.task_id.nunique(), "tokens_B_M": round(d.tokens_b.sum() / 1e6, 1)}
    for k, v in s.items():
        r[k] = round(v, 3)
        r[k + "_lo"] = round(q.loc[0.025, k], 3)
        r[k + "_hi"] = round(q.loc[0.975, k], 3)
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(out_csv, index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
show = ["scope", "pairs", "tasks", "kept_token_share", "mixed_token_share_all", "mixed_token_share_kept",
        "mixed_token_share_kept_lo", "mixed_token_share_kept_hi", "mixed_tokens_kept", "mixed_tokens_kept_lo",
        "mixed_tokens_kept_hi", "kept_group_share", "mixed_group_share_all", "mixed_group_share_kept"]
print(out[show].to_string(index=False))
