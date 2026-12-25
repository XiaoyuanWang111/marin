"""Cross-run screen tables by family and by what differs between the two runs (DEFINITIONS.md section 9).

Adds to the cross-run reliability and decay tables of `step_a2.py`:
- a run table: cap, task-set identity (name@version from `input_row.identity`) and harness value;
- step-1 reliability by family for every pair class (same / different cap, same / different task set, and from the
  prompt parts same / different prompt text), with the pair-level numbers and a task-level version;
- decay of a step-1 screen by family and cap relation, with the task-level version;
- prompt identity across runs: task ids with more than one distinct prompt (sha256 of system message + first user
  message), by family, from the prompt tables given.

Task-level version: each task (inside a cell of the factors that are held fixed) gives one point, the mean pass rate
of its screen groups on each side of the factor that differs (cap, task set, prompt text; for pairs that differ in
none of them, control runs against treatment runs). Pearson over tasks, 95% interval from 2,000 resamples of tasks.

Usage: python -I step_a4_crossrun.py GROUPS ATTEMPTS_DIR TABLES_DIR PROMPT_TABLE [PROMPT_TABLE ...]
"""

import glob
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import part1_lib as L
import step_a2 as A

MIN_TASKS_TO_READ = 30
MIN_PAIRS_SEPARATE = 100


def run_table(attempts_dir: str, caps: dict) -> pd.DataFrame:
    rows = {}
    for f in sorted(glob.glob(os.path.join(attempts_dir, "*.parquet"))):
        run = os.path.basename(f).split("@")[0]
        t = pq.ParquetFile(f).read(columns=["input_row.identity", "harness"]).to_pandas()
        ids = set(t.input_row.map(lambda r: None if r is None else r["identity"]).dropna())
        har = set(t.harness.dropna())
        r = rows.setdefault(run, dict(identities=set(), harness=set()))
        r["identities"] |= ids
        r["harness"] |= har
    out = []
    for run, r in sorted(rows.items()):
        assert len(r["identities"]) == 1 and len(r["harness"]) == 1, (run, r)
        ident = r["identities"].pop()
        out.append(dict(run=run, arm=L.arm_of(run), cap=caps[run],
                        task_set=ident.split("/")[-1].split(":")[0], task_set_hash=ident.rsplit(":", 1)[-1],
                        harness_kind=next(iter(r["harness"])).split(":")[0],
                        harness_sha256_12=hashlib.sha256(next(iter(r["harness"])).encode()).hexdigest()[:12]))
    return pd.DataFrame(out)


def prompt_keys(tables: list[str]) -> pd.DataFrame:
    """(run, task_id) -> prompt key = sha256(system message + NUL + first user message)[:16], from prompt tables."""
    frames = []
    for t in tables:
        d = pq.ParquetFile(t).read(columns=["task_id", "system_prompt", "task_prompt"]).to_pandas()
        d["run"] = os.path.basename(t).split("@")[0]
        d["pkey"] = [hashlib.sha256(((s or "") + "\x00" + (p or "")).encode()).hexdigest()[:16]
                     for s, p in zip(d.system_prompt, d.task_prompt)]
        frames.append(d[["run", "task_id", "pkey"]])
    k = pd.concat(frames).drop_duplicates()
    return k


def prompt_identity(k: pd.DataFrame, runs: pd.DataFrame, n_tables: int) -> pd.DataFrame:
    k = k.merge(runs[["run", "task_set", "cap"]], on="run")
    k["family"] = k.task_id.map(L.family_of)
    rows = []
    per_task = k.groupby("task_id").agg(family=("family", "first"), n_prompts=("pkey", "nunique"),
                                        n_sets=("task_set", "nunique"))
    in_run = k.groupby(["run", "task_id"]).pkey.nunique()
    for fam, x in list(per_task.groupby("family")) + [("all", per_task)]:
        multi = x[x.n_sets > 1]
        rows.append(dict(family=fam, tasks=len(x), tasks_with_more_than_one_prompt=int((x.n_prompts > 1).sum()),
                         tasks_in_two_or_more_task_sets=len(multi),
                         of_these_with_more_than_one_prompt=int((multi.n_prompts > 1).sum()),
                         prompt_tables_used=n_tables))
    t = pd.DataFrame(rows)
    t.attrs["task_run_with_two_prompts"] = int((in_run > 1).sum())
    return t


def task_level(units: pd.DataFrame) -> dict:
    """Pearson over task units of side-1 mean against side-2 mean, per family and family-weighted pooled."""
    out = {}
    if len(units) == 0:
        return out
    boot = L.make_boot(units.family.to_numpy(), units.task_id.to_numpy())
    x = units.m1.to_numpy(float)
    y = units.m2.to_numpy(float)
    per_r, per_w = {}, {}
    for fam in boot.rows:
        r = A.pearson_from(A.boot_moments(boot, fam, x, y))
        per_r[fam] = r
        per_w[fam] = int((units.family == fam).sum())
        u = units[units.family == fam]
        out[fam] = (L.summarise(r).fmt(3), per_w[fam], u.m1.mean(), u.m2.mean())
    out["pooled"] = (L.summarise(A.weighted_family_mean(per_r, per_w)).fmt(3) + " (family-weighted)", len(units),
                     units.m1.mean(), units.m2.mean())
    return out


def units_for(s1: pd.DataFrame, p: pd.DataFrame, side_col: str, cell_cols: list[str]) -> pd.DataFrame:
    """Task units for a pair class: inside each (task, cell), mean pass rate of the screen groups on each side.

    Only runs that take part in the class's pairs count; with more than two side values in a unit, side 1 is the
    value with the most runs and side 2 the rest.
    """
    runs_in = pd.concat([p[["task_id", "run_a"]].rename(columns={"run_a": "run"}),
                         p[["task_id", "run_b"]].rename(columns={"run_b": "run"})]).drop_duplicates()
    x = s1.merge(runs_in, on=["task_id", "run"])
    rows = []
    for key, u in x.groupby(["task_id"] + cell_cols):
        counts = u[side_col].value_counts()
        if len(counts) < 2:
            continue
        top = sorted(counts.index, key=lambda v: (-counts[v], str(v)))[0]
        if side_col == "cap":
            top = sorted(counts.index)[0]  # side 1 is the smaller cap
        s1v = u[u[side_col] == top].pass_rate.mean()
        s2v = u[u[side_col] != top].pass_rate.mean()
        rows.append(dict(task_id=u.task_id.iloc[0], family=u.family.iloc[0], m1=s1v, m2=s2v))
    return pd.DataFrame(rows, columns=["task_id", "family", "m1", "m2"])


CLASSES = (
    # label, pair filter, side column, cell columns
    ("same cap", lambda p: p.caps == "same cap", "arm", ["cap"]),
    ("different caps", lambda p: p.caps == "different caps", "cap", []),
    ("same cap, same task set", lambda p: (p.caps == "same cap") & (p.sets == "same task set"), "arm",
     ["cap", "task_set"]),
    ("same cap, different task sets", lambda p: (p.caps == "same cap") & (p.sets == "different task sets"),
     "task_set", ["cap"]),
    ("different caps, same task set", lambda p: (p.caps == "different caps") & (p.sets == "same task set"), "cap",
     ["task_set"]),
    ("different caps, different task sets",
     lambda p: (p.caps == "different caps") & (p.sets == "different task sets"), "cap", []),
    ("same prompt text", lambda p: p.prompt == "same prompt", "arm", ["pkey_cell"]),
    ("different prompt text", lambda p: p.prompt == "different prompt", "pkey", []),
    ("different caps, same prompt text", lambda p: (p.caps == "different caps") & (p.prompt == "same prompt"), "cap",
     ["pkey_cell"]),
)


def cross_run_by_class(s1: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    tabs = []
    for label, filt, side, cells in CLASSES:
        sub = p[filt(p)]
        if len(sub) == 0:
            continue
        t = A.reliability_table(sub, s1, label)
        s1c = s1.copy()
        s1c["pkey_cell"] = s1c.pkey
        tl = task_level(units_for(s1c, sub, side, cells))
        t["task_level_pearson"] = [tl.get(f, ("n/a",))[0] for f in t.family]
        t["task_level_units"] = [tl.get(f, (None, 0))[1] for f in t.family]
        t["task_level_mean_side1"] = [tl.get(f, (None, 0, np.nan))[2] for f in t.family]
        t["task_level_mean_side2"] = [tl.get(f, (None, 0, np.nan, np.nan))[3] for f in t.family]
        t["sides"] = {"arm": "control | treatment", "cap": "24,576 | 126,976", "task_set": "most runs | rest",
                      "pkey": "most runs | rest"}[side]
        t["readable"] = (t.tasks >= MIN_TASKS_TO_READ) & (t.pairs >= MIN_PAIRS_SEPARATE)
        tabs.append(t)
    return pd.concat(tabs, ignore_index=True)


def decay_by_family(g: pd.DataFrame, s1: pd.DataFrame, k: pd.DataFrame) -> pd.DataFrame:
    e = g[g.eligible]
    later = e[e.step >= 2][["run", "task_id", "step", "group_id", "pass_rate", "state", "cap"]].rename(
        columns={"run": "run_b", "pass_rate": "x_b", "state": "c_b", "cap": "cap_b"})
    scr = s1[["run", "task_id", "pass_rate", "state", "family", "cap"]].rename(
        columns={"run": "run_a", "pass_rate": "x_a", "state": "c_a", "cap": "cap_a"})
    m = later.merge(scr, on="task_id")
    m = m[m.run_a != m.run_b]
    m["caps"] = np.where(m.cap_a == m.cap_b, "same cap", "different caps")
    m["step_bin"] = [L.bin_label(int(s), A.DECAY_BINS) for s in m.step]
    pk = k.drop_duplicates(["run", "task_id"]).set_index(["run", "task_id"]).pkey
    ka = pk.reindex(pd.MultiIndex.from_arrays([m.run_a, m.task_id])).to_numpy()
    kb = pk.reindex(pd.MultiIndex.from_arrays([m.run_b, m.task_id])).to_numpy()
    m["prompt"] = np.where(pd.isna(ka) | pd.isna(kb), "unknown", np.where(ka == kb, "same prompt", "different prompt"))
    m = pd.concat([m.assign(prompt="all"), m[m.prompt != "unknown"]], ignore_index=True)
    rows = []
    for (cap, prompt, sbin), sub in m.groupby(["caps", "prompt", "step_bin"]):
        boot = L.make_boot(sub.family.to_numpy(), sub.task_id.to_numpy())
        agree = (sub.c_a == sub.c_b).to_numpy(float)
        x = sub.x_a.to_numpy(float)
        y = sub.x_b.to_numpy(float)
        ua = sub.drop_duplicates(["task_id", "run_a"]).groupby("task_id").x_a.mean()
        ub = sub.drop_duplicates(["task_id", "run_b", "step", "group_id"]).groupby("task_id").x_b.mean()
        units = pd.DataFrame({"m1": ua, "m2": ub}).reset_index()
        units["family"] = units.task_id.map(L.family_of)
        tl = task_level(units)
        per_r, per_w = {}, {}
        for fam in boot.rows:
            fs = sub[sub.family == fam]
            r = A.pearson_from(A.boot_moments(boot, fam, x, y))
            per_r[fam] = r
            per_w[fam] = len(fs)
            d = L.boot_sum(boot, np.ones_like(agree), fam)
            rows.append(dict(caps=cap, prompt=prompt, step_bin=sbin, family=fam, pairs=len(fs), tasks=fs.task_id.nunique(),
                             agreement=L.summarise(L.ratio(L.boot_sum(boot, agree, fam), d)).fmt(3),
                             pair_pearson=L.summarise(r).fmt(3), task_level_pearson=tl[fam][0],
                             mean_screen=tl[fam][2], mean_later=tl[fam][3],
                             readable=fs.task_id.nunique() >= MIN_TASKS_TO_READ))
        rows.append(dict(caps=cap, prompt=prompt, step_bin=sbin, family="pooled", pairs=len(sub), tasks=sub.task_id.nunique(),
                         agreement="", pair_pearson=L.summarise(A.weighted_family_mean(per_r, per_w)).fmt(3)
                         + " (family-weighted)", task_level_pearson=tl["pooled"][0], mean_screen=tl["pooled"][2],
                         mean_later=tl["pooled"][3], readable=sub.task_id.nunique() >= MIN_TASKS_TO_READ))
    return pd.DataFrame(rows)


def main() -> None:
    groups_path, attempts_dir, out, *prompt_tables = sys.argv[1:]
    caps = A.run_caps(attempts_dir)
    runs = run_table(attempts_dir, caps)
    g = pd.read_parquet(groups_path).merge(runs[["run", "cap", "task_set"]], on="run", how="left")
    assert g.cap.notna().all()
    elig = g[g.eligible].groupby("run").agg(eligible_groups=("task_id", "size"), max_step=("step", "max"))
    runs = runs.merge(elig, on="run", how="left")
    runs.to_csv(os.path.join(out, "run_provenance.csv"), index=False)
    print(runs.drop(columns=["run"]).assign(run=runs.run.str.replace("mochi-", "", regex=False))
          .set_index("run").to_markdown())
    print("\nDistinct harness values:", runs.harness_sha256_12.nunique())
    print("\nRuns by cap and task set:\n")
    print(runs.groupby(["cap", "task_set"]).size().to_markdown())

    k = prompt_keys(prompt_tables)
    pid = prompt_identity(k, runs, len(prompt_tables))
    pid.to_csv(os.path.join(out, "prompt_identity_by_family.csv"), index=False)
    print(f"\nPrompt identity from {len(prompt_tables)} prompt tables; (run, task) with two prompt keys: "
          f"{pid.attrs['task_run_with_two_prompts']}\n")
    print(pid.set_index("family").to_markdown())

    s1 = A.screen_groups(g).merge(k.drop_duplicates(["run", "task_id"]), on=["run", "task_id"], how="left")
    p = A.cross_run_pairs(s1, caps)
    ts = runs.set_index("run").task_set
    p["sets"] = np.where(ts.reindex(p.run_a).to_numpy() == ts.reindex(p.run_b).to_numpy(), "same task set",
                         "different task sets")
    pk = s1.set_index(["run", "task_id"]).pkey
    ka = pk.reindex(pd.MultiIndex.from_arrays([p.run_a, p.task_id])).to_numpy()
    kb = pk.reindex(pd.MultiIndex.from_arrays([p.run_b, p.task_id])).to_numpy()
    p["prompt"] = np.where(pd.isna(ka) | pd.isna(kb), "unknown", np.where(ka == kb, "same prompt",
                                                                          "different prompt"))
    t = cross_run_by_class(s1, p)
    t.to_csv(os.path.join(out, "cross_run_by_factor.csv"), index=False)
    print(f"\nPairs by class: {p.groupby(['caps', 'sets', 'prompt']).size().to_dict()}\n")
    print(t.drop(columns=["binomial_model_stable_share"]).set_index(["set", "family"]).to_markdown())

    d = decay_by_family(g, s1, k)
    d.to_csv(os.path.join(out, "screen_decay_by_family.csv"), index=False)
    print("\nDecay by family (other run):\n")
    print(d.set_index(["caps", "prompt", "step_bin", "family"]).to_markdown())


if __name__ == "__main__":
    main()
