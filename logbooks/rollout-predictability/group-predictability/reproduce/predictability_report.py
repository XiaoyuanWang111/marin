"""How predictable GRPO group outcomes are, from the `rollout_attempts` tables of FineStore rollout stores.

Input is one or more rollout stores in the FineStore layout (`<store>/rollout_attempts/*.parquet`, rows of
`finestore.rl.rollouts.RolloutAttempt`), read from a local directory or downloaded from a Hugging Face dataset at a
pinned revision. Output is one CSV per table and a REPORT.md built from the CSVs:

- counts.csv, class_shares.csv: what the tables hold; all-fail, mixed and all-pass shares by family and step;
- variance.csv: how the variance of a group's pass rate and of `mixed` splits into family, task and draw;
- curve.csv: the group-informative curve 1 - p^n - (1-p)^n against the measured share of mixed groups, per bin;
- screen.csv, screen_classes.csv: a k-attempt screen at step 1 against the task's group in another run;
- persistence.csv, persistence_auc.csv: whether a task mixed at one step is mixed again later in the same run.

The definitions are DEFINITIONS below; the report repeats them.

Usage:
  python -I predictability_report.py --attempts DIR --out DIR [--seed N] [--quick]
  python -I predictability_report.py --hf-dataset REPO --revision SHA --cache DIR --out DIR [--seed N] [--quick]
"""

import argparse
import dataclasses
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

logger = logging.getLogger("predictability_report")

ATTEMPTS_DIR_NAME = "rollout_attempts"
TASK_GRADING = "task_grading"
GRADED = "graded"
TRAIN = "train"
LEAF_COLUMNS = ["phase", "policy_step", "group_id", "repetition_index", "retry_index", "finished_at_ms", "task_id",
                "sampling_json", "input_row.identity", "grades.list.element.source", "grades.list.element.score",
                "outcome.status"]
GROUP_KEY = ["run", "task_id", "step", "group_id"]
MIN_LABELLED = 6
KS = (2, 4, 8)
MIN_PAIRED_TASKS = 40
MIN_CURVE_GROUPS = 100
REFERENCE_STEPS = 2
GAPS = (("1-4", 1, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20+", 20, None), ("5+", 5, None))
N_BOOT = 2000
N_BOOT_QUICK = 200
SOLVER_FAMILIES = ("contrastive_solver", "multi_solver")
HASH_SUFFIX = re.compile(r"[-_:][0-9a-f]{16,}$")
INDEX_SUFFIX = re.compile(r"[-_:]\d+$")
SOLVER_SUBTYPE = re.compile(r"^(?:contrastive_solver|multi_solver)/(.+?)_\d{8}_")
CHUNK_BYTES = 1 << 20
TASK_COUNT = "task ids with a labelled attempt"
TASK_SET_COUNT = "task ids labelled under two or more task-set identities (input_row.identity)"

DEFINITIONS = """\
- Run: one rollout store (the folder that holds `rollout_attempts/`). Only rows with phase `train` and a policy step
  are used.
- Attempt: the last retry (highest `retry_index`) of each repetition (run, `group_id`, `repetition_index`).
- Label: from the attempt's last grade whose source is `task_grading`, and only when `outcome.status` is `graded`:
  pass if its score is 1, fail if 0, partial otherwise. Other attempts have no label.
- Group: (run, `task_id`, `policy_step`, `group_id`) with at least one labelled attempt. Eligible: at least 6 pass or
  fail attempts. Mixed: at least one pass and one fail; otherwise all-pass or all-fail. Pass rate: passes over pass
  and fail attempts.
- Cap: `max_tokens` of the attempt's `sampling_json`, one per group.
- Family: `contrastive_solver` or `multi_solver` for task ids under those prefixes, otherwise the task id less a
  trailing hexadecimal hash of 16 or more characters and then less a trailing index. Subtype: the domain inside a
  solver task id.
- Screen group: for each run and task, the eligible step-1 group whose first labelled attempt finished first.
- Intervals: 2.5 and 97.5 percentiles over resamples of tasks (with replacement) inside each family."""


class Label(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"
    NONE = "none"


class State(StrEnum):
    ALL_FAIL = "all-fail"
    MIXED = "mixed"
    ALL_PASS = "all-pass"


@dataclass(frozen=True)
class AttemptTable:
    path: Path
    relative: str
    run: str


@dataclass(frozen=True)
class Source:
    description: str
    files: pd.DataFrame  # relative path, run, bytes, sha256


@dataclass(frozen=True)
class Tables:
    counts: pd.DataFrame
    class_shares: pd.DataFrame
    variance: pd.DataFrame
    curve: pd.DataFrame
    screen: pd.DataFrame
    screen_classes: pd.DataFrame
    persistence: pd.DataFrame
    persistence_auc: pd.DataFrame


@dataclass(frozen=True)
class TaskResample:
    """Resamples of tasks inside each family as integer weights per task; weight row 0 (all ones) is the estimate."""

    n_rows: int
    rows: dict[str, np.ndarray]
    codes: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]


# ---------------------------------------------------------------------------------------------------- input


def is_attempt_table(path: PurePosixPath) -> bool:
    return path.suffix == ".parquet" and path.parent.name == ATTEMPTS_DIR_NAME


def attempt_table(root: Path, path: Path) -> AttemptTable:
    rel = PurePosixPath(path.relative_to(root).as_posix())
    return AttemptTable(path, str(rel), str(rel.parent.parent))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def source_files(tables: list[AttemptTable]) -> pd.DataFrame:
    return pd.DataFrame([dict(path=t.relative, run=t.run, bytes=t.path.stat().st_size, sha256=file_sha256(t.path))
                         for t in tables])


def local_attempt_tables(root: Path) -> tuple[Source, list[AttemptTable]]:
    tables = [attempt_table(root, p) for p in sorted(root.rglob("*.parquet"))
              if is_attempt_table(PurePosixPath(p.relative_to(root).as_posix()))]
    if not tables:
        raise ValueError(f"no {ATTEMPTS_DIR_NAME}/*.parquet under the input directory")
    return Source("a local directory", source_files(tables)), tables


def fetch_attempt_tables(repo: str, revision: str, cache: Path) -> tuple[Source, list[AttemptTable]]:
    """Download the attempt tables of one revision of a Hub dataset; check each file's size and sha256."""
    from huggingface_hub import HfApi, RepoFile, hf_hub_download  # noqa: PLC0415 (optional, needed only here)

    api = HfApi()
    commit = api.dataset_info(repo, revision=revision).sha
    entries = sorted((e for e in api.list_repo_tree(repo, repo_type="dataset", revision=commit, recursive=True)
                      if isinstance(e, RepoFile) and is_attempt_table(PurePosixPath(e.path))), key=lambda e: e.path)
    if not entries:
        raise ValueError(f"{repo}@{commit} has no {ATTEMPTS_DIR_NAME}/*.parquet")
    tables = []
    for e in entries:
        if e.lfs is None:
            raise ValueError(f"{e.path} has no LFS sha256 on the Hub")
        local = Path(hf_hub_download(repo, e.path, repo_type="dataset", revision=commit, local_dir=cache))
        if local.stat().st_size != e.size or file_sha256(local) != e.lfs.sha256:
            raise ValueError(f"{e.path}: size or sha256 differs from the Hub's")
        tables.append(attempt_table(cache, local))
        logger.info("fetched and checked %s", e.path)
    return Source(f"`{repo}` at revision `{commit}`; sizes and sha256 checked against the Hub",
                  source_files(tables)), tables


def struct_field(arr: pa.StructArray, name: str) -> pa.Array:
    return arr.flatten()[arr.type.get_field_index(name)]  # flatten() carries the struct's own nulls to the child


def read_attempts(table: AttemptTable) -> pd.DataFrame:
    t = pq.ParquetFile(table.path).read(columns=LEAF_COLUMNS)
    grades = t.column("grades").combine_chunks()
    elements = pc.list_flatten(grades)
    parent = pc.list_parent_indices(grades).to_numpy()
    is_task_grade = pc.equal(struct_field(elements, "source"), TASK_GRADING).fill_null(False).to_numpy(
        zero_copy_only=False)
    score = struct_field(elements, "score").to_numpy(zero_copy_only=False)
    idx = np.flatnonzero(is_task_grade)
    last = np.diff(parent[idx], append=-1) != 0  # last task_grading grade of each row
    task_score = np.full(t.num_rows, np.nan)
    task_score[parent[idx][last]] = score[idx][last]
    status = struct_field(t.column("outcome").combine_chunks(), "status")
    graded = pc.equal(status, GRADED).fill_null(False).to_numpy(zero_copy_only=False)
    label = np.select([~graded | np.isnan(task_score), task_score == 1.0, task_score == 0.0],
                      [Label.NONE, Label.PASS, Label.FAIL], Label.PARTIAL)
    sampling = t.column("sampling_json").combine_chunks().dictionary_encode()
    caps = np.array([json.loads(s)["max_tokens"] for s in sampling.dictionary.to_pylist()], dtype=np.int64)
    out = t.select(["phase", "policy_step", "group_id", "repetition_index", "retry_index", "finished_at_ms",
                    "task_id"]).to_pandas()
    return out.assign(run=table.run, status=status.to_pandas(), label=label,
                      cap=caps[sampling.indices.to_numpy()],
                      identity=struct_field(t.column("input_row").combine_chunks(), "identity").to_pandas())


# ---------------------------------------------------------------------------------------------------- groups


def family_of(task_id: str) -> str:
    for prefix in SOLVER_FAMILIES:
        if task_id.startswith(prefix + "/"):
            return prefix
    return INDEX_SUFFIX.sub("", HASH_SUFFIX.sub("", task_id))


def subtype_of(task_id: str) -> str | None:
    m = SOLVER_SUBTYPE.match(task_id)
    return m.group(1) if m else None


def labelled_attempts(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """The labelled last retries of the rows in phase train with a policy step, and counts of the rows."""
    used = ((raw.phase == TRAIN) & raw.policy_step.notna()).to_numpy()
    key = ["run", "group_id", "repetition_index"]
    k = raw.loc[used, [*key, "retry_index", "label"]].sort_values([*key, "retry_index"], kind="stable")
    is_last = ~k.duplicated(key, keep="last").to_numpy()
    has_label = (k.label != Label.NONE).to_numpy()
    labelled = raw.loc[k.index[is_last & has_label]].rename(columns={"policy_step": "step"})
    labelled = labelled.assign(step=labelled.step.astype(np.int64)).reset_index(drop=True)
    counts = [("runs", raw.run[used].nunique()), ("attempt rows", len(raw)),
              ("rows not in phase train or without a policy step", int((~used).sum()))]
    statuses = raw.status[used].value_counts().sort_index()
    counts += [(f"rows with outcome status {s}", int(n)) for s, n in statuses.items()]
    counts += [("repetitions (last retries)", int(is_last.sum()))]
    counts += [(f"attempts labelled {lab}", int((labelled.label == lab).sum()))
               for lab in (Label.PASS, Label.FAIL, Label.PARTIAL)]
    counts += [("repetitions with a label on an earlier retry only",
                len(k[has_label].drop_duplicates(key)) - len(labelled))]
    return labelled, counts


def group_table(a: pd.DataFrame) -> pd.DataFrame:
    """One row per group of labelled attempts, with the pass count among its first k pass or fail attempts."""
    g = a.assign(p=a.label == Label.PASS, f=a.label == Label.FAIL, q=a.label == Label.PARTIAL).groupby(
        GROUP_KEY, sort=False).agg(n_pass=("p", "sum"), n_fail=("f", "sum"), n_partial=("q", "sum"),
                                   first_finish_ms=("finished_at_ms", "min"), cap=("cap", "first"),
                                   caps=("cap", "nunique")).reset_index()
    if (g.caps > 1).any():
        raise ValueError(f"{int((g.caps > 1).sum())} groups have attempts at more than one cap")
    g["n_pf"] = g.n_pass + g.n_fail
    g["eligible"] = g.n_pf >= MIN_LABELLED
    g["mixed"] = (g.n_pass > 0) & (g.n_fail > 0)
    g["state"] = np.select([g.mixed, g.n_fail == 0], [State.MIXED, State.ALL_PASS], State.ALL_FAIL)
    g["pass_rate"] = g.n_pass / g.n_pf.where(g.n_pf > 0)
    tasks = g.task_id.unique()
    g["family"] = g.task_id.map(dict(zip(tasks, map(family_of, tasks), strict=True)))
    g["subtype"] = g.task_id.map(dict(zip(tasks, map(subtype_of, tasks), strict=True)))
    pf = a[a.label.isin([Label.PASS, Label.FAIL])].sort_values([*GROUP_KEY, "repetition_index"], kind="stable")
    rank = pf.groupby(GROUP_KEY, sort=False).cumcount().to_numpy()
    for k in KS:
        first = pf[rank < k].assign(p=lambda x: x.label == Label.PASS).groupby(GROUP_KEY).agg(
            **{f"s{k}": ("p", "sum"), f"n{k}": ("p", "size")}).reset_index()
        g = g.merge(first, on=GROUP_KEY, how="left")
        g[[f"s{k}", f"n{k}"]] = g[[f"s{k}", f"n{k}"]].fillna(0).astype(np.int64)
    return g.drop(columns="caps")


def screen_groups(groups: pd.DataFrame) -> pd.DataFrame:
    e = groups[groups.eligible & (groups.step == 1)]
    return e.sort_values(["first_finish_ms", "group_id"], kind="stable").drop_duplicates(
        ["run", "task_id"]).reset_index(drop=True)


def screen_pairs(screens: pd.DataFrame) -> pd.DataFrame:
    """Ordered pairs (run A, run B) of one task's screen groups at equal caps; each task weighs 1 under w_task."""
    cols = ["run", "task_id", "family", "cap", "state"] + [f"{c}{k}" for k in KS for c in "sn"]
    p = screens[cols].merge(screens[["run", "task_id", "cap", "state"]], on=["task_id", "cap"], suffixes=("_a", "_b"))
    p = p[p.run_a != p.run_b].reset_index(drop=True)
    p["w_task"] = 1.0 / p.groupby("task_id").task_id.transform("size")
    p["w_pair"] = 1.0
    return p


def persistence_pairs(groups: pd.DataFrame) -> pd.DataFrame:
    """Ordered pairs of one task's eligible groups in one run at steps s1 < s2, with the family's share at s2.

    The reference share is the mixed share of the family's eligible groups in that run at steps within 2 of s2.
    """
    e = groups.loc[groups.eligible, ["run", "task_id", "family", "step", "state", "mixed"]]
    c = e.groupby(["run", "family", "step"]).agg(n=("mixed", "size"), m=("mixed", "sum")).reset_index()
    near = c.merge(c, on=["run", "family"], suffixes=("", "_near"))
    near = near[(near.step - near.step_near).abs() <= REFERENCE_STEPS]
    ref = near.groupby(["run", "family", "step"]).agg(n=("n_near", "sum"), m=("m_near", "sum")).reset_index()
    ref = ref.assign(ref2=ref.m / ref.n)[["run", "family", "step", "ref2"]].rename(columns={"step": "step2"})
    p = e.merge(e, on=["run", "task_id", "family"], suffixes=("1", "2"))
    p = p[p.step1 < p.step2].merge(ref, on=["run", "family", "step2"])
    return p.assign(gap=p.step2 - p.step1).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------- resampling


def family_seed(family: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{family}".encode()).digest()[:8], "big") % 2**32


def task_resample(families: pd.Series, tasks: pd.Series, n_boot: int, seed: int) -> TaskResample:
    families, tasks = np.asarray(families, dtype=object), np.asarray(tasks, dtype=object)
    rows, codes, weights = {}, {}, {}
    for fam in sorted(set(families.tolist())):
        idx = np.flatnonzero(families == fam)
        uniq, inv = np.unique(tasks[idx], return_inverse=True)
        rng = np.random.default_rng(family_seed(fam, seed))
        w = np.ones((n_boot + 1, len(uniq)))
        w[1:] = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot)
        rows[fam], codes[fam], weights[fam] = idx, inv.ravel(), w
    return TaskResample(n_boot + 1, rows, codes, weights)


def resampled_total(r: TaskResample, values, families) -> np.ndarray:
    """Sum of the values of the families' rows under every weight row."""
    values = np.asarray(values, float)
    out = np.zeros(r.n_rows)
    for fam in families:
        if fam in r.rows:
            per_task = np.bincount(r.codes[fam], weights=values[r.rows[fam]], minlength=r.weights[fam].shape[1])
            out = out + r.weights[fam] @ per_task
    return out


def ratio(num, den) -> np.ndarray:
    num, den = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def interval(name: str, values: np.ndarray) -> dict[str, float]:
    reps = values[1:][np.isfinite(values[1:])]
    lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) else (np.nan, np.nan)
    return {name: float(values[0]), f"{name}_lo": float(lo), f"{name}_hi": float(hi)}


def auc_parts(r: TaskResample, score: np.ndarray, target: np.ndarray, families) -> tuple[np.ndarray, np.ndarray]:
    """Concordance numerator and pair count of a 0/1 score for a 0/1 target; ties count half."""
    p1, n1, p0, n0 = (resampled_total(r, s * y, families)
                      for s, y in ((score, target), (score, 1 - target), (1 - score, target), (1 - score, 1 - target)))
    return p1 * n0 + 0.5 * (p1 * n1 + p0 * n0), (p1 + p0) * (n1 + n0)


# ---------------------------------------------------------------------------------------------------- tables


def counts_table(attempt_counts: list[tuple[str, int]], labelled: pd.DataFrame, groups: pd.DataFrame,
                 screens: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    e = groups[groups.eligible]
    by_task = labelled.groupby("task_id")
    caps, task_sets = by_task.cap.nunique(), by_task.identity.nunique()
    rows = [
        *attempt_counts,
        ("labelled groups", len(groups)),
        ("eligible groups", len(e)),
        ("eligible groups with 8 pass or fail attempts", int((e.n_pf == 8).sum())),
        ("tasks with an eligible group", e.task_id.nunique()),
        ("eligible groups at step 1", int((e.step == 1).sum())),
        ("screen groups", len(screens)),
        ("screen groups with fewer than 8 pass or fail attempts", int((screens.n_pf < 8).sum())),
        ("same-cap ordered screen pairs", len(pairs)),
        ("tasks in same-cap screen pairs", pairs.task_id.nunique()),
        (TASK_COUNT, len(caps)),
        ("task ids with a labelled attempt at two or more caps", int((caps > 1).sum())),
        (TASK_SET_COUNT, int((task_sets > 1).sum())),
    ]
    return pd.DataFrame(rows, columns=["count", "value"])


def class_share_table(groups: pd.DataFrame) -> pd.DataFrame:
    e = groups[groups.eligible]
    rows = []
    for scope, d in (("all steps", e), ("step 1", e[e.step == 1]), ("steps 2+", e[e.step >= 2])):
        for name, x in [("pooled", d), *d.groupby("family")]:
            rows.append(dict(scope=scope, family=name, groups=len(x), tasks=x.task_id.nunique(), runs=x.run.nunique(),
                             **{s.value: float((x.state == s).mean()) for s in State},
                             mean_pass_rate=float(x.pass_rate.mean())))
    return pd.DataFrame(rows)


def variance_table(screens: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Method of moments on screen groups, each group weight 1. A unit is (task id, cap).

    total V: variance over all groups; family F: variance of the family means; draw D: pooled within-unit variance
    of units with two or more groups (sum of squares over degrees of freedom); task T = (V - F) - D. For the pass
    rate the binomial draw variance, the mean of x(1 - x)/(n - 1), is given beside D.
    """
    r = task_resample(screens.family, screens.task_id, n_boot, seed)
    fams = sorted(r.rows)
    sub = screens.assign(unit=screens.task_id + "|" + screens.cap.astype(str))
    size = sub.groupby("unit").unit.transform("size").to_numpy()
    repeated, none = size >= 2, np.full(r.n_rows, np.nan)
    rows = []
    for value in ("pass_rate", "mixed"):
        v = sub[value].to_numpy(float)
        dev = v - sub.assign(v=v).groupby("unit").v.transform("mean").to_numpy()
        parts = [np.ones_like(v), v, v * v, np.where(repeated, dev**2, 0.0), np.where(repeated, (size - 1) / size, 0.0),
                 v * (1 - v) / (sub.n_pf.to_numpy() - 1)]
        per = {f: [resampled_total(r, x, [f]) for x in parts] for f in fams}
        for name, fs in [("pooled", fams)] + [(f, [f]) for f in fams]:
            n, sx, sxx, ssw, dof, bn = (sum((per[f][i] for f in fs), np.zeros(r.n_rows)) for i in range(len(parts)))
            total = ratio(sxx, n) - ratio(sx, n) ** 2
            within = ratio(sum((per[f][2] - ratio(per[f][1] ** 2, per[f][0]) for f in fs), np.zeros(r.n_rows)), n)
            draw = ratio(ssw, dof)
            x = sub[sub.family.isin(fs)]
            rows.append(dict(value=value, family=name, groups=len(x), tasks=x.task_id.nunique(),
                             units_with_repeats=int((x.groupby("unit").size() >= 2).sum()), total_variance=total[0],
                             **interval("family_share", ratio(total - within, total) if name == "pooled" else none),
                             **interval("task_share", ratio(within - draw, total)),
                             **interval("draw_share", ratio(draw, total)),
                             **interval("binomial_draw_share",
                                        ratio(ratio(bn, n), total) if value == "pass_rate" else none)))
    return pd.DataFrame(rows)


def informative_curve(p, n):
    return 1.0 - p**n - (1.0 - p) ** n


def curve_table(groups: pd.DataFrame) -> pd.DataFrame:
    """Per bin (pooled, family, family x subtype; bins of at least 100 eligible groups), at all steps and at step 1.

    curve_at_bin_rate: the curve at the bin's pooled pass rate, averaged over its groups' own n. curve_over_tasks:
    the curve at each task's own pass rate in the scope (a task is a task id at one cap), averaged over the groups.
    """
    e = groups[groups.eligible]
    rows = []
    for scope, d in (("all steps", e), ("step 1", e[e.step == 1])):
        by_task = d.groupby(["task_id", "cap"])
        d = d.assign(task_rate=by_task.n_pass.transform("sum") / by_task.n_pf.transform("sum"))
        bins = [("pooled", "all", d)] + [("family", f, x) for f, x in d.groupby("family")]
        bins += [("subtype", f"{f} / {s}", x) for (f, s), x in d[d.subtype.notna()].groupby(["family", "subtype"])]
        for level, name, x in bins:
            if len(x) < MIN_CURVE_GROUPS:
                continue
            n = x.n_pf.to_numpy(float)
            p = x.n_pass.sum() / n.sum()
            rows.append(dict(scope=scope, level=level, bin=name, groups=len(x), tasks=x.task_id.nunique(),
                             pass_rate=p, curve_at_bin_rate=float(informative_curve(p, n).mean()),
                             mixed_share=float(x.mixed.mean()),
                             curve_over_tasks=float(informative_curve(x.task_rate.to_numpy(), n).mean()),
                             mean_n=float(n.mean())))
    return pd.DataFrame(rows)


def pair_scopes(p: pd.DataFrame) -> list[tuple[str, list[str]]]:
    tasks = p.groupby("family").task_id.nunique()
    return [("pooled", sorted(tasks.index))] + [(f, [f]) for f in sorted(tasks.index) if tasks[f] >= MIN_PAIRED_TASKS]


def screen_tables(p: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rule R_k keeps a task if its first k attempts in run A are neither all pass nor all fail; the target is the
    state of the task's screen group in run B. B's state given A's 8-attempt state is the second table."""
    r = task_resample(p.family, p.task_id, n_boot, seed)
    y = (p.state_b == State.MIXED).to_numpy(float)
    class_a = np.select([p.s8 == 0, p.s8 == p.n8], [State.ALL_FAIL, State.ALL_PASS], State.MIXED)
    rows, class_rows = [], []
    for weighting in ("task", "pair"):
        w = p[f"w_{weighting}"].to_numpy(float)
        for name, fams in pair_scopes(p):
            inside = p.family.isin(fams).to_numpy()
            for k in KS:
                keep = ((p[f"s{k}"] > 0) & (p[f"s{k}"] < p[f"n{k}"])).to_numpy(float)
                tot, kept, mix, kept_mix = (resampled_total(r, v, fams) for v in (w, w * keep, w * y, w * keep * y))
                rows.append(dict(weighting=weighting, family=name, rule=f"R_{k}", pairs=int(inside.sum()),
                                 tasks=p[inside].task_id.nunique(),
                                 screens_with_fewer_than_k=int((p[inside][f"n{k}"] < k).sum()),
                                 **interval("kept_share", ratio(kept, tot)), **interval("mixed_share", ratio(mix, tot)),
                                 **interval("mixed_share_if_kept", ratio(kept_mix, kept)),
                                 **interval("share_of_mixed_kept", ratio(kept_mix, mix)),
                                 **interval("mixed_share_if_dropped", ratio(mix - kept_mix, tot - kept))))
            for ca in State:
                m = (class_a == ca).astype(float)
                den = resampled_total(r, w * m, fams)
                row = dict(weighting=weighting, family=name, state_a=ca.value, pairs=int((m * inside).sum()),
                           tasks=p[(m == 1) & inside].task_id.nunique())
                for cb in State:
                    num = resampled_total(r, w * m * (p.state_b == cb).to_numpy(float), fams)
                    row |= interval(f"b_{cb.value}", ratio(num, den))
                class_rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def persistence_tables(p: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed over expected mixed at s2 by the state at s1, and the AUC of "mixed at s1" for "mixed at s2"
    inside families (pooled by adding the families' numerators and pair counts)."""
    r = task_resample(p.family, p.task_id, n_boot, seed)
    fams = sorted(r.rows)
    mixed2, ref2 = p.mixed2.to_numpy(float), p.ref2.to_numpy(float)
    rows, auc_rows = [], []
    for label, lo, hi in GAPS:
        in_gap = ((p.gap >= lo) & (p.gap <= (hi if hi is not None else np.inf))).to_numpy()
        for state in (State.MIXED, State.ALL_PASS, State.ALL_FAIL):
            sel = (in_gap & (p.state1 == state).to_numpy()).astype(float)
            for name, fs in [("pooled", fams)] + [(f, [f]) for f in fams]:
                cnt = resampled_total(r, sel, fs)
                if cnt[0] == 0:
                    continue
                num, den = resampled_total(r, sel * mixed2, fs), resampled_total(r, sel * ref2, fs)
                x = p[(sel == 1) & p.family.isin(fs).to_numpy()]
                rows.append(dict(gap=label, state1=state.value, family=name, pairs=int(cnt[0]),
                                 tasks=x.task_id.nunique(), runs=x.run.nunique(), mixed_share_s2=num[0] / cnt[0],
                                 reference_share=den[0] / cnt[0], **interval("ratio", ratio(num, den))))
        sub = p[in_gap]
        if sub.empty:
            continue
        rs = task_resample(sub.family, sub.task_id, n_boot, seed)
        score, target = (sub.state1 == State.MIXED).to_numpy(float), sub.mixed2.to_numpy(float)
        parts = {f: auc_parts(rs, score, target, [f]) for f in sorted(rs.rows)}
        for name, fs in [("pooled", sorted(rs.rows))] + [(f, [f]) for f in sorted(rs.rows)]:
            x = sub[sub.family.isin(fs)]
            num, den = sum(parts[f][0] for f in fs), sum(parts[f][1] for f in fs)
            auc_rows.append(dict(gap=label, family=name, pairs=len(x), tasks=x.task_id.nunique(), runs=x.run.nunique(),
                                 **interval("auc", ratio(num, den))))
    return pd.DataFrame(rows), pd.DataFrame(auc_rows)


def analyse(raw: pd.DataFrame, n_boot: int, seed: int) -> Tables:
    logger.info("read %d attempt rows", len(raw))
    labelled, attempt_counts = labelled_attempts(raw)
    del raw  # every later step reads only the labelled attempts; free the full table
    groups = group_table(labelled)
    screens = screen_groups(groups)
    pairs = screen_pairs(screens)
    screen, classes = screen_tables(pairs, n_boot, seed)
    persistence, auc = persistence_tables(persistence_pairs(groups), n_boot, seed)
    return Tables(counts_table(attempt_counts, labelled, groups, screens, pairs), class_share_table(groups),
                  variance_table(screens, n_boot, seed), curve_table(groups), screen, classes, persistence, auc)


# ---------------------------------------------------------------------------------------------------- report


def cell(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return "n/a" if not np.isfinite(v) else f"{v:.3f}"


def with_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Columns x, x_lo, x_hi become one column "x [lo, hi]"."""
    out = df.copy()
    for name in [c[:-3] for c in df.columns if c.endswith("_lo") and f"{c[:-3]}_hi" in df.columns]:
        out[name] = [cell(v) if not np.isfinite(lo) else f"{cell(v)} [{cell(lo)}, {cell(hi)}]"
                     for v, lo, hi in zip(df[name], df[f"{name}_lo"], df[f"{name}_hi"], strict=True)]
        out = out.drop(columns=[f"{name}_lo", f"{name}_hi"])
    return out


def markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "No rows."
    df = with_intervals(df)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def read_table(path: Path) -> pd.DataFrame:
    if path.read_text().strip() == "":  # a table without rows is written as an empty line
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def report_text(out: Path, source: Source, n_boot: int, seed: int) -> str:
    t = {f.name: read_table(out / f"{f.name}.csv") for f in dataclasses.fields(Tables)}
    counts = dict(zip(t["counts"]["count"], t["counts"]["value"], strict=True))
    return "\n\n".join([
        "# Predictability of GRPO group outcomes from rollout-attempt tables",
        f"Source: {source.description}; {len(source.files)} attempt tables, {int(source.files.bytes.sum()):,} bytes "
        f"(`inputs.csv` gives each file's sha256). Intervals: {n_boot:,} resamples of tasks inside families, seed "
        f"{seed}. Every number below is read from the CSV files beside this report.",
        "## Definitions", DEFINITIONS,
        "Keying: a task is its `task_id`, and two runs' groups of a task are compared only at equal caps. The attempt "
        "tables hold no prompt text, so where a task set's versions give one task id different prompts, both count "
        f"as one task here: {counts[TASK_SET_COUNT]:,} of the {counts[TASK_COUNT]:,} task ids with a labelled "
        "attempt were labelled under two or more task-set identities, and only the conversation tables can tell "
        "whether their prompts differ.",
        "## Counts (`counts.csv`)", markdown(t["counts"]),
        "## Group states by family (`class_shares.csv`)", markdown(t["class_shares"]),
        "## Variance of the pass rate and of `mixed` over screen groups (`variance.csv`)",
        "Shares of the total variance: family, task inside family, and draw (run to run at one cap, with sampling). "
        "Inside a family the task and draw shares add to 1.",
        markdown(t["variance"]),
        "## Group-informative curve against the measured mixed share (`curve.csv`)",
        "Bins with at least 100 eligible groups. `curve_at_bin_rate`: the curve at the bin's pooled pass rate, "
        "averaged over the bin's groups with each group's own n. `curve_over_tasks`: the curve at each task's own pass "
        "rate in the scope (a task id at one cap), averaged over the same groups.", markdown(t["curve"]),
        "## Cross-run screen at step 1 (`screen.csv`, `screen_classes.csv`)",
        "R_k keeps a task when its first k attempts in run A are neither all pass nor all fail; the target is the "
        "state of the task's screen group in another run B at the same cap. Weighting `task` gives each task weight 1 "
        "spread over its ordered pairs; `pair` gives each pair weight 1. Families with at least 40 paired tasks.",
        markdown(t["screen"]), "State in run B given the state of the first 8 attempts in run A:",
        markdown(t["screen_classes"]),
        "## Persistence inside a run (`persistence.csv`, `persistence_auc.csv`)",
        "Pairs of one task's eligible groups in one run at steps s1 < s2, by gap s2 - s1 and state at s1. Ratio: the "
        "share of mixed groups at s2 over the family's mixed share in that run at steps within 2 of s2.",
        markdown(t["persistence"]), "AUC of \"mixed at s1\" for \"mixed at s2\", inside families:",
        markdown(t["persistence_auc"]),
        "## Not covered",
        "Posterior screening rules (P_k), the decay of a screen over later steps, models that predict a task's pass "
        "rate from its prompt, and token counts are not computed here.",
    ]) + "\n"


def write_outputs(tables: Tables, source: Source, out: Path, n_boot: int, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    source.files.to_csv(out / "inputs.csv", index=False)
    for f in dataclasses.fields(Tables):
        getattr(tables, f.name).to_csv(out / f"{f.name}.csv", index=False)
    (out / "REPORT.md").write_text(report_text(out, source, n_boot, seed))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--attempts", type=Path, help="directory searched for rollout_attempts/*.parquet")
    where.add_argument("--hf-dataset", help="Hugging Face dataset repo id")
    parser.add_argument("--revision", help="dataset revision (commit sha); required with --hf-dataset")
    parser.add_argument("--cache", type=Path, help="download directory; required with --hf-dataset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help=f"{N_BOOT_QUICK} resamples instead of {N_BOOT}")
    args = parser.parse_args(argv)
    if args.hf_dataset and (args.revision is None or args.cache is None):
        parser.error("--hf-dataset needs --revision and --cache")
    return args


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logger.setLevel(logging.INFO)  # this script's progress only, not every HTTP request of the Hub client
    args = parse_args(argv)
    n_boot = N_BOOT_QUICK if args.quick else N_BOOT
    if args.hf_dataset:
        source, files = fetch_attempt_tables(args.hf_dataset, args.revision, args.cache)
    else:
        source, files = local_attempt_tables(args.attempts)
    tables = analyse(pd.concat([read_attempts(f) for f in files], ignore_index=True), n_boot, args.seed)
    write_outputs(tables, source, args.out, n_boot, args.seed)
    logger.info("wrote %s", args.out / "REPORT.md")


if __name__ == "__main__":
    main()
