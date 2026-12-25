# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report how predictable informative GRPO groups are from the stored training attempts of RL runs.

A group (one prompt's samples at one policy step) is informative when its rewards are not all equal, as in SkyRL's
``curriculum.py``. Input is FineStore record roots (``run_records_root`` of a run's export root) or a directory of
exported ``rollout_attempts/*.parquet`` tables. Output is one CSV per table and a REPORT.md built from the CSVs.

    uv run python -m experiments.post_training.informative_groups --records URI --informative reward --out DIR
"""

import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, GraderSource, GradeStatus

logger = logging.getLogger(__name__)

TRAIN = "train"
ID_COLUMNS = ["attempt_id", "policy_step", "group_id", "repetition_index", "retry_index", "finished_at_ms", "task_id"]
ATTEMPT_COLUMNS = [*ID_COLUMNS, "sampling_json", "input_row", "grades", "outcome"]
# Exported tables are read by leaf so that grader process output is never loaded.
EXPORTED_LEAVES = ["phase", *ID_COLUMNS, "sampling_json", "input_row.identity", "grades.list.element.source"]
EXPORTED_LEAVES += ["grades.list.element.score", "outcome.status", "outcome.reward"]
GROUP_KEY = ["run", "attempt_id", "group_id", "task_id", "step"]
# This report's definitions: a group is classified from 6 of its 8 samples (n_samples_per_prompt in
# mochi_loop_judge.py), and screens read 2, 4 (data-short's answers per prompt in finestore.rl.rl_progress) or 8.
MIN_ATTEMPTS = 6
KS = (2, 4, 8)
# Reporting floors of this report: screen rows for sources with 40 paired tasks, curve bins of 100 groups.
MIN_PAIRED_TASKS = 40
MIN_CURVE_GROUPS = 100
REFERENCE_STEPS = 2
GAPS = (("1-4", 1, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20+", 20, None), ("5+", 5, None))
RESAMPLES = 2000
Counts = list[tuple[str, int]]  # lines of counts.csv


class InformativeRule(StrEnum):
    """Which attempts of a group count, and the value whose spread makes the group informative."""

    TASK_GRADE = "task-grade"
    REWARD = "reward"


class Label(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"
    NONE = "none"


class State(StrEnum):
    ALL_FAIL = "all-fail"
    INFORMATIVE = "informative"
    ALL_PASS = "all-pass"


RULE_TEXT = {
    InformativeRule.TASK_GRADE: (
        "an attempt is read when `outcome.status` is `graded` and it has a `task_grading` grade, labelled by the "
        "last one: pass if its score is 1 (value 1), fail if 0 (value 0), else partial (read, not counted)."
    ),
    InformativeRule.REWARD: "an attempt is read and counted when it has an `outcome.reward`, which is its value.",
}
DEFINITIONS = """\
- Run: one record root or exported store, phase `train` only. Attempt: the last retry of each repetition
  (`attempt_id`, `group_id`, `repetition_index`); {rule}
- Group: (`attempt_id`, `group_id`) with a read attempt. Eligible: at least 6 counted attempts. Informative: their
  values are not all equal; otherwise all-pass if the value is positive, else all-fail. Pass rate: the share of
  positive values, as `curriculum.py` counts solved samples.
- Cap: `max_tokens` of the attempt's `sampling_json`. Source: the task id before its first `/`, or without one,
  before its last `-`. Subtype: the part after the `/`, before its first `_`.
- Screen group: per run and task, the eligible step-1 group whose first read attempt finished first.
- Intervals: 2.5 and 97.5 percentiles over resamples of tasks, with replacement, inside each source."""


@dataclass(frozen=True)
class Input:
    run: str
    location: str
    version: str  # the view's commit id, or the exported file's sha256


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
    """Integer task weights per resample inside each source; weight row 0 (all ones) is the estimate."""

    n_rows: int
    rows: dict[str, np.ndarray]
    codes: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]


def record_attempts(root: str) -> tuple[Input, pa.Table]:
    view = ReadView(root)
    table = view.scan(ROLLOUT_ATTEMPTS_TABLE, columns=ATTEMPT_COLUMNS, where=[("phase", "==", TRAIN)])
    if table is None or view.token is None:
        raise ValueError(f"{root} has no {ROLLOUT_ATTEMPTS_TABLE} table")
    return Input(root, root, view.token.commit_id), table


def exported_attempts(directory: Path) -> list[tuple[Input, pa.Table]]:
    paths = sorted(p for p in directory.rglob("*.parquet") if p.parent.name == ROLLOUT_ATTEMPTS_TABLE)
    if not paths:
        raise ValueError(f"no {ROLLOUT_ATTEMPTS_TABLE}/*.parquet under {directory}")
    out = []
    for path in paths:
        with pq.ParquetFile(path) as parquet:  # Parquet column paths do not depend on the list field's Arrow name
            table = parquet.read(columns=EXPORTED_LEAVES)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        relative = path.relative_to(directory)
        source = Input(relative.parent.parent.as_posix(), relative.as_posix(), digest)
        out.append((source, table.filter(pc.equal(table["phase"], TRAIN))))
    return out


def attempt_frame(run: str, table: pa.Table) -> pd.DataFrame:
    """One row per stored attempt with its label, stored reward and response cap."""
    if table["policy_step"].null_count:
        raise ValueError(f"{run} has training attempts without a policy step")
    grades = table["grades"].combine_chunks()
    elements = pc.list_flatten(grades)
    parent = pc.list_parent_indices(grades).to_numpy()
    by_task = pc.equal(pc.struct_field(elements, "source"), GraderSource.TASK_GRADING).fill_null(False)
    idx = np.flatnonzero(by_task.to_numpy(zero_copy_only=False))
    last = np.diff(parent[idx], append=-1) != 0  # the last task_grading grade of each row
    task_score = np.full(table.num_rows, np.nan)
    task_score[parent[idx][last]] = pc.struct_field(elements, "score").to_numpy(zero_copy_only=False)[idx][last]
    status = pc.struct_field(table["outcome"], "status")
    graded = pc.equal(status, GradeStatus.GRADED).fill_null(False).to_numpy()
    label = np.select(
        [~graded | np.isnan(task_score), task_score == 1.0, task_score == 0.0],
        [Label.NONE, Label.PASS, Label.FAIL],
        Label.PARTIAL,
    )
    sampling = table["sampling_json"].combine_chunks().dictionary_encode()
    caps = np.array([json.loads(s)["max_tokens"] for s in sampling.dictionary.to_pylist()], dtype=np.int64)
    return (
        table.select(ID_COLUMNS)
        .to_pandas()
        .rename(columns={"policy_step": "step"})
        .assign(
            run=run,
            status=status.to_pandas(),
            label=label,
            reward=pc.struct_field(table["outcome"], "reward").to_numpy(),
            cap=caps[sampling.indices.to_numpy()],
            identity=pc.struct_field(table["input_row"], "identity").to_pandas(),
        )
    )


def read_attempts(raw: pd.DataFrame, rule: InformativeRule) -> tuple[pd.DataFrame, Counts]:
    """The last retries the rule reads, with their value (NaN when read but not counted), and counts of the rows."""
    key = ["run", "attempt_id", "group_id", "repetition_index"]
    order = raw.sort_values(["run", "group_id", "repetition_index", "retry_index"], kind="stable")
    is_last = ~order.duplicated(key, keep="last").to_numpy()
    if rule is InformativeRule.TASK_GRADE:
        value = order.label.map({Label.PASS: 1.0, Label.FAIL: 0.0})
        read = (order.label != Label.NONE).to_numpy()
    else:
        value, read = order.reward, order.reward.notna().to_numpy()
    attempts = order[is_last & read].assign(value=value[is_last & read]).reset_index(drop=True)
    counts = [("runs", raw.run.nunique()), ("training attempt rows", len(raw))]
    counts += [(f"rows with outcome status {s}", int(n)) for s, n in raw.status.value_counts().sort_index().items()]
    counts += [("repetitions (last retries)", int(is_last.sum()))]
    counts += [(f"attempts labelled {x}", int((order.label[is_last] == x).sum())) for x in ("pass", "fail", "partial")]
    counts += [("attempts with a stored reward", int(order.reward[is_last].notna().sum()))]
    counts += [("repetitions read on an earlier retry only", len(order[read].drop_duplicates(key)) - len(attempts))]
    return attempts, counts


def source_of(task_id: str) -> str:
    head, slash, _ = task_id.partition("/")
    return head if slash else task_id.rsplit("-", 1)[0]


def subtype_of(task_id: str) -> str | None:
    _, slash, rest = task_id.partition("/")
    return rest.partition("_")[0] if slash else None


def counted_state(counted: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Per group: the number of counted attempts, the positive ones, and the state their values give."""
    g = counted.assign(solved=counted.value > 0).groupby(GROUP_KEY)
    g = g.agg(n=("value", "size"), solved=("solved", "sum"), low=("value", "min"), high=("value", "max"))
    g["state"] = np.select([g.high > g.low, g.low > 0], [State.INFORMATIVE, State.ALL_PASS], State.ALL_FAIL)
    return g.drop(columns=["low", "high"]).add_suffix(suffix).reset_index()


def group_table(a: pd.DataFrame) -> pd.DataFrame:
    """One row per group: its counted attempts and state, and the state of its first k counted attempts."""
    g = a.groupby(GROUP_KEY, sort=False).agg(
        first_finish_ms=("finished_at_ms", "min"), cap=("cap", "first"), caps=("cap", "nunique")
    )
    if (g.caps > 1).any():
        raise ValueError(f"{int((g.caps > 1).sum())} groups have attempts at more than one cap")
    g = g.drop(columns="caps").reset_index()
    counted = a[a.value.notna()].sort_values([*GROUP_KEY, "repetition_index"], kind="stable")
    rank = counted.groupby(GROUP_KEY, sort=False).cumcount().to_numpy()
    for suffix, part in [("", counted)] + [(str(k), counted[rank < k]) for k in KS]:
        g = g.merge(counted_state(part, suffix), on=GROUP_KEY, how="left")
        g[[f"n{suffix}", f"solved{suffix}"]] = g[[f"n{suffix}", f"solved{suffix}"]].fillna(0).astype(np.int64)
    tasks = g.task_id.unique()
    return g.assign(
        eligible=g.n >= MIN_ATTEMPTS,
        informative=g.state == State.INFORMATIVE,
        pass_rate=g.solved / g.n.where(g.n > 0),
        source=g.task_id.map(dict(zip(tasks, map(source_of, tasks), strict=True))),
        subtype=g.task_id.map(dict(zip(tasks, map(subtype_of, tasks), strict=True))),
    )


def screen_groups(groups: pd.DataFrame) -> pd.DataFrame:
    e = groups[groups.eligible & (groups.step == 1)]
    e = e.sort_values(["first_finish_ms", "group_id"], kind="stable")
    return e.drop_duplicates(["run", "task_id"]).reset_index(drop=True)


def screen_pairs(screens: pd.DataFrame) -> pd.DataFrame:
    """Ordered pairs (run A, run B) of one task's screen groups at equal caps; each task weighs 1 under w_task."""
    cols = ["run", "task_id", "source", "cap", "state"] + [f"{c}{k}" for k in KS for c in ("state", "n")]
    p = screens[cols].merge(screens[["run", "task_id", "cap", "state"]], on=["task_id", "cap"], suffixes=("_a", "_b"))
    p = p[p.run_a != p.run_b].reset_index(drop=True)
    return p.assign(w_task=1.0 / p.groupby("task_id").task_id.transform("size"), w_pair=1.0)


def persistence_pairs(groups: pd.DataFrame) -> pd.DataFrame:
    """Ordered pairs of one task's eligible groups in one run at steps s1 < s2, with a reference share at s2: the
    informative share of the source's eligible groups in that run within 2 steps of s2."""
    e = groups.loc[groups.eligible, ["run", "task_id", "source", "step", "state", "informative"]]
    c = e.groupby(["run", "source", "step"]).agg(n=("informative", "size"), m=("informative", "sum")).reset_index()
    near = c.merge(c, on=["run", "source"], suffixes=("", "_near"))
    near = near[(near.step - near.step_near).abs() <= REFERENCE_STEPS]
    ref = near.groupby(["run", "source", "step"]).agg(n=("n_near", "sum"), m=("m_near", "sum")).reset_index()
    ref = ref.assign(ref2=ref.m / ref.n)[["run", "source", "step", "ref2"]].rename(columns={"step": "step2"})
    p = e.merge(e, on=["run", "task_id", "source"], suffixes=("1", "2"))
    p = p[p.step1 < p.step2].merge(ref, on=["run", "source", "step2"])
    return p.assign(gap=p.step2 - p.step1).reset_index(drop=True)


def task_resample(sources: pd.Series, tasks: pd.Series, resamples: int, seed: int) -> TaskResample:
    sources_array, tasks_array = np.asarray(sources, dtype=object), np.asarray(tasks, dtype=object)
    rows, codes, weights = {}, {}, {}
    for source in sorted(set(sources_array.tolist())):
        idx = np.flatnonzero(sources_array == source)
        unique, inverse = np.unique(tasks_array[idx], return_inverse=True)
        digest = hashlib.sha256(f"{seed}:{source}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big") % 2**32)
        w = np.ones((resamples + 1, len(unique)))
        w[1:] = rng.multinomial(len(unique), np.full(len(unique), 1.0 / len(unique)), size=resamples)
        rows[source], codes[source], weights[source] = idx, inverse.ravel(), w
    return TaskResample(resamples + 1, rows, codes, weights)


def resampled_total(r: TaskResample, values: np.ndarray, sources: list[str]) -> np.ndarray:
    """Sum of the values of the sources' rows under every weight row."""
    values, out = np.asarray(values, float), np.zeros(r.n_rows)
    for s in sources:
        if s in r.rows:
            per_task = np.bincount(r.codes[s], weights=values[r.rows[s]], minlength=r.weights[s].shape[1])
            out = out + r.weights[s] @ per_task
    return out


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num, den = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def interval(name: str, values: np.ndarray) -> dict[str, float]:
    reps = values[1:][np.isfinite(values[1:])]
    lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) else (np.nan, np.nan)
    return {name: float(values[0]), f"{name}_lo": float(lo), f"{name}_hi": float(hi)}


def scopes(sources: list[str]) -> list[tuple[str, list[str]]]:
    return [("pooled", sources)] + [(s, [s]) for s in sources]


def group_counts(attempts: pd.DataFrame, groups: pd.DataFrame, screens: pd.DataFrame, pairs: pd.DataFrame) -> Counts:
    e = groups[groups.eligible]
    by_task = attempts.groupby("task_id")
    caps, task_sets = by_task.cap.nunique(), by_task.identity.nunique()
    return [
        ("groups read", len(groups)),
        ("eligible groups", len(e)),
        ("eligible groups with 8 counted attempts", int((e.n == 8).sum())),
        ("tasks with an eligible group", e.task_id.nunique()),
        ("eligible groups at step 1", int((e.step == 1).sum())),
        ("screen groups", len(screens)),
        ("screen groups with fewer than 8 counted attempts", int((screens.n < 8).sum())),
        ("same-cap ordered screen pairs", len(pairs)),
        ("tasks in same-cap screen pairs", pairs.task_id.nunique()),
        ("task ids read", len(caps)),
        ("task ids read at two or more caps", int((caps > 1).sum())),
        ("task ids read under two or more task-set identities (input_row.identity)", int((task_sets > 1).sum())),
    ]


def class_share_table(groups: pd.DataFrame) -> pd.DataFrame:
    e, rows = groups[groups.eligible], []
    for scope, d in (("all steps", e), ("step 1", e[e.step == 1]), ("steps 2+", e[e.step >= 2])):
        for name, x in [("pooled", d), *d.groupby("source")]:
            shares = {s.value: float((x.state == s).mean()) for s in State}
            sizes = dict(groups=len(x), tasks=x.task_id.nunique(), runs=x.run.nunique())
            rows.append(dict(scope=scope, source=name, **sizes, **shares, mean_pass_rate=float(x.pass_rate.mean())))
    return pd.DataFrame(rows)


def variance_table(screens: pd.DataFrame, resamples: int, seed: int) -> pd.DataFrame:
    """Method of moments on screen groups, each group weight 1; a unit is (task id, cap).

    Total V: variance over groups; source S: variance of the source means; draw D: pooled within-unit variance of units
    with two or more groups; task T = V - S - D. For the pass rate, the binomial draw x(1 - x)/(n - 1) is beside D.
    """
    r = task_resample(screens.source, screens.task_id, resamples, seed)
    sources, none = sorted(r.rows), np.full(r.n_rows, np.nan)
    unit = ["task_id", "cap"]
    size = screens.groupby(unit).task_id.transform("size").to_numpy()
    repeated, rows = size >= 2, []
    for value in ("pass_rate", "informative"):
        v = screens[value].to_numpy(float)
        dev = v - screens.assign(v=v).groupby(unit).v.transform("mean").to_numpy()
        within_unit = [np.where(repeated, dev**2, 0.0), np.where(repeated, (size - 1) / size, 0.0)]
        parts = [np.ones_like(v), v, v * v, *within_unit, v * (1 - v) / (screens.n.to_numpy() - 1)]
        per = {s: [resampled_total(r, x, [s]) for x in parts] for s in sources}
        for name, ss in scopes(sources):
            n, sx, sxx, ssw, dof, bn = (sum((per[s][i] for s in ss), np.zeros(r.n_rows)) for i in range(len(parts)))
            total = ratio(sxx, n) - ratio(sx, n) ** 2
            within = ratio(sum((per[s][2] - ratio(per[s][1] ** 2, per[s][0]) for s in ss), np.zeros(r.n_rows)), n)
            draw = ratio(ssw, dof)
            x = screens[screens.source.isin(ss)]
            row = dict(value=value, source=name, groups=len(x), tasks=x.task_id.nunique())
            row |= dict(units_with_repeats=int((x.groupby(unit).size() >= 2).sum()), total_variance=total[0])
            row |= interval("source_share", ratio(total - within, total) if name == "pooled" else none)
            row |= interval("task_share", ratio(within - draw, total)) | interval("draw_share", ratio(draw, total))
            rows.append(
                row | interval("binomial_draw_share", ratio(ratio(bn, n), total) if value == "pass_rate" else none)
            )
    return pd.DataFrame(rows)


def informative_curve(p, n):
    return 1.0 - p**n - (1.0 - p) ** n  # group_informative_curve in curriculum.py


def curve_table(groups: pd.DataFrame) -> pd.DataFrame:
    """Per bin of at least 100 eligible groups (pooled, source, source x subtype), at all steps and at step 1.

    curve_at_bin_rate: the curve at the bin's pooled pass rate with each group's own n. curve_over_tasks: the curve at
    each task's own pass rate in the scope (a task is a task id at one cap), averaged over the groups.
    """
    e, rows = groups[groups.eligible], []
    for scope, d in (("all steps", e), ("step 1", e[e.step == 1])):
        by_task = d.groupby(["task_id", "cap"])
        d = d.assign(task_rate=by_task.solved.transform("sum") / by_task.n.transform("sum"))
        bins = [("pooled", "all", d)] + [("source", s, x) for s, x in d.groupby("source")]
        bins += [("subtype", f"{s} / {t}", x) for (s, t), x in d[d.subtype.notna()].groupby(["source", "subtype"])]
        for level, name, x in bins:
            if len(x) < MIN_CURVE_GROUPS:
                continue
            n = x.n.to_numpy(float)
            p = x.solved.sum() / n.sum()
            row = dict(scope=scope, level=level, bin=name, groups=len(x), tasks=x.task_id.nunique(), pass_rate=p)
            row |= dict(curve_at_bin_rate=float(informative_curve(p, n).mean()), informative_share=x.informative.mean())
            row |= dict(curve_over_tasks=float(informative_curve(x.task_rate.to_numpy(), n).mean()), mean_n=n.mean())
            rows.append(row)
    return pd.DataFrame(rows)


def screen_tables(p: pd.DataFrame, resamples: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R_k keeps a task whose first k counted attempts in run A are not all equal; the target is the state of the
    task's screen group in run B. The second table is B's state given the state of A's first 8 counted attempts."""
    r = task_resample(p.source, p.task_id, resamples, seed)
    tasks = p.groupby("source").task_id.nunique()
    sources = sorted(tasks.index)
    y = (p.state_b == State.INFORMATIVE).to_numpy(float)
    rows, class_rows = [], []
    for weighting in ("task", "pair"):
        w = p[f"w_{weighting}"].to_numpy(float)
        for name, ss in [("pooled", sources)] + [(s, [s]) for s in sources if tasks[s] >= MIN_PAIRED_TASKS]:
            inside = p[p.source.isin(ss)]
            for k in KS:
                keep = (p[f"state{k}"] == State.INFORMATIVE).to_numpy(float)
                tot, kept, inf, kept_inf = (resampled_total(r, v, ss) for v in (w, w * keep, w * y, w * keep * y))
                row = dict(weighting=weighting, source=name, rule=f"R_{k}", pairs=len(inside))
                row |= dict(tasks=inside.task_id.nunique(), screens_with_fewer_than_k=int((inside[f"n{k}"] < k).sum()))
                row |= interval("kept_share", ratio(kept, tot)) | interval("informative_share", ratio(inf, tot))
                row |= interval("informative_share_if_kept", ratio(kept_inf, kept))
                row |= interval("share_of_informative_kept", ratio(kept_inf, inf))
                rows.append(row | interval("informative_share_if_dropped", ratio(inf - kept_inf, tot - kept)))
            for state_a in State:
                m = (p.state8 == state_a).to_numpy(float)
                den = resampled_total(r, w * m, ss)
                a = inside[inside.state8 == state_a]
                row = dict(weighting=weighting, source=name, state_a=state_a.value, pairs=len(a))
                row |= dict(tasks=a.task_id.nunique())
                for state_b in State:
                    num = resampled_total(r, w * m * (p.state_b == state_b).to_numpy(float), ss)
                    row |= interval(f"b_{state_b.value}", ratio(num, den))
                class_rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def persistence_tables(p: pd.DataFrame, resamples: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed over expected informative at s2 by the state at s1, and the AUC of "informative at s1" for
    "informative at s2" inside sources (pooled by adding the sources' concordant counts and pair counts)."""
    r = task_resample(p.source, p.task_id, resamples, seed)
    informative2, ref2 = p.informative2.to_numpy(float), p.ref2.to_numpy(float)
    rows, auc_rows = [], []
    for label, lo, hi in GAPS:
        in_gap = ((p.gap >= lo) & (p.gap <= (hi if hi is not None else np.inf))).to_numpy()
        for state in (State.INFORMATIVE, State.ALL_PASS, State.ALL_FAIL):
            sel = (in_gap & (p.state1 == state).to_numpy()).astype(float)
            for name, ss in scopes(sorted(r.rows)):
                cnt = resampled_total(r, sel, ss)
                if cnt[0] == 0:
                    continue
                num, den = resampled_total(r, sel * informative2, ss), resampled_total(r, sel * ref2, ss)
                x = p[(sel == 1) & p.source.isin(ss).to_numpy()]
                row = dict(gap=label, state1=state.value, source=name, pairs=int(cnt[0]), tasks=x.task_id.nunique())
                row |= dict(runs=x.run.nunique(), informative_share_s2=num[0] / cnt[0], reference_share=den[0] / cnt[0])
                rows.append(row | interval("ratio", ratio(num, den)))
        sub = p[in_gap]
        if sub.empty:
            continue
        rs = task_resample(sub.source, sub.task_id, resamples, seed)
        x, y = (sub.state1 == State.INFORMATIVE).to_numpy(float), sub.informative2.to_numpy(float)
        concordant, pairs = {}, {}  # per source: target y positive or negative, by score x 1 or 0; ties count half
        for s in sorted(rs.rows):
            pos1, neg1, pos0, neg0 = (resampled_total(rs, a * b, [s]) for a in (x, 1 - x) for b in (y, 1 - y))
            concordant[s], pairs[s] = pos1 * neg0 + 0.5 * (pos1 * neg1 + pos0 * neg0), (pos1 + pos0) * (neg1 + neg0)
        for name, ss in scopes(sorted(rs.rows)):
            inside = sub[sub.source.isin(ss)]
            auc = ratio(sum(concordant[s] for s in ss), sum(pairs[s] for s in ss))
            sizes = dict(gap=label, source=name, pairs=len(inside), tasks=inside.task_id.nunique())
            sizes |= dict(runs=inside.run.nunique())
            auc_rows.append(sizes | interval("auc", auc))
    return pd.DataFrame(rows), pd.DataFrame(auc_rows)


def report_tables(raw: pd.DataFrame, rule: InformativeRule, resamples: int, seed: int) -> Tables:
    attempts, read_counts = read_attempts(raw, rule)
    groups = group_table(attempts)
    screens = screen_groups(groups)
    pairs = screen_pairs(screens)
    screen, classes = screen_tables(pairs, resamples, seed)
    persistence, auc = persistence_tables(persistence_pairs(groups), resamples, seed)
    counts = pd.DataFrame(read_counts + group_counts(attempts, groups, screens, pairs), columns=["count", "value"])
    variance = variance_table(screens, resamples, seed)
    return Tables(counts, class_share_table(groups), variance, curve_table(groups), screen, classes, persistence, auc)


def markdown(df: pd.DataFrame) -> str:
    """A Markdown table in which columns x, x_lo and x_hi become one column "x [lo, hi]"."""
    if df.empty:
        return "No rows."
    df = df.copy()
    for name in [c.removesuffix("_lo") for c in df.columns if c.endswith("_lo")]:
        lo, hi = df.pop(f"{name}_lo"), df.pop(f"{name}_hi")
        df[name] = [f"{v:.3f} [{a:.3f}, {b:.3f}]" for v, a, b in zip(df[name], lo, hi, strict=True)]
    return df.to_markdown(index=False, floatfmt=".3f", intfmt=",")


def read_table(path: Path) -> pd.DataFrame:
    if path.read_text().strip() == "":  # pandas writes a table without rows as an empty line
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def report_text(out: Path, rule: InformativeRule, inputs: int, resamples: int, seed: int) -> str:
    t = {f.name: markdown(read_table(out / f"{f.name}.csv")) for f in dataclasses.fields(Tables)}
    sections = [
        "# Informative GRPO groups and how predictable they are",
        f"{inputs} inputs (`inputs.csv` gives each view's commit id or each file's sha256). Rule `{rule}`. Intervals: "
        f"{resamples:,} resamples of tasks inside sources, seed {seed}. Every number is read from the CSV files here.",
        "## Definitions",
        DEFINITIONS.format(rule=RULE_TEXT[rule]),
        "The attempt rows hold no prompt text: a task is its task id, compared across runs only at equal caps. They "
        "store the task reward before the trainer's shaping, so `informative` here can differ from the trainer's "
        "`reward/informative_group_fraction`.",
        "## Counts (`counts.csv`)",
        t["counts"],
        "## Group states by source (`class_shares.csv`)",
        t["class_shares"],
        "## Variance of the pass rate and of `informative` over screen groups (`variance.csv`)",
        "Shares of the total variance: source, task inside source, and draw (run to run at one cap). Inside a source "
        "the task and draw shares add to 1.",
        t["variance"],
        "## Group-informative curve against the measured informative share (`curve.csv`)",
        t["curve"],
        "## Cross-run screen at step 1 (`screen.csv`, `screen_classes.csv`)",
        "R_k keeps a task whose first k counted attempts in run A are not all equal; the target is the state of the "
        "task's screen group in another run B at the same cap. Weighting `task` gives each task weight 1 over its "
        "ordered pairs, `pair` gives each pair weight 1. Sources with at least 40 paired tasks.",
        t["screen"],
        "State in run B given the state of the first 8 counted attempts in run A:",
        t["screen_classes"],
        "## Persistence inside a run (`persistence.csv`, `persistence_auc.csv`)",
        "Pairs of one task's eligible groups in one run at steps s1 < s2, by gap and state at s1. Ratio: the share "
        "informative at s2 over the source's informative share in that run within 2 steps of s2.",
        t["persistence"],
        'AUC of "informative at s1" for "informative at s2", inside sources:',
        t["persistence_auc"],
    ]
    return "\n\n".join(sections) + "\n"


def write_report(
    tables: Tables, inputs: list[Input], rule: InformativeRule, out: Path, resamples: int, seed: int
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dataclasses.asdict(i) for i in inputs]).to_csv(out / "inputs.csv", index=False)
    for f in dataclasses.fields(Tables):
        getattr(tables, f.name).to_csv(out / f"{f.name}.csv", index=False)
    (out / "REPORT.md").write_text(report_text(out, rule, len(inputs), resamples, seed))


@click.command(help=__doc__)
@click.option("--records", multiple=True, help="FineStore record root of one run; repeat for several runs.")
@click.option(
    "--exported",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory of exported rollout_attempts/*.parquet tables; a run is the folder above rollout_attempts/.",
)
@click.option("--informative", type=click.Choice([rule.value for rule in InformativeRule]), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--resamples", type=int, default=RESAMPLES, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
def main(
    records: tuple[str, ...], exported: Path | None, informative: str, out: Path, resamples: int, seed: int
) -> None:
    logging.basicConfig(level=logging.INFO)
    if records and exported is None:
        read = [record_attempts(root) for root in records]
    elif exported is not None and not records:
        read = exported_attempts(exported)
    else:
        raise click.UsageError("give either --records or --exported")
    raw = pd.concat([attempt_frame(source.run, table) for source, table in read], ignore_index=True)
    logger.info("read %d training attempt rows from %d inputs", len(raw), len(read))
    rule = InformativeRule(informative)
    write_report(report_tables(raw, rule, resamples, seed), [source for source, _ in read], rule, out, resamples, seed)
    logger.info("wrote %s", out / "REPORT.md")


if __name__ == "__main__":
    main()
