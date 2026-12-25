# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import closing
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    GraderSource,
    GradeStatus,
    GradeVerdict,
    RolloutAttempt,
    RolloutGrade,
    RolloutLog,
    RolloutOutcome,
    RolloutRecord,
)
from finestore.schema import arrow_schema

from experiments.post_training.informative_groups import (
    InformativeRule,
    Label,
    State,
    attempt_frame,
    group_table,
    main,
    read_attempts,
    record_attempts,
    screen_groups,
    screen_pairs,
)

SCORES = {"1": 1.0, "0": 0.0, "p": 0.5}


def task_grade(score: float, source: GraderSource = GraderSource.TASK_GRADING) -> RolloutGrade:
    verdict = GradeVerdict.PASS if score == 1.0 else GradeVerdict.FAIL
    return RolloutGrade(source=source, status=GradeStatus.GRADED, score=score, verdict=verdict)


def attempt(group_id: str, rep: int, score: float | None, **fields: object) -> RolloutAttempt:
    """A graded step-1 training attempt whose only grade is a task grade with this score."""
    row = {
        "attempt_id": "attempt",
        "phase": "train",
        "policy_step": 1,
        "group_id": group_id,
        "repetition_index": rep,
        "retry_index": 0,
        "finished_at_ms": rep,
        "task_id": "src-1",
        "native_uid": "uid",
        "harness": "fixture",
        "sampling_json": json.dumps({"max_tokens": 1024}),
        "stop_reason": "stop",
        "grades": [] if score is None else [task_grade(score)],
        "outcome": RolloutOutcome(status=GradeStatus.GRADED, reward=score),
    } | fields
    return RolloutAttempt.model_validate(row | {"rollout_id": f"{group_id}/{rep}/{row['retry_index']}"})


def group(values: str, group_id: str = "g", **fields: object) -> list[RolloutAttempt]:
    """One attempt per character: 1 pass, 0 fail, p partial (score 0.5), s submission failure (reward 0)."""
    failure = {"outcome": RolloutOutcome(status=GradeStatus.SUBMISSION_FAILURE, reward=0.0)}
    return [
        attempt(group_id, rep, SCORES.get(v, 0.0), **(failure if v == "s" else {}) | fields)
        for rep, v in enumerate(values)
    ]


def attempt_table(rows: list[RolloutAttempt]) -> pa.Table:
    return pa.Table.from_pylist([row.model_dump() for row in rows], schema=arrow_schema(RolloutAttempt))


def groups_of(runs: dict[str, list[RolloutAttempt]], rule: InformativeRule = InformativeRule.TASK_GRADE) -> pd.DataFrame:
    raw = pd.concat([attempt_frame(run, attempt_table(rows)) for run, rows in runs.items()], ignore_index=True)
    return group_table(read_attempts(raw, rule)[0])


def test_last_retry_decides_the_repetition_even_when_unread():
    infra_error = RolloutOutcome(status=GradeStatus.INFRA_ERROR, reward=None)
    rows = [
        attempt("g", 0, 0.0, retry_index=1),
        attempt("g", 0, 1.0),
        attempt("g", 1, 1.0),
        attempt("g", 1, None, retry_index=1, outcome=infra_error),
    ]
    attempts, counts = read_attempts(attempt_frame("run", attempt_table(rows)), InformativeRule.TASK_GRADE)
    assert attempts[["repetition_index", "retry_index", "value"]].values.tolist() == [[0, 1, 0.0]]
    assert dict(counts)["repetitions read on an earlier retry only"] == 1


def test_label_needs_graded_status_and_takes_the_last_task_grade():
    cases = [
        (GradeStatus.GRADED, [task_grade(1.0)], Label.PASS),
        (GradeStatus.GRADED, [task_grade(1.0), task_grade(0.0)], Label.FAIL),
        (GradeStatus.GRADED, [], Label.NONE),
        (GradeStatus.GRADED, [task_grade(0.0), task_grade(1.0, GraderSource.OUTPUT_CAPTURE)], Label.FAIL),
        (GradeStatus.GRADED, [task_grade(0.6)], Label.PARTIAL),
        (GradeStatus.GRADED, [task_grade(0.0, GraderSource.OUTPUT_CAPTURE)], Label.NONE),
        (GradeStatus.SUBMISSION_FAILURE, [task_grade(0.0)], Label.NONE),
    ]
    rows = [
        attempt("g", rep, None, grades=grades, outcome=RolloutOutcome(status=status, reward=0.0))
        for rep, (status, grades, _) in enumerate(cases)
    ]
    assert attempt_frame("run", attempt_table(rows)).label.tolist() == [label for *_, label in cases]


@pytest.mark.parametrize(
    "values, state, counted, eligible",
    [
        ("11110000", State.INFORMATIVE, 8, True),
        ("11111111", State.ALL_PASS, 8, True),
        ("000000", State.ALL_FAIL, 6, True),
        ("00000p", State.ALL_FAIL, 5, False),
        ("11111", State.ALL_PASS, 5, False),
    ],
)
def test_group_state_comes_from_counted_attempts_with_a_six_attempt_floor(values, state, counted, eligible):
    row = groups_of({"run": group(values)}).iloc[0]
    assert (row.state, row.n, row.eligible) == (state, counted, eligible)


@pytest.mark.parametrize(
    "rule, state, counted",
    [(InformativeRule.TASK_GRADE, State.ALL_PASS, 6), (InformativeRule.REWARD, State.INFORMATIVE, 8)],
)
def test_partial_and_submission_failure_attempts_count_only_under_the_reward_rule(rule, state, counted):
    row = groups_of({"run": group("111111ps")}, rule).iloc[0]
    assert (row.state, row.n) == (state, counted)


def test_screen_group_is_the_eligible_step_one_group_that_finished_first():
    rows = group("11110000", "a", finished_at_ms=10) + group("11111111", "b", finished_at_ms=5)
    rows += group("00000000", "c", finished_at_ms=0, policy_step=2) + group("11111", "d", finished_at_ms=0)
    assert screen_groups(groups_of({"run": rows})).group_id.tolist() == ["b"]


def test_screen_pairs_join_runs_only_at_equal_caps():
    wide = json.dumps({"max_tokens": 2048})
    runs = {"a": group("11110000"), "b": group("11111111"), "c": group("11110000", sampling_json=wide)}
    pairs = screen_pairs(screen_groups(groups_of(runs)))
    assert sorted(zip(pairs.run_a, pairs.run_b, strict=True)) == [("a", "b"), ("b", "a")]


def test_record_root_is_read_at_one_commit_with_one_group_per_attempt_id(tmp_path):
    root = str(tmp_path / "run-records")
    rows = group("11110000", attempt_id="first") + group("11111111", attempt_id="second")
    rows += group("00000000", "eval", phase="eval")
    with closing(RolloutLog(root)) as log:
        log.write([RolloutRecord(row, ()) for row in rows], {})
    source, table = record_attempts(root)
    groups = group_table(read_attempts(attempt_frame(source.run, table), InformativeRule.TASK_GRADE)[0])
    assert source.version == ReadView(root).token.commit_id
    assert sorted(groups[["attempt_id", "group_id", "state"]].values.tolist()) == [
        ["first", "g", State.INFORMATIVE],
        ["second", "g", State.ALL_PASS],
    ]


def write_exported(directory: Path, run: str, groups: list[tuple[str, int, str]]) -> None:
    """Writes one exported attempts table holding a group per (task id, policy step, values)."""
    rows = [
        row
        for task_id, step, values in groups
        for row in group(values, f"{task_id}@{step}", task_id=task_id, policy_step=step)
    ]
    path = directory / run / ROLLOUT_ATTEMPTS_TABLE / "part-0.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(attempt_table(rows), path)


def test_report_on_exported_tables_gives_hand_computed_shares(tmp_path):
    exported, out = tmp_path / "exported", tmp_path / "report"
    write_exported(
        exported,
        "a",
        [
            ("src-1", 1, "11110000"),
            ("src-2", 1, "11111111"),
            ("src-3", 1, "00000000"),
            ("src-1", 2, "11000000"),
            ("src-2", 2, "11111"),
            ("src-3", 2, "00000000"),
        ],
    )
    write_exported(exported, "b", [("src-1", 1, "11110000"), ("src-2", 1, "10000000"), ("src-3", 1, "00000000")])
    args = ["--exported", str(exported), "--informative", "task-grade", "--out", str(out), "--resamples", "20"]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    shares = pd.read_csv(out / "class_shares.csv")
    pooled = shares[(shares.scope == "all steps") & (shares.source == "pooled")]
    # Eligible groups: 4 informative, 1 all-pass, 3 all-fail; pass rates 1/2, 1, 0, 1/2, 1/8, 0, 1/4, 0.
    assert pooled[["all-fail", "mean_pass_rate"]].values.tolist() == [[0.375, 0.296875]]
    screen = pd.read_csv(out / "screen.csv").set_index(["weighting", "source", "rule"])
    # Kept under R_8: src-1 both ways and src-2 from b; the target is informative on src-1's two pairs only.
    assert screen.loc[("task", "pooled", "R_8"), "informative_share_if_kept"] == pytest.approx(2 / 3)
