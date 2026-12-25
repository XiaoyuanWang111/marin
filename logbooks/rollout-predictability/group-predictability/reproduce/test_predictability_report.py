"""Behaviour tests of predictability_report.py on small attempt tables written in the FineStore layout."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import predictability_report as report

SCHEMA = pa.schema([
    ("attempt_id", pa.string()),
    ("phase", pa.string()),
    ("policy_step", pa.int64()),
    ("group_id", pa.string()),
    ("repetition_index", pa.int64()),
    ("retry_index", pa.int64()),
    ("finished_at_ms", pa.int64()),
    ("task_id", pa.string()),
    ("input_row", pa.struct([("uri", pa.string()), ("index", pa.int64()), ("identity", pa.string())])),
    ("sampling_json", pa.string()),
    ("grades", pa.list_(pa.struct([("source", pa.string()), ("status", pa.string()), ("score", pa.float64())]))),
    ("outcome", pa.struct([("status", pa.string()), ("reward", pa.float64())])),
])
SCORES = {"1": 1.0, "0": 0.0, "p": 0.5}


def attempt(task: str, step: int, group: str, rep: int, outcome: str, *, retry: int = 0, cap: int = 1024,
            extra_grades: tuple = ()) -> dict:
    """One attempt; outcome "1" pass, "0" fail, "p" partial, "x" not graded."""
    graded = outcome in SCORES
    grades = [dict(source="task_grading", status="graded", score=SCORES[outcome])] if graded else []
    return dict(attempt_id=f"{group}-{rep}-{retry}", phase="train", policy_step=step, group_id=group,
                repetition_index=rep, retry_index=retry, finished_at_ms=step * 1000 + rep, task_id=task,
                input_row=dict(uri="tasks.parquet", index=0, identity=f"tasks@{cap}"),
                sampling_json=json.dumps({"max_tokens": cap, "temperature": 1.0}),
                grades=grades + [dict(g) for g in extra_grades],
                outcome=dict(status="graded" if graded else "unavailable", reward=SCORES.get(outcome)))


def group(task: str, step: int, group_id: str, outcomes: str, cap: int = 1024) -> list[dict]:
    return [attempt(task, step, group_id, rep, o, cap=cap) for rep, o in enumerate(outcomes)]


def write_store(root: Path, run: str, rows: list[dict]) -> None:
    folder = root / run / "v1" / "rollout_attempts"
    folder.mkdir(parents=True)
    # Rows go in reverse order so that nothing can rely on the order in the file.
    pq.write_table(pa.Table.from_pylist(rows[::-1], schema=SCHEMA), folder / "shard-0000.parquet")


def run_report(tmp_path: Path, stores: dict[str, list[dict]]) -> dict[str, pd.DataFrame]:
    for run, rows in stores.items():
        write_store(tmp_path / "in", run, rows)
    report.main(["--attempts", str(tmp_path / "in"), "--out", str(tmp_path / "out"), "--quick"])
    assert (tmp_path / "out" / "REPORT.md").exists()
    return {name: report.read_table(tmp_path / "out" / f"{name}.csv")
            for name in ("counts", "class_shares", "variance", "screen")}


def counts_of(tables: dict[str, pd.DataFrame]) -> dict[str, int]:
    c = tables["counts"]
    return dict(zip(c["count"], c["value"], strict=True))


def test_report_last_retry_of_repetition_sets_its_label(tmp_path):
    rows = [attempt("alpha-1", 1, "g1", 0, "1", retry=0), attempt("alpha-1", 1, "g1", 0, "0", retry=1),
            attempt("alpha-1", 1, "g1", 1, "1", retry=0), attempt("alpha-1", 1, "g1", 1, "x", retry=1)]
    rows += [attempt("alpha-1", 1, "g1", rep, "1") for rep in range(2, 8)]
    counts = counts_of(run_report(tmp_path, {"r1": rows}))
    assert counts["repetitions (last retries)"] == 8
    assert counts["attempts labelled pass"] == 6
    assert counts["attempts labelled fail"] == 1
    assert counts["repetitions with a label on an earlier retry only"] == 1
    assert counts["eligible groups"] == 1


@pytest.mark.parametrize(("outcomes", "eligible", "state"), [
    ("1111p00", 1, "mixed"),  # 6 pass or fail attempts and a partial one
    ("1110p0", 0, None),  # 6 labelled attempts, but only 5 are pass or fail
    ("11100", 0, None),  # a group of 5
    ("11111111", 1, "all-pass"),
])
def test_report_eligibility_counts_only_pass_and_fail_attempts(tmp_path, outcomes, eligible, state):
    tables = run_report(tmp_path, {"r1": group("alpha-1", 1, "g1", outcomes)})
    counts = counts_of(tables)
    assert counts["labelled groups"] == 1
    assert counts["attempts labelled partial"] == outcomes.count("p")
    assert counts["eligible groups"] == eligible
    if state is not None:
        shares = tables["class_shares"].set_index(["scope", "family"])
        assert shares.loc[("all steps", "pooled"), state] == pytest.approx(1.0)


def test_read_attempts_labels_from_the_last_task_grading_grade_of_a_graded_attempt(tmp_path):
    judge = dict(source="judge", status="graded", score=1.0)
    twice = [dict(source="task_grading", status="graded", score=0.0),
             dict(source="task_grading", status="graded", score=1.0)]
    rows = [attempt("alpha-1", 1, "g1", 0, "0", extra_grades=(judge,)),
            attempt("alpha-1", 1, "g1", 1, "p"),
            attempt("alpha-1", 1, "g1", 2, "x", extra_grades=(judge,)),
            attempt("alpha-1", 1, "g1", 3, "1") | dict(grades=twice),
            attempt("alpha-1", 1, "g1", 4, "1") | dict(outcome=dict(status="infra_error", reward=None))]
    write_store(tmp_path, "r1", rows)
    path = tmp_path / "r1" / "v1" / "rollout_attempts" / "shard-0000.parquet"
    a = report.read_attempts(report.attempt_table(tmp_path, path)).sort_values("repetition_index")
    assert a.label.tolist() == ["fail", "partial", "none", "pass", "none"]
    assert set(a.run) == {"r1/v1"}
    assert set(a.cap) == {1024}


def test_screen_pairs_only_runs_at_the_same_cap(tmp_path):
    stores = {run: group("alpha-1", 1, f"g-{run}", "11110000", cap=cap)
              for run, cap in (("r1", 1024), ("r2", 1024), ("r3", 2048))}
    counts = counts_of(run_report(tmp_path, stores))
    assert counts["screen groups"] == 3
    assert counts["same-cap ordered screen pairs"] == 2
    assert counts["task ids with a labelled attempt at two or more caps"] == 1


def test_variance_split_of_two_families_matches_closed_form(tmp_path):
    # Pass rates (run r1, run r2): alpha-1 (1, 1/2), alpha-2 (0, 1/2), beta-1 (1, 1), beta-2 (1/2, 1/2).
    # Total variance 7/64; family means 1/2 and 3/4 give 1/64; within-task pairs give a draw variance of 1/16.
    rates = {"alpha-1": ("11111111", "11110000"), "alpha-2": ("00000000", "11110000"),
             "beta-1": ("11111111", "11111111"), "beta-2": ("11110000", "11110000")}
    stores = {run: [row for task, pair in rates.items() for row in group(task, 1, f"{task}-{run}", pair[i])]
              for i, run in enumerate(("r1", "r2"))}
    v = run_report(tmp_path, stores)["variance"].set_index(["value", "family"])
    assert v.loc[("pass_rate", "pooled"), "total_variance"] == pytest.approx(7 / 64)
    assert v.loc[("pass_rate", "pooled"), "family_share"] == pytest.approx(1 / 7)
    assert v.loc[("pass_rate", "pooled"), "task_share"] == pytest.approx(2 / 7)
    assert v.loc[("pass_rate", "pooled"), "draw_share"] == pytest.approx(4 / 7)
    assert v.loc[("pass_rate", "pooled"), "binomial_draw_share"] == pytest.approx(8 / 49)
    assert v.loc[("pass_rate", "beta"), "task_share"] == pytest.approx(1.0)
    assert v.loc[("pass_rate", "alpha"), "draw_share"] == pytest.approx(1.0)
    # Mixed: alpha-1 (0, 1), alpha-2 (0, 1), beta-1 (0, 0), beta-2 (1, 1): every family mean is 1/2.
    assert v.loc[("mixed", "pooled"), "family_share"] == pytest.approx(0.0)
    assert v.loc[("mixed", "pooled"), "draw_share"] == pytest.approx(1.0)


def test_screen_rules_keep_known_shares_under_both_weightings(tmp_path):
    # Labels by repetition index. alpha-1 is in three runs (6 ordered pairs), alpha-2 in two (2 pairs), so a task
    # weighs 1/6 or 1/2 per pair under task weighting. R_2 keeps alpha-1 from r1 only (first two "10"); R_8 also
    # keeps alpha-2 from r1. No kept pair has a mixed target.
    labels = {"r1": {"alpha-1": "10111111", "alpha-2": "00000001"},
              "r2": {"alpha-1": "11111111", "alpha-2": "00000000"},
              "r3": {"alpha-1": "11111111"}}
    stores = {run: [row for task, lab in tasks.items() for row in group(task, 1, f"{task}-{run}", lab)]
              for run, tasks in labels.items()}
    s = run_report(tmp_path, stores)["screen"]
    s = s[s.family == "pooled"].set_index(["weighting", "rule"])
    assert s.loc[("task", "R_2"), "kept_share"] == pytest.approx(1 / 6)
    assert s.loc[("task", "R_2"), "mixed_share_if_kept"] == pytest.approx(0.0)
    assert s.loc[("task", "R_2"), "mixed_share_if_dropped"] == pytest.approx(1 / 2)
    assert s.loc[("task", "R_8"), "kept_share"] == pytest.approx(5 / 12)
    assert s.loc[("task", "R_8"), "share_of_mixed_kept"] == pytest.approx(0.0)
    assert s.loc[("task", "R_8"), "mixed_share_if_dropped"] == pytest.approx(5 / 7)
    assert s.loc[("pair", "R_2"), "kept_share"] == pytest.approx(1 / 4)
    assert s.loc[("pair", "R_8"), "kept_share"] == pytest.approx(3 / 8)
    assert s.loc[("pair", "R_8"), "mixed_share_if_dropped"] == pytest.approx(3 / 5)
    assert s.loc[("pair", "R_8"), "pairs"] == 8
