"""Extract a slim per-attempt table from the 42 public rollout-attempt tables, with the label.

Usage: python -I extract_attempts.py ATTEMPTS_DIR OUT_PARQUET

Reads only the leaf columns that are needed (grade text and grader process output are never read).
The label follows DEFINITIONS.md section 1: from the grade whose source is `task_grading`,
pass if its score is 1, fail if 0, partial otherwise; only attempts whose outcome status is `graded`.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LEAF_COLUMNS = [
    "run_id", "phase", "policy_step", "group_id", "repetition_index", "retry_index", "finished_at_ms", "task_id",
    "native_uid", "harness", "stop_reason", "input_row.uri", "input_row.index",
    "grades.list.element.source", "grades.list.element.status", "grades.list.element.score",
    "outcome.status", "outcome.reward", "outcome.reason", "attempt_id",
]
TASK_GRADING = "task_grading"
EXPECTED_FILES = 42


def task_grade(grades) -> tuple[float | None, str | None, int]:
    """Score and status of the last task_grading grade, and how many such grades the attempt has."""
    if grades is None:
        return None, None, 0
    hits = [g for g in grades if g["source"] == TASK_GRADING]
    if not hits:
        return None, None, 0
    return hits[-1]["score"], hits[-1]["status"], len(hits)


def label_of(status: str | None, tg_score: float | None) -> str:
    """pass / fail / partial / none from the outcome status and the task_grading score."""
    if status != "graded" or tg_score is None or np.isnan(tg_score):
        return "none"
    if tg_score == 1.0:
        return "pass"
    if tg_score == 0.0:
        return "fail"
    return "partial"


def extract_file(path: str) -> pd.DataFrame:
    df = pq.ParquetFile(path).read(columns=LEAF_COLUMNS).to_pandas()
    out = df[["run_id", "phase", "policy_step", "group_id", "repetition_index", "retry_index", "finished_at_ms",
              "task_id", "native_uid", "harness", "stop_reason", "attempt_id"]].copy()
    out.insert(0, "file_run", os.path.basename(path).split("@")[0])
    out["input_uri"] = df["input_row"].map(lambda r: None if r is None else r["uri"])
    out["input_index"] = df["input_row"].map(lambda r: None if r is None else r["index"])
    out["status"] = df["outcome"].map(lambda o: None if o is None else o["status"])
    out["reward"] = df["outcome"].map(lambda o: None if o is None else o["reward"])
    out["outcome_reason"] = df["outcome"].map(lambda o: None if o is None else o["reason"])
    tg = df["grades"].map(task_grade)
    out["tg_score"] = tg.map(lambda x: x[0]).astype(float)
    out["tg_status"] = tg.map(lambda x: x[1])
    out["tg_count"] = tg.map(lambda x: x[2]).astype(np.int64)
    out["grade_sources"] = df["grades"].map(
        lambda gs: "" if gs is None else ",".join(sorted({g["source"] for g in gs})))
    out["label"] = [label_of(s, sc) for s, sc in zip(out["status"], out["tg_score"])]
    return out


def main() -> None:
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*.parquet")))
    assert len(files) == EXPECTED_FILES, len(files)
    frames = []
    for f in files:
        frames.append(extract_file(f))
        print(os.path.basename(f)[:80], len(frames[-1]), flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(sys.argv[2])
    print("rows", len(df))


if __name__ == "__main__":
    main()
