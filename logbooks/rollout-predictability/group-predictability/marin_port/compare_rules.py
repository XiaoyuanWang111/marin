"""Compare the two `informative` rules of the Marin port on the same exported attempt tables.

Group states are recomputed from the tables under both rules; headline numbers are read from the two report folders.

Usage: python -I compare_rules.py EXPORTED_DIR TASK_GRADE_REPORT_DIR REWARD_REPORT_DIR
"""

import sys
from pathlib import Path

import pandas as pd

from experiments.post_training.informative_groups import (
    GROUP_KEY,
    InformativeRule,
    attempt_frame,
    exported_attempts,
    group_table,
    read_attempts,
)

HEADLINES = [
    ("class_shares", {"scope": "all steps", "source": "pooled"}, ["groups", "informative", "all-pass", "all-fail"]),
    ("class_shares", {"scope": "step 1", "source": "pooled"}, ["groups", "informative", "all-pass", "all-fail"]),
    (
        "screen",
        {"weighting": "task", "source": "pooled", "rule": "R_8"},
        ["pairs", "kept_share", "informative_share", "informative_share_if_kept", "share_of_informative_kept",
         "informative_share_if_dropped"],
    ),
    ("screen", {"weighting": "task", "source": "pooled", "rule": "R_2"}, ["informative_share_if_kept"]),
    ("variance", {"value": "informative", "source": "pooled"}, ["groups", "source_share", "task_share", "draw_share"]),
    ("variance", {"value": "pass_rate", "source": "pooled"}, ["source_share", "task_share", "draw_share"]),
    ("curve", {"scope": "all steps", "level": "pooled"}, ["groups", "informative_share", "curve_at_bin_rate",
                                                          "curve_over_tasks"]),
    ("persistence", {"gap": "5+", "state1": "informative", "source": "pooled"}, ["pairs", "informative_share_s2",
                                                                              "ratio"]),
    ("persistence", {"gap": "5+", "state1": "all-pass", "source": "pooled"}, ["pairs", "ratio"]),
    ("persistence", {"gap": "5+", "state1": "all-fail", "source": "pooled"}, ["pairs", "ratio"]),
    ("persistence_auc", {"gap": "5+", "source": "pooled"}, ["pairs", "auc"]),
]


def group_states(exported: Path) -> pd.DataFrame:
    raw = pd.concat([attempt_frame(s.run, t) for s, t in exported_attempts(exported)], ignore_index=True)
    states = []
    for rule in InformativeRule:
        g = group_table(read_attempts(raw, rule)[0])
        state = g.state.where(g.eligible, "not eligible").astype(str)
        states.append(g[GROUP_KEY].assign(**{str(rule): state, f"{rule} source": g.source}))
    both = states[0].merge(states[1], on=GROUP_KEY, how="outer")
    return both.fillna({str(r): "not read" for r in InformativeRule})


def cell(folder: Path, table: str, where: dict[str, str], column: str) -> float:
    df = pd.read_csv(folder / f"{table}.csv", keep_default_na=False, na_values=[""])
    row = df[(df[list(where)].astype(str) == pd.Series(where)).all(axis=1)]
    assert len(row) == 1, (table, where, len(row))
    return float(row[column].iloc[0])


def main(exported: Path, task_grade: Path, reward: Path) -> None:
    both = group_states(exported)
    a, b = str(InformativeRule.TASK_GRADE), str(InformativeRule.REWARD)
    print(f"groups read under either rule: {len(both)}")
    print(pd.crosstab(both[a], both[b], margins=True).to_string())
    changed = both[both[a] != both[b]]
    print(f"groups whose state differs: {len(changed)}")
    source = changed[f"{a} source"].fillna(changed[f"{b} source"])
    print("by source:", source.value_counts().to_dict())
    print()
    print("table | row | column | task-grade | reward | reward - task-grade")
    for table, where, columns in HEADLINES:
        for column in columns:
            x, y = cell(task_grade, table, where, column), cell(reward, table, where, column)
            label = ", ".join(f"{v}" for v in where.values())
            print(f"{table} | {label} | {column} | {x:.4f} | {y:.4f} | {y - x:+.4f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
