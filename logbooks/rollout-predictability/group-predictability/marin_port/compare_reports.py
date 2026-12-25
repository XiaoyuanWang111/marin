"""Compare the Marin port's report CSVs with the reproduction's, cell by cell, after mapping renamed columns.

Usage: python -I compare_reports.py OLD_DIR NEW_DIR
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = ["class_shares", "variance", "curve", "screen", "screen_classes", "persistence", "persistence_auc"]
COUNT_NAMES = {
    "attempt rows": "training attempt rows",
    "repetitions with a label on an earlier retry only": "repetitions read on an earlier retry only",
    "labelled groups": "groups read",
    "eligible groups with 8 pass or fail attempts": "eligible groups with 8 counted attempts",
    "screen groups with fewer than 8 pass or fail attempts": "screen groups with fewer than 8 counted attempts",
    "task ids with a labelled attempt": "task ids read",
    "task ids with a labelled attempt at two or more caps": "task ids read at two or more caps",
    "task ids labelled under two or more task-set identities (input_row.identity)": (
        "task ids read under two or more task-set identities (input_row.identity)"
    ),
}


def renamed(column: str) -> str:
    return column.replace("family", "source").replace("mixed", "informative")


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def compare_counts(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    old_counts = {COUNT_NAMES.get(k, k): v for k, v in zip(old["count"], old["value"], strict=True)}
    new_counts = dict(zip(new["count"], new["value"], strict=True))
    lines = [f"counts: only in old: {k} = {v}" for k, v in old_counts.items() if k not in new_counts]
    lines += [f"counts: only in new: {k} = {v}" for k, v in new_counts.items() if k not in old_counts]
    shared = [k for k in old_counts if k in new_counts]
    differing = [k for k in shared if old_counts[k] != new_counts[k]]
    lines += [f"counts: {k}: old {old_counts[k]} new {new_counts[k]}" for k in differing]
    lines.append(f"counts: {len(shared)} shared lines, {len(differing)} differ")
    return lines


def compare_table(name: str, old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    old = old.rename(columns=renamed).map(lambda v: renamed(v) if isinstance(v, str) else v)
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        return [f"{name}: shapes differ: old {old.shape} {list(old.columns)}, new {new.shape} {list(new.columns)}"]
    numeric = [c for c in new.columns if pd.api.types.is_numeric_dtype(new[c]) and pd.api.types.is_numeric_dtype(old[c])]
    labels = [c for c in new.columns if c not in numeric]
    mismatched_labels = int((old[labels].astype(str) != new[labels].astype(str)).any(axis=1).sum())
    a, b = old[numeric].to_numpy(float), new[numeric].to_numpy(float)
    both_nan = np.isnan(a) & np.isnan(b)
    exact = (a == b) | both_nan
    cells = a.size
    lines = [f"{name}: {len(new)} rows, {cells} numeric cells, {int(exact.sum())} exactly equal, "
             f"{mismatched_labels} rows with differing labels"]
    if not exact.all():
        diff = np.where(exact, 0.0, np.abs(a - b))
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        rel = np.where(exact | np.isnan(diff), 0.0, diff / np.maximum(np.abs(a), np.abs(b)))
        lines.append(f"  max abs diff {np.nanmax(diff):.3e}, max rel diff {np.nanmax(rel):.3e}, NaN mismatches {nan_mismatch}")
        by_column = {c: int((~exact[:, i]).sum()) for i, c in enumerate(numeric) if (~exact[:, i]).any()}
        lines.append(f"  differing cells by column: {by_column}")
    return lines


def main(old_dir: Path, new_dir: Path) -> None:
    lines = compare_counts(read(old_dir / "counts.csv"), read(new_dir / "counts.csv"))
    for name in TABLES:
        lines += compare_table(name, read(old_dir / f"{name}.csv"), read(new_dir / f"{name}.csv"))
    old_inputs, new_inputs = read(old_dir / "inputs.csv"), read(new_dir / "inputs.csv")
    same = (old_inputs.path.tolist(), old_inputs.sha256.tolist()) == (new_inputs.location.tolist(), new_inputs.version.tolist())
    lines.append(f"inputs: {len(new_inputs)} files, paths and sha256 equal: {same}")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
