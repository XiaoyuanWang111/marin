# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Show that checkpoint-scores/best.json stops updating once a benchmark has no shared trial.

Six complete checkpoint receipts with rising scores. In each of the first five, a different tb2 row's three trials
are missing (12 of 15 graded, the eligibility floor); the sixth has every trial.

    uv run --frozen python reproduce_best_json_stops.py
"""

import json
import tempfile

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.rl_mini import MINI_LITE_EVALUATIONS
from experiments.post_training.rl_mini_scoring import _read_scores, _write_best

TB2_ROWS, TB2_TRIALS, OTHER_TRIALS = 5, 3, 12


def receipt(step: int, missing_tb2_row: int | None) -> dict:
    value = step / 100
    scores = {}
    for name in MINI_LITE_EVALUATIONS:
        keys = [(name, f"row-{index}", 0) for index in range(OTHER_TRIALS)]
        if name == "tb2":
            keys = [(name, f"row-{row}", trial) for row in range(TB2_ROWS) for trial in range(TB2_TRIALS)]
            keys = [key for key in keys if key[1] != f"row-{missing_tb2_row}"]
        scores[name] = dict(trial_reduction=["mean", None], trial_scores={json.dumps(key): [value, 1.0] for key in keys})
    return dict(
        step=step, attempt_id="a", export_path=f"export/{step}", settings_key="k", pooled_score=value, scores=scores
    )


root = StoragePath(tempfile.mkdtemp()) / "checkpoint-scores"
for index, step in enumerate(range(5, 35, 5)):
    path = root / "a" / f"{step}.json"
    path.parent.mkdirs()
    path.write_text(json.dumps(receipt(step, index if index < TB2_ROWS else None)))
    _write_best(root, _read_scores(root), "k")
    best = json.loads((root / "best.json").read_text())
    shared = best["common_trials"]["tb2"]
    print(f"scored step {step:2d} (pooled {step / 100:.2f}): best.json step {best['step']}, tb2 shared {shared}")
