"""Write the screen group of every (run, task): the eligible step-1 group whose first labelled attempt finished first.

The choice is made by the functions of `../reproduce/predictability_report.py` on the raw attempt tables (the
build has no finish times), so the token table follows the same definition as the prompt-model analysis and the
reproduction script.

Usage: python -I screen_group_ids.py REPRODUCE_DIR ATTEMPTS_ROOT OUT_CSV
"""
import sys

import pandas as pd

sys.path.insert(0, sys.argv[1])
import predictability_report as pr  # noqa: E402

source, files = pr.local_attempt_tables(pr.Path(sys.argv[2]))
raw = pd.concat([pr.read_attempts(f) for f in files], ignore_index=True)
labelled, _ = pr.labelled_attempts(raw)
screens = pr.screen_groups(pr.group_table(labelled))
out = screens[["run", "task_id", "group_id", "n_pf", "state"]].copy()
out["run"] = out.run.str.split("/").str[0]
out.to_csv(sys.argv[3], index=False)
print("screen groups:", len(out), "| runs:", out.run.nunique(), "| tasks:", out.task_id.nunique())
