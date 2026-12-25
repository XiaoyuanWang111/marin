"""Per-run prompt keys for the prompt models: (run, task id) -> key of the task prompt text, its token count, prompt identity.

Usage: python -I build_run_prompts.py OUT_PARQUET PROMPTS_PARQUET|- PART [PART ...]
Reads the build's per-file prompt parts (one run each, named run@version@shard). No text is written: only
`text_key` (first 16 hex digits of sha256 of the task prompt, the embedding key) and `pkey` (the same of system
message + NUL + task prompt). If PROMPTS_PARQUET is given, checks that its one text per task id is among the
task's per-run texts and reports how many task ids have more than one text.
"""

import hashlib
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

from embed_prompts import text_key


def main() -> None:
    out, prompts_path, *parts = sys.argv[1:]
    frames = []
    for f in parts:
        d = pq.ParquetFile(f).read(columns=["task_id", "system_prompt", "task_prompt", "n_task_prompt_tokens"]).to_pandas()
        d["run"] = os.path.basename(f).split("@")[0]
        d["text_key"] = d.task_prompt.fillna("").map(text_key)
        d["pkey"] = [hashlib.sha256(((s or "") + "\x00" + (p or "")).encode()).hexdigest()[:16]
                     for s, p in zip(d.system_prompt, d.task_prompt)]
        frames.append(d[["run", "task_id", "text_key", "pkey", "n_task_prompt_tokens"]])
    k = pd.concat(frames).drop_duplicates(["run", "task_id", "text_key", "pkey"])
    dup = k.groupby(["run", "task_id"]).text_key.nunique()
    assert (dup == 1).all(), f"{int((dup > 1).sum())} (run, task) with two texts"
    tok = k.groupby("text_key").n_task_prompt_tokens.nunique()
    assert (tok == 1).all()
    k = k.drop_duplicates(["run", "task_id"]).rename(columns={"n_task_prompt_tokens": "tokens"})
    k.to_parquet(out, index=False)
    per_task = k.groupby("task_id").text_key.nunique()
    print(f"{len(parts)} parts; {len(k)} (run, task) rows; {k.task_id.nunique()} tasks; tasks with more than one "
          f"task-prompt text: {int((per_task > 1).sum())}")
    if prompts_path != "-":
        p = pd.read_parquet(prompts_path, columns=["task_id", "task_prompt"])
        p["text_key"] = p.task_prompt.fillna("").map(text_key)
        have = set(zip(k.task_id, k.text_key))
        ok = [(t, x) in have for t, x in zip(p.task_id, p.text_key)]
        print(f"prompts.parquet: {len(p)} tasks; its text is one of the task's per-run texts for {sum(ok)}; tasks in "
              f"prompts.parquet and not in the parts: {len(set(p.task_id) - set(k.task_id))}; in the parts and not in "
              f"prompts.parquet: {len(set(k.task_id) - set(p.task_id))}")


if __name__ == "__main__":
    main()
