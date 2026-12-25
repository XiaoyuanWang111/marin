"""Finish the build: prompts.parquet (one row per task) and prompt_variants.parquet (one row per distinct
prompt, so every rollout's prompt_hash joins) from the per-file prompt parts, and the sha256 list of every output.

Usage: python -I rollout_finalize.py BUILD_DIR SHA_LIST_OUT
"""

import glob
import hashlib
import os
import re
import sys

import pandas as pd

KEY = ["task_id", "family", "subtype", "prompt_hash", "system_prompt", "rendered_system_header", "task_prompt",
       "prompt_messages_json", "n_prompt_messages", "n_prompt_assistant_messages", "n_system_tokens",
       "n_rendered_system_header_tokens", "n_task_prompt_tokens", "tools_sha256", "tools_chars"]


def template_key(task_prompt: str) -> str:
    """A rough template signature of a prompt: its first line with numbers, quoted text and single letters
    normalized. Used only to report how many prompt templates a family has when the record gives no subtype."""
    line = task_prompt.strip().split("\n", 1)[0][:80]
    line = re.sub(r"\d+(?:\.\d+)?", "N", line)
    line = re.sub(r'"[^"]*"|\'[^\']*\'|`[^`]*`', "Q", line)
    return line[:60]


def prompts_tables(build_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = sorted(glob.glob(os.path.join(build_dir, "prompt_parts", "*.parquet")))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    # n_prompt_tokens_exact differs between attempts of the same prompt only through the rendered header; keep
    # its range per prompt.
    agg = df.groupby(KEY, dropna=False).agg(n_rollouts=("n_rollouts", "sum"),
                                            n_prompt_tokens_exact_min=("n_prompt_tokens_exact", "min"),
                                            n_prompt_tokens_exact_max=("n_prompt_tokens_exact", "max")).reset_index()
    distinct = agg.groupby("task_id").agg(n_distinct_prompts=("prompt_hash", "nunique"),
                                          n_distinct_task_prompts=("task_prompt", "nunique"),
                                          n_distinct_system_headers=("rendered_system_header", "nunique"))
    top = agg.sort_values("n_rollouts", ascending=False).drop_duplicates("task_id").set_index("task_id")
    out = top.join(distinct).reset_index()
    out["n_rollouts_task"] = agg.groupby("task_id").n_rollouts.sum().reindex(out.task_id).to_numpy()
    out["prompt_template_key"] = out.task_prompt.map(template_key)
    variants = agg.sort_values(["family", "task_id", "n_rollouts"], ascending=[True, True, False])
    return out.sort_values(["family", "task_id"]).reset_index(drop=True), variants.reset_index(drop=True)


def sha_list(build_dir: str) -> list[str]:
    lines = []
    for path in sorted(glob.glob(os.path.join(build_dir, "**", "*"), recursive=True)):
        if not os.path.isfile(path):
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {os.path.getsize(path)}  {os.path.relpath(path, build_dir)}")
    return lines


def main() -> None:
    build_dir, sha_out = sys.argv[1], sys.argv[2]
    prompts, variants = prompts_tables(build_dir)
    prompts.to_parquet(os.path.join(build_dir, "prompts.parquet"), index=False, compression="zstd")
    variants.to_parquet(os.path.join(build_dir, "prompt_variants.parquet"), index=False, compression="zstd")
    print("prompt variants:", len(variants), "distinct prompts;", variants.prompt_hash.nunique(), "prompt hashes")
    print("prompts:", len(prompts), "tasks; tasks with more than one distinct prompt:",
          int((prompts.n_distinct_prompts > 1).sum()), "(task prompt differs:",
          int((prompts.n_distinct_task_prompts > 1).sum()), "; system header differs:",
          int((prompts.n_distinct_system_headers > 1).sum()), ")")
    with open(sha_out, "w") as f:
        f.write("\n".join(sha_list(build_dir)) + "\n")


if __name__ == "__main__":
    main()
