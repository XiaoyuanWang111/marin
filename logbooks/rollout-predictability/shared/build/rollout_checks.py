"""Checks of the finished build.

Usage: python -I rollout_checks.py BUILD_DIR [SAMPLE_OUT]
Prints: coverage of graded rollouts (each found in exactly one conversation row), counts per family against the
attempt tables, model-token quantiles by family and label, the share of rollouts with reasoning text, and usable
pass/fail pairs at f in {0.1, 0.25, 0.5, 0.75, 0.9}. With SAMPLE_OUT, writes a digest of 20 rollouts per major
family for reading by eye (segment kinds, counts and the first and last characters of each segment); that file
holds dataset text and stays out of the repository.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)
MIN_PREFIX_TOKENS = 64
META = ["rollout_id", "attempt_id", "run", "arm", "task_id", "family", "group_id", "policy_step", "label",
        "stop_reason", "n_model_tokens", "n_response_tokens", "n_sampled_model_tokens", "n_history_model_tokens",
        "n_reasoning_tokens", "has_reasoning", "reasoning_complete", "answer_token", "answer_marker", "visible_start_token",
        "conversation_index", "masked_secrets", "exact_continuation", "has_unanswered_request",
        "unclosed_reasoning_turns", "n_model_turns", "n_sampled_turns", "advance_incomplete", "max_tokens"]
MAJOR = ["reasoning_gym", "polaris-53k", "swe-rebench-v2-1-repaired", "nemotron-terminal-pivot", "contrastive_solver",
         "tasktrove-dcagent-curriculum-easy", "tasktrove-curriculum_easy", "multi_solver", "math_tir"]


def load_meta(build_dir: str, folder: str = "rollouts") -> pd.DataFrame:
    parts = sorted(glob.glob(os.path.join(build_dir, folder, "*.parquet")))
    frames = []
    for p in parts:
        t = pd.read_parquet(p, columns=META)
        t["part"] = os.path.basename(p)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def usable_pairs(df: pd.DataFrame, length_col: str) -> pd.DataFrame:
    """Pass/fail pairs in the same group, by family and stratum, whose prefix at each f has >= 64 tokens."""
    rows = []
    for (fam, gid), g in df[df.label.isin(["pass", "fail"])].groupby(["family", "group_id"]):
        p = g[g.label == "pass"][length_col].to_numpy()
        f = g[g.label == "fail"]
        if len(p) == 0 or len(f) == 0:
            continue
        for stratum, ff in (("failure_completed", f[f.stop_reason == "stop"]),
                            ("failure_not_completed", f[f.stop_reason != "stop"])):
            if len(ff) == 0:
                continue
            shorter = np.minimum.outer(p, ff[length_col].to_numpy()).ravel()
            row = dict(family=fam, stratum=stratum, task=g.task_id.iloc[0], pairs=shorter.size)
            for fr in FRACTIONS:
                row[f"f{fr}"] = int((np.floor(fr * shorter) >= MIN_PREFIX_TOKENS).sum())
            rows.append(row)
    pairs = pd.DataFrame(rows)
    cols = ["pairs"] + [f"f{fr}" for fr in FRACTIONS]
    by = pairs.groupby(["family", "stratum"])[cols].sum()
    tasks = pairs.assign(**{c: pairs[c] > 0 for c in cols}).groupby(["family", "stratum"]).apply(
        lambda x: pd.Series({f"tasks_{c}": x.loc[x[c], "task"].nunique() for c in cols}))
    return by.join(tasks)


def digest(build_dir: str, df: pd.DataFrame, out_path: str) -> None:
    rng = np.random.default_rng(20261225)
    with open(out_path, "w") as out:
        for fam in MAJOR:
            ids = df[df.family == fam].rollout_id.to_numpy()
            pick = set(rng.choice(ids, size=min(20, len(ids)), replace=False))
            sel = df[df.rollout_id.isin(pick)]
            for part, g in sel.groupby("part"):
                t = pq.read_table(os.path.join(build_dir, "rollouts", part)).to_pandas()
                for _, r in t[t.rollout_id.isin(g.rollout_id)].iterrows():
                    out.write(f"\n===== {fam} {r.rollout_id} label={r.label} grade={r.task_grade} stop={r.stop_reason} "
                              f"model_tokens={r.n_model_tokens} turns={r.n_model_turns} sampled={r.n_sampled_turns} "
                              f"answer={r.answer_marker}@{r.answer_char}c/{r.answer_token}t "
                              f"visible@{r.visible_start_char}c/{r.visible_start_token}t\n")
                    model_text = ""
                    for s in r.segments:
                        txt = s["text"]
                        if s["role"] == "assistant" and s["kind"] != "tool_result":
                            model_text += txt
                        out.write(f"  [{s['turn']}] {s['role']}/{s['kind']}/{s['source']} n={s['n_tokens']} "
                                  f"chars={len(txt)}/{s['orig_chars']}: {txt[:100]!r} ... {txt[-60:]!r}\n")
                    if r.answer_char >= 0:
                        out.write(f"  ANSWER AT: {model_text[r.answer_char:r.answer_char + 80]!r}\n")
                        out.write(f"  BEFORE ANSWER: {model_text[max(0, r.answer_char - 80):r.answer_char]!r}\n")


def main() -> None:
    build_dir = sys.argv[1]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 30)
    df = load_meta(build_dir)
    att = pd.read_parquet(os.path.join(build_dir, "attempts.parquet"))
    graded = att[att.outcome_status == "graded"]
    print("## coverage")
    print("conversation rows written:", len(df), "distinct rollouts:", df.rollout_id.nunique(),
          "conversation_index values:", df.conversation_index.value_counts().to_dict())
    dup = df[df.rollout_id.duplicated(keep=False)]
    print("rollouts in more than one conversation row:", dup.rollout_id.nunique())
    missing = graded[~graded.rollout_id.isin(df.rollout_id)]
    print("graded attempts with no conversation row:", len(missing))
    if len(missing):
        print(missing.groupby(["family", "stop_reason"]).size().to_string())
        print("by run:", missing.groupby("run").size().to_dict())
    extra = df[~df.rollout_id.isin(graded.rollout_id)]
    print("rows not matching a graded attempt:", len(extra))
    print("\n## per family: build vs attempt tables (graded rows)")
    c = pd.DataFrame({"attempt_tables": graded.groupby("family").size(), "build": df.groupby("family").size()})
    c["missing"] = c.attempt_tables - c.build
    print(c.fillna(0).astype(int).sort_values("attempt_tables", ascending=False).to_string())
    print("\nby label:", pd.crosstab(df.family, df.label).to_string(), sep="\n")
    print("\n## model tokens by family and label (quantiles 0.1, 0.25, 0.5, 0.75, 0.9, max)")
    q = df.groupby(["family", "label"]).n_model_tokens.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    q["max"] = df.groupby(["family", "label"]).n_model_tokens.max()
    q["n"] = df.groupby(["family", "label"]).size()
    print(q.round(0).astype(int).to_string())
    print("\n## reasoning text")
    r = df.groupby("family").agg(rollouts=("label", "size"), share_with_reasoning=("has_reasoning", "mean"),
                                 share_reasoning_complete=("reasoning_complete", "mean"),
                                 reasoning_token_share=("n_reasoning_tokens", "sum"),
                                 model_tokens=("n_model_tokens", "sum"),
                                 history_token_share=("n_history_model_tokens", "sum"),
                                 masked=("masked_secrets", lambda s: int((s != "").sum())),
                                 unclosed_reasoning=("unclosed_reasoning_turns", lambda s: int((s > 0).sum())),
                                 exact_continuation_false=("exact_continuation", lambda s: int((s == False).sum())),  # noqa: E712
                                 exact_continuation_checked=("exact_continuation", lambda s: int(s.notna().sum())))
    r["reasoning_token_share"] /= r.model_tokens
    r["history_token_share"] /= r.model_tokens
    print(r.round(4).to_string())
    delta = df.n_model_tokens - df.n_response_tokens
    print("rollouts whose stored model tokens differ from the records' response tokens:", int((delta != 0).sum()),
          "all masked:", bool((df.loc[delta != 0, "masked_secrets"] != "").all()),
          "sum of differences:", int(delta.sum()), "of", int(df.n_response_tokens.sum()))
    print("\n## final-answer markers (single-answer families)")
    print(df.groupby(["family", "answer_marker"]).size().to_string())
    df["length_before_answer"] = np.where(df.answer_token >= 0, df.answer_token, df.n_model_tokens)
    df.loc[df.answer_marker == "none", "length_before_answer"] = df.n_model_tokens
    print("\n## usable pairs: prefix of the shorter attempt has >= 64 model tokens; length = tokens before the "
          "final answer (single-answer families) or all model tokens (others)")
    print(usable_pairs(df, "length_before_answer").to_string())
    print("\n## the same with length = all model tokens")
    print(usable_pairs(df, "n_model_tokens").to_string())
    sf_dir = os.path.join(build_dir, "rollouts_submission_failure")
    if os.path.isdir(sf_dir) and os.listdir(sf_dir):
        sf = load_meta(build_dir, "rollouts_submission_failure")
        sf_att = att[att.outcome_status == "submission_failure"]
        print("\n## scored submission failures (reward 0.0, label none), kept apart")
        print("rows:", len(sf), "distinct:", sf.rollout_id.nunique(), "attempt rows:", len(sf_att),
              "missing:", int((~sf_att.rollout_id.isin(sf.rollout_id)).sum()))
        g = sf.groupby(["family", "stop_reason"])
        print(pd.DataFrame({"n": g.size(), "median_tokens": g.n_model_tokens.median(),
                            "share_with_reasoning": g.has_reasoning.mean().round(3),
                            "answer_found": g.answer_marker.agg(lambda x: int(x.isin(["boxed", "visible_start"]).sum()))
                            }).to_string())
        both = pd.concat([df, sf.assign(label="fail")], ignore_index=True)
        both["length_before_answer"] = np.where(both.answer_token >= 0, both.answer_token, both.n_model_tokens)
        both.loc[both.answer_marker == "none", "length_before_answer"] = both.n_model_tokens
        print("\n## usable pairs with the submission failures counted as failures (length before the final answer)")
        print(usable_pairs(both, "length_before_answer").to_string())
    if len(sys.argv) > 2:
        digest(build_dir, df, sys.argv[2])


if __name__ == "__main__":
    main()
