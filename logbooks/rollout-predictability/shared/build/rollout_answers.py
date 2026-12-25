"""Alternative final-answer cuts for single-answer families (a post-pass over the built rollouts).

Usage: python -I rollout_answers.py BUILD_DIR TOKENIZER_JSON
Writes BUILD_DIR/answer_offsets.parquet, one row per rollout of polaris-53k, reasoning_gym and math_tir, with
several cut points in the model text (the concatenation, in order, of the text of every model segment) and the
model tokens before each. Choose the cut in the analysis; attempts read by eye show why one cut
is not enough:
  visible_start   start of the final turn's visible text (just after its reasoning);
  last_boxed      the last ``\\boxed{`` of the final visible text (the build's ``answer_char``);
  first_boxed     the first ``\\boxed{`` anywhere in the model text, reasoning included (Polaris reasoning often
                  ends with "Thus the answer is \\boxed{...}" before the visible text repeats it);
  first_phrase    the first answer phrase ("final answer", "the answer is", "answer:" and similar) in the final
                  turn's model text, reasoning included; often early, where the model restates the instructions;
  last_phrase     the last such phrase in the final turn (reasoning_gym reasoning usually ends "So answer: 313.").
Token offsets inside a segment are the segment's leading delimiter tokens plus a re-tokenization of its text up to
the cut, so they can be off by a token or two; offsets at segment boundaries are exact.
"""

import glob
import os
import re
import sys

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
from rollout_build import DELIMITERS, Tok  # noqa: E402
from rollout_extract import SINGLE_ANSWER_FAMILIES  # noqa: E402

BOXED = re.compile(r"\\boxed\s*\{")
PHRASE = re.compile(r"(?i)\b(?:final answer|the answer is|answer is|answer\s*[:=]|answer would be|answer should be)")
COLS = ["rollout_id", "family", "label", "n_model_tokens", "visible_start_char", "visible_start_token", "answer_char",
        "answer_token", "answer_marker", "segments", "model_token_ids"]


def cuts(row, tok: Tok) -> dict:
    model = [s for s in row.segments if s["role"] == "assistant" and s["kind"] != "tool_result"]
    starts, char, t = [], 0, 0
    ids = row.model_token_ids
    for s in model:
        starts.append((char, t))
        char += len(s["text"])
        t += s["n_tokens"]
    last_turn = model[-1]["turn"] if model else -1

    def token_at(k: int, seg_index: int) -> int:
        c0, t0 = starts[seg_index]
        seg_ids = ids[t0:t0 + model[seg_index]["n_tokens"]]
        lead = 0
        while lead < len(seg_ids) and seg_ids[lead] in DELIMITERS:
            lead += 1
        return t0 + lead + len(tok.encode(model[seg_index]["text"][:k - c0]))

    out = dict(first_boxed_char=-1, first_boxed_token=-1, first_phrase_char=-1, first_phrase_token=-1,
               first_phrase="", last_phrase_char=-1, last_phrase_token=-1, last_phrase="")
    for i, s in enumerate(model):
        if out["first_boxed_char"] < 0 and (m := BOXED.search(s["text"])):
            k = starts[i][0] + m.start()
            out.update(first_boxed_char=k, first_boxed_token=token_at(k, i))
        if s["turn"] != last_turn:
            continue
        found = list(PHRASE.finditer(s["text"]))
        if found and out["first_phrase_char"] < 0:
            k = starts[i][0] + found[0].start()
            out.update(first_phrase_char=k, first_phrase_token=token_at(k, i), first_phrase=found[0].group(0).lower())
        if found:
            k = starts[i][0] + found[-1].start()
            out.update(last_phrase_char=k, last_phrase_token=token_at(k, i), last_phrase=found[-1].group(0).lower())
    return out


def main() -> None:
    build_dir = sys.argv[1]
    tok = Tok(sys.argv[2])
    rows = []
    for path in sorted(glob.glob(os.path.join(build_dir, "rollouts", "*.parquet"))):
        fams = pq.read_table(path, columns=["family"]).column("family").to_pylist()
        if not SINGLE_ANSWER_FAMILIES.intersection(fams):
            continue
        df = pq.read_table(path, columns=COLS).to_pandas()
        for r in df[df.family.isin(SINGLE_ANSWER_FAMILIES)].itertuples():
            rows.append(dict(rollout_id=r.rollout_id, family=r.family, label=r.label, n_model_tokens=r.n_model_tokens,
                             visible_start_char=r.visible_start_char, visible_start_token=r.visible_start_token,
                             last_boxed_char=r.answer_char if r.answer_marker == "boxed" else -1,
                             last_boxed_token=r.answer_token if r.answer_marker == "boxed" else -1,
                             **cuts(r, tok)))
    out = pd.DataFrame(rows)
    out.to_parquet(os.path.join(build_dir, "answer_offsets.parquet"), index=False)
    pd.set_option("display.width", 250)
    print("rows", len(out))
    cols = ["visible_start_token", "last_boxed_token", "first_boxed_token", "first_phrase_token", "last_phrase_token"]
    found = out.assign(**{c: out[c] >= 0 for c in cols})
    print("share of rollouts where each cut is found:")
    print(found.groupby("family")[cols].mean().round(4).to_string())
    for col in cols:
        x = out[out[col] >= 0]
        share = (x[col] / x.n_model_tokens).groupby(x.family).quantile([0.1, 0.5, 0.9]).unstack()
        print(f"\n{col} as a share of all model tokens (quantiles 0.1, 0.5, 0.9):\n{share.round(3).to_string()}")
    print("\nfirst phrases:", out.first_phrase.value_counts().head(12).to_dict())
    print("last phrases:", out.last_phrase.value_counts().head(12).to_dict())


if __name__ == "__main__":
    main()
