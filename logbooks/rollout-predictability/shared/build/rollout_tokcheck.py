"""Check the pinned tokenizer against the token ids the records carry.

Usage: python -I rollout_tokcheck.py TOKENIZER_JSON CONV_PARQUET [CONV_PARQUET ...]
For every assistant turn with a generation record:
  - every token id is below the vocabulary size;
  - the decoded visible text (response without reasoning and tool-call spans) equals the message content;
  - re-tokenizing each decoded span gives the sampled count (delimiters excluded);
For assistant turns without a generation (history re-sent by the harness): the re-tokenized count of the visible
content against the exact count of the same message in the final prompt's header blocks.
Prints agreement rates. Reads only; writes nothing.
"""

import json
import os
import sys
from collections import Counter

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
from rollout_extract import (  # noqa: E402
    END_HEADER,
    END_OF_TEXT,
    EOT,
    START_HEADER,
    VOCAB_SIZE,
    Kind,
    run_text,
    split_response_tokens,
)
from rollout_build import Tok  # noqa: E402

DELIMS = {128002, 128003, 128005, 128011, EOT, END_OF_TEXT}


def header_blocks(ids: list[int]) -> list[tuple[str, list[int]]]:
    """(role, content ids) of each <|start_header_id|> block, content without the trailing <|eot_id|>."""
    starts = [i for i, t in enumerate(ids) if t == START_HEADER]
    blocks = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(ids)
        try:
            h = ids.index(END_HEADER, s, e)
        except ValueError:
            continue
        blocks.append((ids[s + 1:h], ids[h + 1:e]))
    return blocks


def main() -> None:
    tok = Tok(sys.argv[1])
    c = Counter()
    diffs = Counter()
    for path in sys.argv[2:]:
        pf = pq.ParquetFile(path)
        for rg in range(pf.metadata.num_row_groups):
            for row in pf.read_row_group(rg, columns=["messages"]).to_pylist():
                msgs = row["messages"]
                gens = [(i, m) for i, m in enumerate(msgs) if m["generation"] is not None]
                for i, m in gens:
                    g = m["generation"]
                    ids = g["response_token_ids"]
                    c["turns"] += 1
                    c["tokens"] += len(ids)
                    c["ids_out_of_vocab"] += sum(1 for t in ids + g["prompt_token_ids"] if t >= VOCAB_SIZE or t < 0)
                    c["logprobs_aligned"] += g["logprobs"] is not None and len(g["logprobs"]) == len(ids)
                    c["policy_steps_aligned"] += (g["response_policy_steps"] is not None
                                                  and len(g["response_policy_steps"]) == len(ids))
                    runs = split_response_tokens(ids)
                    visible = "".join(run_text(tok.decode, k, r) for k, r in runs if k == Kind.TEXT)
                    content = (m["message"] or {}).get("content") or ""
                    c["visible_eq_content"] += visible.strip() == content.strip()
                    c["visible_eq_content_or_tools"] += (visible.strip() == content.strip()
                                                         or (not content.strip() and (m["message"] or {}).get("tool_calls")))
                    for k, r in runs:
                        body = [t for t in r if t not in DELIMS]
                        if not body:
                            continue
                        text = tok.decode(body)
                        n = tok.count(text)
                        c["spans"] += 1
                        c["span_tokens"] += len(body)
                        c["span_count_equal"] += n == len(body)
                        c["span_ids_equal"] += tok.t.encode(text, add_special_tokens=False).ids == body
                        diffs[max(-5, min(5, n - len(body)))] += 1
                        c["span_abs_diff"] += abs(n - len(body))
                if not gens:
                    continue
                last = gens[-1][1]["generation"]
                hist = [m for m in msgs[:gens[-1][0]] if m["message"] is not None and m["message"]["role"] == "assistant"
                        and m["generation"] is None]
                if not hist:
                    continue
                blocks = [b for b in header_blocks(last["prompt_token_ids"]) if tok.decode(b[0]).strip() == "assistant"]
                blocks = blocks[:-1]  # the last block is the open header of the turn being generated
                c["history_conversations"] += 1
                if len(blocks) != len([m for m in msgs[:gens[-1][0]] if m["message"] is not None
                                       and m["message"]["role"] == "assistant"]):
                    c["history_block_count_mismatch"] += 1
                    continue
                for m, (_, body) in zip(hist, blocks):
                    if body and tok.decode(body[:1]) == "\n":
                        body = body[1:]  # the template's newline after the header
                    if body and body[-1] == EOT:
                        body = body[:-1]
                    exact = len(body)
                    text = (m["message"]["content"] or "").strip()
                    n = tok.count(text) if not m["message"]["tool_calls"] else None
                    if n is None:
                        continue
                    c["history_turns"] += 1
                    c["history_tokens_exact"] += exact
                    c["history_tokens_recount"] += n
                    c["history_count_equal"] += n == exact
                    c["history_decoded_eq_content"] += tok.decode([t for t in body if t != EOT]).strip() == text
    print(json.dumps(dict(c), indent=1))
    print("re-tokenized minus sampled count per span (clipped to +-5):", dict(sorted(diffs.items())))


if __name__ == "__main__":
    main()
