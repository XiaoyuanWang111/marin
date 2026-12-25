"""Stream build of the record set from the public Mochi rollout conversations.

For each ``rollout_conversations`` file of open-athena/mochi-rl-105-loop-judge-rollouts-redacted at the pinned
commit: download it, check size and sha256 against the saved file list, keep the conversations of graded
attempts, write compact parts, delete the download, and append to a ledger. Resumable: files already in the
ledger are skipped.

Usage:
  python -I rollout_build.py stream FILE_LIST ATTEMPTS_PARQUET TOKENIZER_JSON OUT_DIR --dl-dir DIR [--workers 3] [--limit N]
  python -I rollout_build.py one CONV_PARQUET RUN ATTEMPTS_PARQUET TOKENIZER_JSON OUT_DIR

The downloaded files are untrusted data: they are only parsed as Parquet, and nothing in them is executed.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from array import array
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import takewhile
from dataclasses import asdict, replace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
from rollout_extract import (  # noqa: E402
    END_OF_TEXT,
    EOT,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    SINGLE_ANSWER_FAMILIES,
    START_HEADER,
    END_HEADER,
    END_THINK,
    START_THINK,
    Kind,
    TokenSource,
    answer_offsets,
    conversation_segments,
    cut_text,
    is_model_segment,
    mask_secrets,
    render_tool_call,
    split_prompt,
)

REPO = "open-athena/mochi-rl-105-loop-judge-rollouts-redacted"
COMMIT = "2a7d690c8284d96e26424026a074e5279154951b"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{COMMIT}/"
ATTEMPT_FIELDS = ["run", "arm", "attempt_id", "rollout_id", "task_id", "family", "subtype", "group_id",
                  "policy_step", "repetition_index", "retry_index", "label", "task_grade", "outcome_reward",
                  "stop_reason", "max_tokens", "advance_incomplete", "outcome_status"]
# Attempts whose conversations are extracted. Graded rows make the record set; submission failures (reward 0.0,
# scored as failures by Marin's evaluation contract, label none here) go to a separate folder.
GRADED = "graded"
SUBMISSION_FAILURE = "submission_failure"
EXTRACTED_STATUSES = (GRADED, SUBMISSION_FAILURE)
OUTPUT_DIRS = {GRADED: "rollouts", SUBMISSION_FAILURE: "rollouts_submission_failure"}

DELIMITERS = frozenset({START_THINK, END_THINK, TOOL_CALL_OPEN, TOOL_CALL_CLOSE, EOT, END_OF_TEXT})
SEGMENT_TYPE = pa.list_(pa.struct([
    ("role", pa.string()), ("kind", pa.string()), ("text", pa.large_string()), ("n_tokens", pa.int32()),
    ("turn", pa.int32()), ("source", pa.string()), ("orig_chars", pa.int64()),
]))


# ---------------------------------------------------------------- tokenizer


class Tok:
    def __init__(self, path: str):
        from tokenizers import Tokenizer  # optional dependency of this script only

        self.t = Tokenizer.from_file(path)

    def decode(self, ids) -> str:
        return self.t.decode(list(ids), skip_special_tokens=False)

    def encode(self, text: str) -> list[int]:
        return self.t.encode(text, add_special_tokens=False).ids if text else []

    def count(self, text: str) -> int:
        return len(self.encode(text))


# ---------------------------------------------------------------- one file


def contains_in_order(haystack: list[int], needles: list[list[int]]) -> bool:
    """Whether every needle occurs in haystack, in order, without overlap."""
    hay = array("q", haystack).tobytes()
    pos = 0
    for n in needles:
        if not n:
            continue
        sub = array("q", n).tobytes()
        k = hay.find(sub, pos)
        while k >= 0 and k % 8:
            k = hay.find(sub, k + 1)
        if k < 0:
            return False
        pos = k + len(sub)
    return True


def system_header_text(tok: Tok, prompt_ids: list[int]) -> tuple[str, int]:
    """Text and token count of the first header block when it is a system block rendered by the template."""
    if len(prompt_ids) < 3 or prompt_ids[1] != START_HEADER:
        return "", 0
    try:
        end_h = prompt_ids.index(END_HEADER, 1)
        end = prompt_ids.index(EOT, end_h)
    except ValueError:
        return "", 0
    if tok.decode(prompt_ids[2:end_h]).strip() != "system":
        return "", 0
    return tok.decode(prompt_ids[end_h + 1:end]), end - end_h - 1


def prompt_record(tok: Tok, messages: list[dict]) -> dict:
    split = split_prompt(messages)
    system = "\n\n".join(m["content"] or m["content_json"] or "" for m in split.prompt if m["role"] == "system")
    task = "\n\n".join(m["content"] or m["content_json"] or "" for m in split.prompt if m["role"] == "user")
    context = json.dumps([{"role": m["role"], "content": m["content"] if m["content"] is not None else m["content_json"],
                           "tool_calls": [render_tool_call(c) for c in m["tool_calls"] or []]}
                          for m in split.prompt], ensure_ascii=False)
    first_gen = next((m["generation"] for m in messages if m["generation"] is not None), None)
    header, n_header = ("", 0) if first_gen is None else system_header_text(tok, first_gen["prompt_token_ids"])
    tools = ""
    if first_gen is not None:
        tools = json.dumps(json.loads(first_gen["request_options_json"]).get("tools") or [], sort_keys=True)
    header = mask_secrets(header)[0]
    key = hashlib.sha256(json.dumps([context, header], ensure_ascii=False).encode()).hexdigest()[:16]
    return dict(prompt_hash=key, system_prompt=system, rendered_system_header=header, task_prompt=task,
                prompt_messages_json=context,
                n_prompt_messages=len(split.prompt),
                n_prompt_assistant_messages=sum(1 for m in split.prompt if m["role"] == "assistant"),
                n_system_tokens=tok.count(system),
                n_rendered_system_header_tokens=n_header, n_task_prompt_tokens=tok.count(task),
                n_prompt_tokens_exact=-1 if first_gen is None else len(first_gen["prompt_token_ids"]),
                tools_sha256=hashlib.sha256(tools.encode()).hexdigest()[:16], tools_chars=len(tools))


def masked(segs: list, masks: Counter, tok: "Tok") -> list:
    """Mask secret-shaped strings in segment texts. A masked model segment gets the ids of its masked text
    between its original delimiter tokens, so its count is no longer the sampled count (the rollout's
    ``masked_secrets`` says so)."""
    out = []
    for s in segs:
        text, counts = mask_secrets(s.text)
        if not counts:
            out.append(s)
            continue
        for kind, n in counts.items():
            masks[f"{s.kind.value}:{kind}"] += n
        if not s.ids:
            out.append(replace(s, text=text))
            continue
        lead = list(takewhile(lambda t: t in DELIMITERS, s.ids))
        trail = list(takewhile(lambda t: t in DELIMITERS, reversed(s.ids[len(lead):])))[::-1]
        ids = tuple(lead + tok.encode(text) + trail)
        out.append(replace(s, text=text, ids=ids, n_tokens=len(ids)))
    return out


def rollout_record(tok: Tok, attempt: dict, conv: dict) -> tuple[dict, dict]:
    messages = conv["messages"]
    masks = Counter()
    segs = masked(conversation_segments(messages, tok.decode, tok.encode), masks, tok)
    gens = [m["generation"] for m in messages if m["generation"] is not None]
    model = [s for s in segs if is_model_segment(s)]
    n_model_turns = len({s.turn for s in model})
    exact = None
    if len(gens) > 1:
        exact = contains_in_order(gens[-1]["prompt_token_ids"], [g["response_token_ids"] for g in gens[:-1]])
    offsets = answer_offsets(segs, tok.encode)
    if attempt["family"] not in SINGLE_ANSWER_FAMILIES:
        offsets = None
    out_segments = []
    model_ids: list[int] = []
    for s in segs:
        text = cut_text(s.text) if s.kind == Kind.TOOL_RESULT else s.text
        d = dict(asdict(s), kind=s.kind.value, source=s.source.value, text=text)
        del d["ids"]
        out_segments.append(d)
        if is_model_segment(s):
            model_ids.extend(s.ids)
    assert len(model_ids) == sum(s.n_tokens for s in model)
    rec = dict(
        {k: attempt[k] for k in ATTEMPT_FIELDS},
        conversation_index=conv["conversation_index"],
        n_messages=len(messages),
        n_model_turns=n_model_turns,
        n_sampled_turns=len(gens),
        n_model_tokens=sum(s.n_tokens for s in model),
        n_response_tokens=sum(len(g["response_token_ids"]) for g in gens),
        n_sampled_model_tokens=sum(s.n_tokens for s in model if s.source == TokenSource.SAMPLED),
        n_history_model_tokens=sum(s.n_tokens for s in model if s.source == TokenSource.HISTORY),
        n_reasoning_tokens=sum(s.n_tokens for s in model if s.kind == Kind.REASONING),
        n_tool_call_tokens=sum(s.n_tokens for s in model if s.kind == Kind.TOOL_CALL),
        n_observation_tokens=sum(s.n_tokens for s in segs if s.kind == Kind.TOOL_RESULT),
        n_observation_chars=sum(s.orig_chars for s in segs if s.kind == Kind.TOOL_RESULT),
        has_reasoning=any(s.kind == Kind.REASONING for s in model),
        sampled_turns_with_reasoning=sum(1 for g in gens if START_THINK in g["response_token_ids"]),
        reasoning_complete=all(s.source == TokenSource.SAMPLED for s in model),
        exact_continuation=exact,
        last_generation_stop=None if not gens else gens[-1]["stop_reason"],
        last_response_ends_eot=bool(gens) and bool(gens[-1]["response_token_ids"])
        and gens[-1]["response_token_ids"][-1] == EOT,
        n_turn_grades=sum(len(g["grades"]) for g in gens),
        has_unanswered_request=conv["unanswered_request"] is not None,
        n_invalid_messages=sum(1 for m in messages if m["message"] is None),
        unclosed_reasoning_turns=sum(1 for g in gens if START_THINK in g["response_token_ids"]
                                     and g["response_token_ids"].count(START_THINK)
                                     > g["response_token_ids"].count(END_THINK)),
        masked_secrets=json.dumps(dict(masks), sort_keys=True) if masks else "",
        visible_start_char=-1 if offsets is None else offsets.visible_start_char,
        visible_start_token=-1 if offsets is None else offsets.visible_start_token,
        answer_char=-1 if offsets is None else offsets.answer_char,
        answer_token=-1 if offsets is None else offsets.answer_token,
        answer_marker="n/a" if offsets is None else offsets.marker,
        segments=out_segments,
        model_token_ids=model_ids,
    )
    prompt = prompt_record(tok, messages)
    rec["prompt_hash"] = prompt["prompt_hash"]
    prompt.update(task_id=attempt["task_id"], family=attempt["family"], subtype=attempt["subtype"])
    return rec, prompt


def process_file(path: str, run: str, attempts: dict[str, dict], tok: Tok) -> tuple[list[dict], list[dict], dict]:
    """Records of the extracted rollouts in one conversation file, prompt records of the graded ones, and counts."""
    pf = pq.ParquetFile(path)
    counts = Counter()
    rollouts, prompts = [], []
    for rg in range(pf.metadata.num_row_groups):
        keys = pf.read_row_group(rg, columns=["attempt_id", "rollout_id", "conversation_index"]).to_pylist()
        counts["rows"] += len(keys)
        keep = [i for i, k in enumerate(keys) if k["rollout_id"] in attempts]
        counts["rows_not_extracted"] += len(keys) - len(keep)
        if not keep:
            continue
        table = pf.read_row_group(rg, columns=["attempt_id", "rollout_id", "conversation_index", "messages",
                                               "unanswered_request"])
        for i in keep:
            conv = table.slice(i, 1).to_pylist()[0]
            attempt = attempts[conv["rollout_id"]]
            if attempt["attempt_id"] != conv["attempt_id"] or attempt["run"] != run:
                counts["key_mismatch"] += 1
                continue
            rec, prompt = rollout_record(tok, attempt, conv)
            rollouts.append(rec)
            counts[f"{attempt['outcome_status']}_rows"] += 1
            if attempt["outcome_status"] == GRADED:
                prompts.append(prompt)
    return rollouts, prompts, dict(counts)


PROMPT_COUNT_FIELDS = ["task_id", "family", "subtype", "prompt_hash", "system_prompt", "rendered_system_header",
                       "task_prompt", "prompt_messages_json", "n_prompt_messages", "n_prompt_assistant_messages",
                       "n_system_tokens", "n_rendered_system_header_tokens", "n_task_prompt_tokens",
                       "n_prompt_tokens_exact", "tools_sha256", "tools_chars"]


def write_rollouts(rollouts: list[dict], path: str) -> int:
    df = pd.DataFrame(rollouts)
    # Columns that can be all-null in one part get fixed types, so the parts concatenate.
    special = {"segments": SEGMENT_TYPE, "model_token_ids": pa.list_(pa.int32()), "exact_continuation": pa.bool_(),
               "subtype": pa.string(), "task_grade": pa.float64(), "outcome_reward": pa.float64(),
               "last_generation_stop": pa.string(), "advance_incomplete": pa.float64()}
    fields = [pa.field(c, special[c]) if c in special else
              pa.field(c, pa.Schema.from_pandas(df[[c]], preserve_index=False).field(c).type)
              for c in df.columns]
    table = pa.Table.from_pandas(df, schema=pa.schema(fields), preserve_index=False)
    pq.write_table(table, path, compression="zstd", compression_level=6, row_group_size=256)
    return os.path.getsize(path)


def write_parts(rollouts: list[dict], prompts: list[dict], out_dir: str, part: str) -> int:
    for d in [*OUTPUT_DIRS.values(), "prompt_parts"]:
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    nbytes = 0
    for status, d in OUTPUT_DIRS.items():
        rows = [r for r in rollouts if r["outcome_status"] == status]
        if rows:
            nbytes += write_rollouts(rows, os.path.join(out_dir, d, part + ".parquet"))
    if prompts:
        pdf = pd.DataFrame(prompts)[PROMPT_COUNT_FIELDS]
        pdf = pdf.groupby([c for c in PROMPT_COUNT_FIELDS], dropna=False).size().rename("n_rollouts").reset_index()
        path = os.path.join(out_dir, "prompt_parts", part + ".parquet")
        pdf.to_parquet(path, index=False, compression="zstd")
        nbytes += os.path.getsize(path)
    return nbytes


# ---------------------------------------------------------------- streaming


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(rel_path: str, size: int, sha: str, dest: str, log) -> None:
    """Fetch one file at the pinned commit; at most 6 tries with backoff on HTTP errors and short reads."""
    url = BASE_URL + rel_path
    for attempt in range(6):
        res = subprocess.run(["curl", "-sS", "-L", "--fail", "--max-time", "1800", "-o", dest, "-w", "%{http_code}",
                              url], capture_output=True, text=True)
        code = res.stdout.strip()
        if res.returncode == 0 and os.path.getsize(dest) == size:
            got = sha256_of(dest)
            if got == sha:
                return
            log(f"sha256 mismatch {rel_path}: {got}")
        else:
            log(f"download failed {rel_path}: rc={res.returncode} http={code} {res.stderr.strip()[:200]}")
        time.sleep(min(600, 30 * 2 ** attempt))
    raise RuntimeError(f"could not download {rel_path}")


_WORKER: dict = {}


def worker_init(attempts_path: str, tokenizer_path: str) -> None:
    att = pd.read_parquet(attempts_path)
    att = att[att.outcome_status.isin(EXTRACTED_STATUSES)][ATTEMPT_FIELDS]
    _WORKER["attempts"] = {r["rollout_id"]: r for r in att.to_dict("records")}
    _WORKER["tok"] = Tok(tokenizer_path)


def part_name(rel_path: str) -> str:
    run, version, _, shard = rel_path.split("/")
    return f"{run}@{version}@{shard.removesuffix('.parquet')}"


def worker_job(entry: dict, out_dir: str, dl_root: str) -> dict:
    t0 = time.time()
    rel = entry["path"]
    run = rel.split("/")[0]
    dl_dir = os.path.join(dl_root, part_name(rel))
    os.makedirs(dl_dir, exist_ok=True)
    dest = os.path.join(dl_dir, "data.parquet")
    msgs = []
    download(rel, entry["size"], entry["sha256"], dest, msgs.append)
    t1 = time.time()
    try:
        rollouts, prompts, counts = process_file(dest, run, _WORKER["attempts"], _WORKER["tok"])
        nbytes = write_parts(rollouts, prompts, out_dir, part_name(rel))
    finally:
        shutil.rmtree(dl_dir)
    return dict(path=rel, size=entry["size"], sha256=entry["sha256"], part=part_name(rel), out_bytes=nbytes,
                download_seconds=round(t1 - t0, 1), process_seconds=round(time.time() - t1, 1),
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), notes=msgs, **counts)


def order_files(files: list[dict]) -> list[dict]:
    """One file of every run first (so early files cover every family), then the rest in path order."""
    first, rest, seen = [], [], set()
    for f in sorted(files, key=lambda f: f["path"]):
        run = f["path"].split("/")[0]
        (rest if run in seen else first).append(f)
        seen.add(run)
    return first + rest


def stream(args) -> None:
    with open(args.file_list) as f:
        listing = json.load(f)
    assert listing["commit"] == COMMIT
    files = order_files([f for f in listing["files"] if "/rollout_conversations/" in f["path"]])
    ledger_path = os.path.join(args.out_dir, "ledger.jsonl")
    done = set()
    if os.path.exists(ledger_path):
        with open(ledger_path) as f:
            done = {json.loads(line)["path"] for line in f if line.strip()}
    todo = [f for f in files if f["path"] not in done][: args.limit]
    log_path = os.path.join(args.out_dir, "build.log")
    dl_root = os.path.join(args.dl_dir)
    os.makedirs(dl_root, exist_ok=True)

    def log(msg: str) -> None:
        with open(log_path, "a") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n")

    log(f"start: {len(files)} files, {len(done)} done, {len(todo)} to do, workers={args.workers}")
    with ProcessPoolExecutor(args.workers, initializer=worker_init,
                             initargs=(args.attempts, args.tokenizer)) as pool:
        pending = {}
        queue = list(todo)
        while queue or pending:
            while queue and len(pending) < args.workers:
                entry = queue.pop(0)
                pending[pool.submit(worker_job, entry, args.out_dir, dl_root)] = entry
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                entry = pending.pop(fut)
                try:
                    rec = fut.result()
                except Exception as e:  # recorded and left out of the ledger, so a rerun retries the file
                    log(f"FAILED {entry['path']}: {type(e).__name__}: {e}")
                    continue
                with open(ledger_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                log(f"done {rec['path']} rows={rec.get('rows')} graded={rec.get('graded_rows', 0)} "
                    f"submission_failure={rec.get('submission_failure_rows', 0)} "
                    f"out={rec['out_bytes']} dl={rec['download_seconds']}s proc={rec['process_seconds']}s")
    log("end")


def one(args) -> None:
    worker_init(args.attempts, args.tokenizer)
    t0 = time.time()
    rollouts, prompts, counts = process_file(args.conv, args.run, _WORKER["attempts"], _WORKER["tok"])
    nbytes = write_parts(rollouts, prompts, args.out_dir, "one@" + os.path.basename(args.conv).removesuffix(".parquet"))
    print(json.dumps(dict(counts, out_bytes=nbytes, seconds=round(time.time() - t0, 1))))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stream")
    s.add_argument("file_list")
    s.add_argument("attempts")
    s.add_argument("tokenizer")
    s.add_argument("out_dir")
    s.add_argument("--dl-dir", required=True)
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--limit", type=int, default=None)
    o = sub.add_parser("one")
    o.add_argument("conv")
    o.add_argument("run")
    o.add_argument("attempts")
    o.add_argument("tokenizer")
    o.add_argument("out_dir")
    args = p.parse_args()
    {"stream": stream, "one": one}[args.cmd](args)


if __name__ == "__main__":
    main()
