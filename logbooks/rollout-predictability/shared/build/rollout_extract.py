"""Pure extraction functions for the rollout build.

Turns Marin FineStore rollout records (``rollout_attempts`` and ``rollout_conversations`` rows, see
``lib/finestore/src/finestore/rl/rollouts.py`` upstream) into compact, prefix-ready records: labels from the task
grade, families from task ids, and an ordered list of segments of the conversation after the prompt.

No I/O here; ``rollout_build.py`` reads and writes files. Everything takes plain Python values (``to_pylist`` rows).
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

# Special token ids of marin-community/marin-tokenizer-tools at revision 3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09
# (its README; checked against tokenizer.json in rollout_build.check_tokenizer).
BEGIN_OF_TEXT = 128000
END_OF_TEXT = 128001
START_THINK = 128002
END_THINK = 128003
TOOL_CALL_OPEN = 128005
START_HEADER = 128006
END_HEADER = 128007
EOT = 128009
TOOL_CALL_CLOSE = 128011
VOCAB_SIZE = 128256

TOOL_RESULT_HEAD_CHARS = 1500
TOOL_RESULT_TAIL_CHARS = 500
TASK_GRADING = "task_grading"


class Label(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"
    NONE = "none"


class Kind(StrEnum):
    REASONING = "reasoning"
    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    """Observation sent back to the model after it started: a ``tool`` message, or a ``user`` message such as
    terminal output in Terminus-style harnesses."""


class TokenSource(StrEnum):
    SAMPLED = "sampled"
    """Token count and text come from the turn's own ``response_token_ids``: exact."""
    HISTORY = "history"
    """An assistant turn with no generation record after the first model turn: only its visible message is known;
    the count is a re-tokenization; any reasoning it had is not in the record."""
    OBSERVATION = "observation"
    """Tool results and other observations: a re-tokenization of the full original text."""


@dataclass(frozen=True)
class Segment:
    role: str
    kind: Kind
    text: str
    n_tokens: int
    turn: int
    """Index of the model turn this segment belongs to or follows (0-based), counted over the whole rollout."""
    source: TokenSource
    orig_chars: int
    """Length of the original text before any cut (equal to len(text) unless a tool result was cut)."""
    ids: tuple[int, ...] = ()
    """Token ids of a model segment (sampled, or re-tokenized for history turns); empty for observations."""


# ---------------------------------------------------------------- families


_HASH_SUFFIX = re.compile(r"[-_:][0-9a-f]{16,}$")
_SOLVER = re.compile(r"^(contrastive_solver|multi_solver)/([a-z0-9-]+?)_\d{8}_\d{6}_\d+$")
_GOEDEL = re.compile(r"^goedel-(iter\d+)-\d+$")
_NEMOTRON_ULTRA = re.compile(r"^nemotron_ultra_rlvr1_ultra_sft_step3200_(reasoning_gym|math_tir)$")

FAMILY_SHORT = {
    "TaskTrove:DCAgent__exp_rpt_curriculum-easy": "tasktrove-dcagent-curriculum-easy",
}


def family_of(task_id: str) -> tuple[str, str | None]:
    """Return (family, subtype) for a task id; subtype is None when the id carries none.

    Rules: solver ids ``<solver>/<domain>_<date>_<time>_<n>`` give (solver, domain); ``goedel-iter<k>-<n>`` gives
    (goedel, iter<k>); ids ending in a 16+ hex-digit hash lose it, and the Nemotron Ultra RLVR prefix is dropped
    (``reasoning_gym``, ``math_tir``). Any other id is returned whole as its own family, so nothing is pooled
    into an "other" bucket silently.
    """
    if m := _SOLVER.match(task_id):
        return m.group(1), m.group(2)
    if m := _GOEDEL.match(task_id):
        return "goedel", m.group(1)
    base = _HASH_SUFFIX.sub("", task_id)
    if m := _NEMOTRON_ULTRA.match(base):
        return m.group(1), None
    return FAMILY_SHORT.get(base, base), None


def arm_of(run: str) -> str:
    m = re.search(r"-(control|treatment)-", run)
    if m is None:
        raise ValueError(f"run name names no arm: {run}")
    return m.group(1)


# ---------------------------------------------------------------- labels


@dataclass(frozen=True)
class TaskGrade:
    score: float | None
    score_min: float | None
    score_max: float | None
    verdict: str | None
    n_task_grades: int
    label: Label


def task_grade(grades: Sequence[dict]) -> TaskGrade:
    """Label from the ``task_grading`` entry of an attempt's ``grades``.

    pass: score at the grader's maximum; fail: score at its minimum; partial: strictly between; none: no graded
    ``task_grading`` entry or no score. Bounds default to [0, 1] when the grade does not report them.
    """
    entries = [g for g in grades if g["source"] == TASK_GRADING and g["status"] == "graded"]
    if not entries or entries[-1]["score"] is None:
        return TaskGrade(None, None, None, None, len(entries), Label.NONE)
    g = entries[-1]
    lo = 0.0 if g["score_min"] is None else g["score_min"]
    hi = 1.0 if g["score_max"] is None else g["score_max"]
    s = g["score"]
    if s >= hi:
        label = Label.PASS
    elif s <= lo:
        label = Label.FAIL
    else:
        label = Label.PARTIAL
    return TaskGrade(s, g["score_min"], g["score_max"], g["verdict"], len(entries), label)


# ---------------------------------------------------------------- segments


def split_response_tokens(ids: Sequence[int]) -> list[tuple[Kind, list[int]]]:
    """Split one turn's sampled tokens into (kind, token ids) runs, in order.

    ``<|start_think|>``...``<|end_think|>`` is reasoning, ``<tool_call>``...``</tool_call>`` a tool call, anything
    else visible text. Delimiter tokens stay with the run they open or close; a trailing ``<|eot_id|>`` or
    ``<|end_of_text|>`` joins the last run, so the run lengths always sum to ``len(ids)``. An unclosed span runs to
    the end of the turn (a length stop inside reasoning stays reasoning).
    """
    runs: list[tuple[Kind, list[int]]] = []
    kind = Kind.TEXT
    cur: list[int] = []

    def flush(next_kind: Kind) -> None:
        nonlocal cur, kind
        if cur:
            runs.append((kind, cur))
        cur = []
        kind = next_kind

    for t in ids:
        if t == START_THINK and kind != Kind.REASONING:
            flush(Kind.REASONING)
            cur.append(t)
        elif t == END_THINK and kind == Kind.REASONING:
            cur.append(t)
            flush(Kind.TEXT)
        elif t == END_THINK and kind == Kind.TEXT:
            # A close with no open in this run: the served reasoning parser treats the text before it as
            # reasoning (the message content starts after it), so this run becomes reasoning.
            cur.append(t)
            kind = Kind.REASONING
            flush(Kind.TEXT)
        elif t == TOOL_CALL_OPEN and kind == Kind.TEXT:
            flush(Kind.TOOL_CALL)
            cur.append(t)
        elif t == TOOL_CALL_CLOSE and kind == Kind.TOOL_CALL:
            cur.append(t)
            flush(Kind.TEXT)
        elif t in (EOT, END_OF_TEXT) and kind == Kind.TEXT and not cur and runs:
            # A terminator right after a closed span belongs to that span's run.
            runs[-1][1].append(t)
        else:
            cur.append(t)
    flush(Kind.TEXT)
    return runs


_STRIP_TOKENS = {START_THINK, END_THINK, TOOL_CALL_OPEN, TOOL_CALL_CLOSE, EOT, END_OF_TEXT}


def run_text(decode, kind: Kind, ids: Sequence[int]) -> str:
    """Decode a run without its delimiter and terminator tokens. ``decode`` maps ids to text (special tokens kept)."""
    body = [t for t in ids if t not in _STRIP_TOKENS]
    text = decode(body)
    return text.strip("\n") if kind == Kind.TOOL_CALL else text


def cut_text(text: str, head: int = TOOL_RESULT_HEAD_CHARS, tail: int = TOOL_RESULT_TAIL_CHARS) -> str:
    """Keep the first ``head`` and last ``tail`` characters of a long observation, with a marker between."""
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n[... {len(text) - head - tail} characters cut ...]\n{text[-tail:]}"


def message_text(message: dict) -> str:
    if message["content"] is not None:
        return message["content"]
    if message["content_json"] is not None:
        return message["content_json"]
    return ""


def render_tool_call(call: dict) -> str:
    """The text the chat template renders for one recorded tool call (without the ``<tool_call>`` tokens)."""
    return '{"name": ' + json.dumps(call["name"]) + ', "arguments": ' + call["arguments_json"] + "}"


@dataclass(frozen=True)
class ConversationSplit:
    prompt: list[dict]
    """Messages before the first model turn: the task context, including any assistant messages it carries."""
    after: list[dict]
    """Raw ``messages`` entries from the first model turn on."""


def split_prompt(messages: Sequence[dict]) -> ConversationSplit:
    """Split at the first message with a generation record (the first turn this policy sampled).

    Assistant messages before it are task context, not the policy's writing: in nemotron-terminal-pivot every
    rollout of a group carries the same earlier assistant turns, a recorded trajectory up to its pivot. Without
    any generation record, the split falls back to the first assistant message.
    """
    first = next((i for i, m in enumerate(messages) if m["generation"] is not None), None)
    if first is None:
        first = next(
            (i for i, m in enumerate(messages) if m["message"] is not None and m["message"]["role"] == "assistant"),
            len(messages),
        )
    prompt = [m["message"] for m in messages[:first] if m["message"] is not None]
    return ConversationSplit(prompt, list(messages[first:]))


def history_token_ids(msg: dict, encode) -> list[int]:
    """Token ids the chat template renders for an assistant message: content, tool calls, ``<|eot_id|>``.

    ``encode(text)`` must map the literal marker strings (``<|start_think|>``, ``<tool_call>``) to their special
    ids, as the tokenizer's added tokens do, so markers inside recorded content split like sampled ones.
    """
    ids = list(encode(message_text(msg).strip()))
    for call in msg["tool_calls"] or []:
        ids += [TOOL_CALL_OPEN] + list(encode("\n" + render_tool_call(call) + "\n")) + [TOOL_CALL_CLOSE]
    return ids + [EOT]


def turn_segments(role: str, ids: Sequence[int], decode, turn: int, source: TokenSource) -> list[Segment]:
    """Segments of one model turn from its token ids; whitespace between spans joins the previous span."""
    out: list[Segment] = []
    for kind, run in split_response_tokens(ids):
        text = run_text(decode, kind, run)
        if kind == Kind.TEXT and not text.strip() and out:
            prev = out[-1]
            out[-1] = Segment(prev.role, prev.kind, prev.text, prev.n_tokens + len(run), turn, source,
                              prev.orig_chars, prev.ids + tuple(run))
            continue
        out.append(Segment(role, kind, text, len(run), turn, source, len(text), tuple(run)))
    return out


def conversation_segments(messages: Sequence[dict], decode, encode, turn_offset: int = 0) -> list[Segment]:
    """Segments of one conversation after its prompt.

    ``decode(ids) -> str`` keeps special tokens; ``encode(text) -> ids`` adds no BOS and maps marker strings to
    their special ids. Assistant messages with a ``generation`` are split from their sampled tokens (exact).
    Assistant messages without one (history the harness re-sent, as in Terminus-style conversations) are split
    from a re-tokenization of their recorded content and tool calls; any reasoning they had is not in the record.
    Every other message is a tool result, kept whole here (the caller cuts long ones). An invalid message
    (``invalid_message_json``) without a generation is a tool result of role ``invalid``.
    """
    out: list[Segment] = []
    turn = turn_offset - 1
    for entry in split_prompt(messages).after:
        msg, gen = entry["message"], entry["generation"]
        if gen is not None:
            turn += 1
            role = "assistant" if msg is None else msg["role"]
            out += turn_segments(role, gen["response_token_ids"], decode, turn, TokenSource.SAMPLED)
            continue
        if msg is None:
            text = entry["invalid_message_json"] or ""
            out.append(Segment("invalid", Kind.TOOL_RESULT, text, len(encode(text)), max(turn, 0),
                               TokenSource.OBSERVATION, len(text)))
            continue
        if msg["role"] == "assistant":
            turn += 1
            out += turn_segments("assistant", history_token_ids(msg, encode), decode, turn, TokenSource.HISTORY)
            continue
        text = message_text(msg)
        out.append(Segment(msg["role"], Kind.TOOL_RESULT, text, len(encode(text)), max(turn, 0),
                           TokenSource.OBSERVATION, len(text)))
    return out


# ---------------------------------------------------------------- secrets

# The publisher redacted secret-looking strings in the text fields only; token ids still carry the original text,
# so text decoded from them is masked here for the same kinds (JWTs, private keys, API keys, emails). Code that
# the publisher's "env_cred" rule matched (for example ``os.environ[``) is ordinary model output and stays.
SECRET_PATTERNS = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    "api_key": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
                          r"|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[abposr]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
}


def mask_secrets(text: str) -> tuple[str, dict[str, int]]:
    """Replace secret-shaped strings with ``<MASKED:kind>``; return the text and the count per kind."""
    counts: dict[str, int] = {}
    for kind, pat in SECRET_PATTERNS.items():
        text, n = pat.subn(f"<MASKED:{kind}>", text)
        if n:
            counts[kind] = n
    return text, counts


MODEL_KINDS = frozenset({Kind.REASONING, Kind.TEXT, Kind.TOOL_CALL})


def is_model_segment(seg: Segment) -> bool:
    return seg.role == "assistant" and seg.kind in MODEL_KINDS


# ---------------------------------------------------------------- final answers


SINGLE_ANSWER_FAMILIES = frozenset({"polaris-53k", "reasoning_gym", "math_tir"})
_BOXED = re.compile(r"\\boxed\s*\{")


@dataclass(frozen=True)
class AnswerOffsets:
    visible_start_char: int
    """Offset, in the concatenated text of the model segments, where the visible text of the final model turn
    starts (just after its reasoning); -1 when that turn has no visible text."""
    visible_start_token: int
    """Model tokens written before that point; -1 when not found."""
    answer_char: int
    """Offset where the final answer begins: the last ``\\boxed{`` in the final visible text when there is one,
    else the start of the final visible text; -1 when not found."""
    answer_token: int
    """Model tokens written before the segment holding the answer plus the re-tokenized length of that segment's
    text up to the answer; -1 when not found."""
    marker: str
    """``boxed``, ``visible_start`` or ``none``."""


def answer_offsets(segments: Sequence[Segment], encode) -> AnswerOffsets:
    """Locate the final answer in the model's own text (single-answer tasks).

    The model text is the concatenation, in order, of the text of every model segment (reasoning, visible text,
    tool calls) with no separators. The final visible text is the last ``text`` segment of the final model turn.
    """
    model = [s for s in segments if is_model_segment(s)]
    if not model:
        return AnswerOffsets(-1, -1, -1, -1, "none")
    last_turn = model[-1].turn
    char = tok = 0
    target = None
    for s in model:
        if s.turn == last_turn and s.kind == Kind.TEXT and s.text.strip():
            target = (s, char, tok)
        char += len(s.text)
        tok += s.n_tokens
    if target is None:
        return AnswerOffsets(-1, -1, -1, -1, "none")
    seg, c0, t0 = target
    boxes = list(_BOXED.finditer(seg.text))
    if not boxes:
        return AnswerOffsets(c0, t0, c0, t0, "visible_start")
    k = boxes[-1].start()
    return AnswerOffsets(c0, t0, c0 + k, t0 + len(encode(seg.text[:k])), "boxed")
