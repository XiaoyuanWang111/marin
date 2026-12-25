"""Prefix value models: equal-length prefixes of rollout pairs, surface and hashed n-gram value features, pair metrics.

Pure functions over the build's records (``../shared/build/rollout_build.py``): a record is a dict with ``segments`` (list of dicts
with role, kind, text, n_tokens) and the attempt fields. No I/O here; ``p2_run.py`` reads and writes files.

Every feature of a prefix is a function of the prefix text alone (see ``test_p2lib.py``): word tokens enter only when
the character after them is inside the prefix, character n-grams only when they end inside it.
"""

import math
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)
MIN_L = 64
SINGLE_ANSWER = frozenset({"polaris-53k", "reasoning_gym", "math_tir"})
EXCLUDED_FAMILIES = frozenset({"goedel"})
MODEL_KINDS = frozenset({"reasoning", "text", "tool_call"})
LEAD_KINDS = frozenset({"reasoning", "tool_call"})
HASH_BITS = 20
TAIL_WORDS = 512
TAIL_CHARS_K2 = 2000
TAIL_CHARS_K3 = 3000
COMP_WINDOWS = (8192, 2048)
DOUBT_ITEMS = ("wait", "hmm", "actually", "alternatively", "but", "however", "maybe", "perhaps", "mistake", "wrong",
               "again", "verify", "recheck", "let me", "double check", "hold on", "not sure")
ERROR_RE = re.compile(r'"exit_code"\s*:\s*(?:-\d+|[1-9]\d*)|traceback|error|exception|no such file|command not found'
                      r'|failed', re.IGNORECASE)
KEYSTROKES_RE = re.compile(r'"keystrokes"\s*:\s*"((?:[^"\\]|\\.)*)"')
WRITE_RE = re.compile(r"(?<![0-9&>])>>?(?!\s*&)(?!\s*/dev/null)\s*[^\s>&|]|\btee\s|sed\s+-i|<<|\bpatch\b|apply_patch"
                      r"|str_replace|create_file|write_file|edit_file")
PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}|\b[\w\-]+\.(?:py|js|ts|go|rs|java|c|cc|cpp|h|json|yaml|yml|toml|md|txt|csv"
                     r"|tsv|sh|sql|rb|php|html|css|ipynb)\b")


def is_model(seg: dict) -> bool:
    return seg["role"] == "assistant" and seg["kind"] in MODEL_KINDS


# ---------------------------------------------------------------- hashing (vectorised, mod 2^64)

_B = np.uint64(1000003)
_BINV = np.uint64(pow(1000003, -1, 1 << 64))
_K = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xFF51AFD7ED558CCD)
_M2 = np.uint64(0xC4CEB9FE1A85EC53)


def fmix(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint64(33))
    h = h * _M1
    h = h ^ (h >> np.uint64(33))
    h = h * _M2
    return h ^ (h >> np.uint64(33))


def codes_of(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype=np.uint32).astype(np.uint64)


def prefix_hash(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P[i] = sum_{j<i} (c_j + 1) B^j and B^-j, so a span hash is (P[e] - P[s]) B^-s, independent of position."""
    n = len(codes)
    with np.errstate(over="ignore"):
        pw = np.full(max(n, 1), _B, dtype=np.uint64)
        pw[0] = 1
        pw = np.cumprod(pw)[:n]
        ipw = np.full(max(n, 1), _BINV, dtype=np.uint64)
        ipw[0] = 1
        ipw = np.cumprod(ipw)[:n]
        p = np.zeros(n + 1, dtype=np.uint64)
        p[1:] = np.cumsum((codes + np.uint64(1)) * pw)
    return p, ipw


def span_hash(p: np.ndarray, ipw: np.ndarray, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return (p[e] - p[s]) * ipw[s]


def combine(*hs: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        out = hs[0].copy()
        for h in hs[1:]:
            out = fmix(out * _K + h)
        return out


def word_hash(word: str) -> int:
    c = codes_of(word.lower())
    p, ipw = prefix_hash(c)
    return int(fmix(span_hash(p, ipw, np.array([0]), np.array([len(c)])))[0])


# ---------------------------------------------------------------- tokens of a text


@dataclass
class Tokens:
    """Word and punctuation tokens of a text, in order. ``close[i]``: the prefix length from which token i is known
    to be complete (end + 1 for a word, end for a punctuation character); non-decreasing."""

    start: np.ndarray
    end: np.ndarray
    close: np.ndarray
    is_word: np.ndarray
    h: np.ndarray


def tokenize(codes: np.ndarray, lower: bool = True) -> Tokens:
    c = codes
    if lower:
        up = (c >= 65) & (c <= 90)
        c = np.where(up, c + np.uint64(32), c)
    isw = ((c >= 48) & (c <= 57)) | ((c >= 97) & (c <= 122)) | (c == 95) | (c >= 128) | ((c >= 65) & (c <= 90))
    isspace = (c == 32) | ((c >= 9) & (c <= 13))
    ispunct = ~isw & ~isspace
    prev = np.r_[False, isw[:-1]] if len(c) else np.zeros(0, bool)
    nxt = np.r_[isw[1:], False] if len(c) else np.zeros(0, bool)
    ws = np.flatnonzero(isw & ~prev)
    we = np.flatnonzero(isw & ~nxt) + 1
    ps = np.flatnonzero(ispunct)
    start = np.concatenate([ws, ps])
    end = np.concatenate([we, ps + 1])
    is_word = np.concatenate([np.ones(len(ws), bool), np.zeros(len(ps), bool)])
    order = np.argsort(start, kind="stable")
    start, end, is_word = start[order], end[order], is_word[order]
    close = np.where(is_word, end + 1, end)
    p, ipw = prefix_hash(c)
    h = fmix(span_hash(p, ipw, start, end)) if len(start) else np.zeros(0, np.uint64)
    return Tokens(start, end, close, is_word, h)


# ---------------------------------------------------------------- a rollout prepared for cutting


@dataclass
class Prepared:
    """One rollout's texts and index arrays, ready to be cut at any L."""

    rec: dict
    segs: list[dict]
    model_start: np.ndarray  # model tokens written before each segment
    p_text: str
    p_seg_start: np.ndarray  # offset of each segment's text in P (after its header)
    p_seg_head: np.ndarray  # offset of each segment's header in P
    m_text: str
    m_seg_start: np.ndarray  # offset of each model segment's text in M (-1 for others)
    n_model: int
    tok_offsets: dict = field(default_factory=dict)


HEADER = "[{}]\n"


def prepare(rec: dict) -> Prepared:
    segs = [s for s in rec["segments"] if not (is_model(s) and s["n_tokens"] == 0)]
    model_start = np.zeros(len(segs), dtype=np.int64)
    p_parts, m_parts = [], []
    p_seg_start = np.zeros(len(segs), dtype=np.int64)
    p_seg_head = np.zeros(len(segs), dtype=np.int64)
    m_seg_start = np.full(len(segs), -1, dtype=np.int64)
    pos = mpos = 0
    written = 0
    for i, s in enumerate(segs):
        model_start[i] = written
        if i:
            p_parts.append("\n")
            pos += 1
        head = HEADER.format(s["kind"])
        p_seg_head[i] = pos
        p_parts.append(head)
        pos += len(head)
        p_seg_start[i] = pos
        p_parts.append(s["text"])
        pos += len(s["text"])
        if is_model(s):
            if m_parts:
                m_parts.append("\n")
                mpos += 1
            m_seg_start[i] = mpos
            m_parts.append(s["text"])
            mpos += len(s["text"])
            written += s["n_tokens"]
    return Prepared(rec, segs, model_start, "".join(p_parts), p_seg_start, p_seg_head, "".join(m_parts),
                    m_seg_start, written)


def token_char_cut(prep: Prepared, i: int, k: int, encode_offsets) -> int:
    """Characters of segment i's text that the first k of its n tokens cover (see definitions 0.2)."""
    s = prep.segs[i]
    n = s["n_tokens"]
    if k >= n:
        return len(s["text"])
    if i not in prep.tok_offsets:
        prep.tok_offsets[i] = encode_offsets(s["text"])
    ends = prep.tok_offsets[i]
    m = len(ends)
    lead = 1 if s["kind"] in LEAD_KINDS else 0
    if abs(n - lead - m) <= 2:
        kk = k - lead
    else:
        kk = int(round((k - lead) * m / max(1, n - lead)))
    kk = min(max(kk, 0), m)
    return 0 if kk == 0 else int(ends[kk - 1])


@dataclass(frozen=True)
class Cut:
    L: int
    p_cut: int  # characters of P in the prefix
    m_cut: int  # characters of M in the prefix
    n_segs: int  # segments (partly) included
    kind_tokens: tuple  # (reasoning, text, tool_call) tokens in the prefix
    env_included: tuple  # indices of included non-model segments
    full_model_segs: tuple  # indices of model segments wholly included


def cut(prep: Prepared, L: int, encode_offsets) -> Cut:
    segs = prep.segs
    p_cut = m_cut = 0
    n_inc = 0
    kinds = {"reasoning": 0, "text": 0, "tool_call": 0}
    env, full = [], []
    for i, s in enumerate(segs):
        c = int(prep.model_start[i])
        if is_model(s):
            if c >= L:
                break
            k = min(s["n_tokens"], L - c)
            kinds[s["kind"]] += k
            ch = token_char_cut(prep, i, k, encode_offsets)
            p_cut = int(prep.p_seg_start[i]) + ch
            m_cut = int(prep.m_seg_start[i]) + ch
            n_inc = i + 1
            if k == s["n_tokens"]:
                full.append(i)
            else:
                break
        else:
            if c >= L:
                break
            p_cut = int(prep.p_seg_start[i]) + len(s["text"])
            n_inc = i + 1
            env.append(i)
    return Cut(L, p_cut, m_cut, n_inc, (kinds["reasoning"], kinds["text"], kinds["tool_call"]), tuple(env),
               tuple(full))


# ---------------------------------------------------------------- K1


K1_TEXT_NAMES = (
    ["rep1", "rep2", "rep3", "rep4", "tail_rep2", "tail_rep4", "comp8k", "comp2k", "share_reasoning", "share_text",
     "share_toolcall", "lines_per_kchar", "empty_line_share", "dup_line_share", "mean_line_len", "chars_per_token",
     "share_digit", "share_nonascii", "share_backslash", "share_upper", "share_punct", "mean_word_len"]
    + ["doubt_" + d.replace(" ", "_") for d in DOUBT_ITEMS] + ["doubt_total", "tail_doubt_total"])
K1_TOOL_NAMES = ("log_tool_results", "env_chars_per_token", "error_share", "last_result_error", "log_commands",
                 "log_distinct_commands", "log_writes", "ran_after_last_write", "prompt_path_touched",
                 "prompt_path_share")
K1_NAMES = tuple(K1_TEXT_NAMES) + K1_TOOL_NAMES


def _doubt_hashes() -> list[list[int]]:
    return [[word_hash(w) for w in item.split()] for item in DOUBT_ITEMS]


_DOUBT = None


def doubt_hashes() -> list[list[int]]:
    global _DOUBT
    if _DOUBT is None:
        _DOUBT = _doubt_hashes()
    return _DOUBT


def ngram_first_and_prev(h: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """For the word n-grams of a hash sequence: first-occurrence flags and the index of the previous occurrence."""
    if len(h) < n:
        return np.zeros(0, bool), np.zeros(0, np.int64)
    g = h[: len(h) - n + 1]
    for j in range(1, n):
        g = combine(g, h[j: len(h) - n + 1 + j])
    order = np.argsort(g, kind="stable")
    gs = g[order]
    same = np.r_[False, gs[1:] == gs[:-1]]
    prev_sorted = np.where(same, np.r_[-1, order[:-1]], -1)
    prev = np.empty(len(g), np.int64)
    prev[order] = prev_sorted
    return prev < 0, prev


@dataclass
class K1Context:
    """Per-rollout arrays from which K1 at any cut is read by prefix sums."""

    w_close: np.ndarray
    w_len_cum: np.ndarray
    first_cum: list
    prev: list
    doubt_last: list  # per item, sorted indices of the last word of each match
    nl_pos: np.ndarray
    line_empty_cum: np.ndarray
    line_dupe_cum: np.ndarray
    line_nonempty_cum: np.ndarray
    cls_cum: dict
    env_error: dict
    commands: list  # (segment index, end char in its text, text, is_write, touches) in order
    n_prompt_paths: int


def k1_context(prep: Prepared, prompt_paths: Sequence[str]) -> K1Context:
    m = prep.m_text
    c = codes_of(m)
    t = tokenize(c)
    w = t.is_word
    wh, wclose = t.h[w], t.close[w]
    wlen = (t.end - t.start)[w]
    first_cum, prev = [], []
    for n in (1, 2, 3, 4):
        f, pv = ngram_first_and_prev(wh, n)
        first_cum.append(np.r_[0, np.cumsum(f)])
        prev.append(pv)
    doubt_last = []
    for item in doubt_hashes():
        k = len(item)
        if len(wh) < k:
            doubt_last.append(np.zeros(0, np.int64))
            continue
        hit = np.ones(len(wh) - k + 1, bool)
        for j, hv in enumerate(item):
            hit &= wh[j: len(wh) - k + 1 + j] == np.uint64(hv)
        doubt_last.append(np.flatnonzero(hit) + k - 1)
    nl = np.flatnonzero(c == 10)
    # lines end at each newline; line i spans (nl[i-1] + 1, nl[i])
    starts = np.r_[0, nl[:-1] + 1] if len(nl) else np.zeros(0, np.int64)
    nonspace = ~((c == 32) | ((c >= 9) & (c <= 13)))
    ns_cum = np.r_[0, np.cumsum(nonspace)]
    empty = (ns_cum[nl] - ns_cum[starts]) == 0 if len(nl) else np.zeros(0, bool)
    lp, lipw = prefix_hash(c)
    # strip leading and trailing whitespace of each line by moving to the first and last non-space characters
    if len(nl):
        idx_ns = np.flatnonzero(nonspace)
        a = np.searchsorted(idx_ns, starts, "left")
        b = np.searchsorted(idx_ns, nl, "left") - 1
        a = np.minimum(a, len(idx_ns) - 1) if len(idx_ns) else a
        s0 = np.where(empty, 0, idx_ns[a] if len(idx_ns) else 0)
        e0 = np.where(empty, 0, (idx_ns[np.maximum(b, 0)] + 1) if len(idx_ns) else 0)
        lh = np.where(empty, np.uint64(0), span_hash(lp, lipw, s0, e0))
        lh_ne = lh[~empty]
        f_ne, _ = ngram_first_and_prev(lh_ne, 1)
        dupe = np.zeros(len(nl), bool)
        dupe[np.flatnonzero(~empty)] = ~f_ne
    else:
        dupe = np.zeros(0, bool)
    cls = {
        "digit": (c >= 48) & (c <= 57),
        "nonascii": c >= 128,
        "backslash": c == 92,
        "upper": (c >= 65) & (c <= 90),
        "punct": ((c >= 33) & (c <= 47)) | ((c >= 58) & (c <= 64)) | ((c >= 91) & (c <= 96)) | ((c >= 123) & (c <= 126)),
    }
    cls_cum = {k: np.r_[0, np.cumsum(v)] for k, v in cls.items()}
    env_error = {i: bool(ERROR_RE.search(s["text"])) for i, s in enumerate(prep.segs) if not is_model(s)}
    commands = []
    paths = list(prompt_paths)
    for i, s in enumerate(prep.segs):
        if not is_model(s):
            continue
        if s["kind"] == "tool_call":
            # a tool call counts once its segment is whole (its closing delimiter is its last token)
            texts = [(len(s["text"]) + 1, s["text"])]
        elif s["kind"] == "text":
            # a keystrokes value counts once its closing quote is inside the prefix
            texts = [(x.end(), x.group(1)) for x in KEYSTROKES_RE.finditer(s["text"])]
        else:
            texts = []
        for end, x in texts:
            x = " ".join(x.split())
            touches = frozenset(j for j, pth in enumerate(paths) if pth in x)
            commands.append((i, end, x, bool(WRITE_RE.search(x)), touches))
    return K1Context(wclose, np.r_[0, np.cumsum(wlen)], first_cum, prev, doubt_last, nl,
                     np.r_[0, np.cumsum(empty)], np.r_[0, np.cumsum(dupe)], np.r_[0, np.cumsum(~empty)], cls_cum,
                     env_error, commands, len(paths))


def k1_features(prep: Prepared, ctx: K1Context, ct: Cut) -> np.ndarray:
    out = np.zeros(len(K1_NAMES), dtype=np.float64)
    L = max(ct.L, 1)
    mc = ct.m_cut
    k = int(np.searchsorted(ctx.w_close, mc, "right"))  # words closed inside the prefix
    v = []
    for j, n in enumerate((1, 2, 3, 4)):
        tot = max(0, k - n + 1)
        v.append(0.0 if tot == 0 else 1.0 - ctx.first_cum[j][tot] / tot)
    for j, n in ((1, 2), (3, 4)):
        a = max(0, k - TAIL_WORDS)
        hi = max(0, k - n + 1)
        if hi <= a:
            v.append(0.0)
            continue
        pv = ctx.prev[j][a:hi]
        v.append(1.0 - float(np.sum(pv < a)) / (hi - a))
    for win in COMP_WINDOWS:
        seg = prep.m_text[max(0, mc - win): mc].encode("utf-8", "surrogatepass")
        v.append(0.0 if not seg else len(zlib.compress(seg, 6)) / len(seg))
    v.extend(x / L for x in ct.kind_tokens)
    nlines = int(np.searchsorted(ctx.nl_pos, mc, "left"))  # newlines strictly before mc
    v.append(1000.0 * nlines / max(mc, 1))
    v.append(ctx.line_empty_cum[nlines] / nlines if nlines else 0.0)
    ne = ctx.line_nonempty_cum[nlines]
    v.append(ctx.line_dupe_cum[nlines] / ne if ne else 0.0)
    v.append(mc / (nlines + 1))
    v.append(mc / L)
    for key in ("digit", "nonascii", "backslash", "upper", "punct"):
        v.append(ctx.cls_cum[key][mc] / mc if mc else 0.0)
    v.append(ctx.w_len_cum[k] / k if k else 0.0)
    tot = 0
    tail_tot = 0
    for last in ctx.doubt_last:
        cnt = int(np.searchsorted(last, k, "left"))
        tot += cnt
        tail_tot += cnt - int(np.searchsorted(last, max(0, k - TAIL_WORDS), "left"))
        v.append(1000.0 * cnt / k if k else 0.0)
    v.append(1000.0 * tot / k if k else 0.0)
    v.append(1000.0 * tail_tot / min(k, TAIL_WORDS) if k else 0.0)
    out[: len(K1_TEXT_NAMES)] = v
    # tool-result group
    env = ct.env_included
    n_env = len(env)
    env_chars = sum(len(prep.segs[i]["text"]) for i in env)
    errs = [ctx.env_error[i] for i in env]
    full = set(ct.full_model_segs)
    part, kept = -1, -1
    if ct.n_segs and (ct.n_segs - 1) not in full and is_model(prep.segs[ct.n_segs - 1]):
        part = ct.n_segs - 1
        kept = ct.m_cut - int(prep.m_seg_start[part])
    cmds = [x for x in ctx.commands if x[0] in full or (x[0] == part and x[1] <= kept)]
    writes = [j for j, x in enumerate(cmds) if x[3]]
    touched = set()
    for x in cmds:
        touched |= x[4]
    tv = [math.log1p(n_env), env_chars / L, (sum(errs) / n_env) if n_env else 0.0, float(errs[-1]) if errs else 0.0,
          math.log1p(len(cmds)), math.log1p(len({x[2] for x in cmds})), math.log1p(len(writes)),
          float(bool(writes) and writes[-1] < len(cmds) - 1), float(bool(touched)),
          len(touched) / ctx.n_prompt_paths if ctx.n_prompt_paths else 0.0]
    out[len(K1_TEXT_NAMES):] = tv
    return out


def prompt_paths(prompt: str) -> list[str]:
    seen = []
    for m in PATH_RE.finditer(prompt or ""):
        x = m.group(0)
        if x not in seen:
            seen.append(x)
    return seen


# ---------------------------------------------------------------- K2


@dataclass
class K2Context:
    tok_close: np.ndarray
    ids_a: np.ndarray  # compact bucket ids of block A items, -1 when pruned
    item_tok: np.ndarray  # index of each item's last token
    char_ids_b: np.ndarray  # compact bucket ids of 4-grams starting at each position, -1 when pruned


def p_tokens_and_items(prep: Prepared) -> tuple[Tokens, np.ndarray, np.ndarray, np.ndarray]:
    """Tokens of P and the hashed block-A items (tagged unigrams and bigrams) with the index of their last token."""
    c = codes_of(prep.p_text)
    t = tokenize(c)
    # source of each token: model (1) or environment (2), from the segment its start lies in
    seg_of = np.searchsorted(prep.p_seg_head, t.start, "right") - 1
    is_m = np.array([is_model(s) for s in prep.segs], dtype=bool)
    src = np.where(is_m[np.maximum(seg_of, 0)], np.uint64(1), np.uint64(2)) if len(seg_of) else np.zeros(0, np.uint64)
    uni = combine(src, t.h) if len(t.h) else np.zeros(0, np.uint64)
    bi = combine(src[1:], t.h[:-1], t.h[1:]) if len(t.h) > 1 else np.zeros(0, np.uint64)
    items = np.concatenate([uni, bi])
    item_tok = np.concatenate([np.arange(len(uni)), np.arange(1, len(t.h))]) if len(t.h) else np.zeros(0, np.int64)
    return t, items, item_tok, c


def char4_hashes(c: np.ndarray) -> np.ndarray:
    if len(c) < 4:
        return np.zeros(0, np.uint64)
    p, ipw = prefix_hash(c)
    s = np.arange(len(c) - 3)
    return fmix(span_hash(p, ipw, s, s + 4) ^ np.uint64(0x5BD1E995))


MASK = np.uint64((1 << HASH_BITS) - 1)


def buckets(h: np.ndarray) -> np.ndarray:
    return (h & MASK).astype(np.int64)


@dataclass
class K2Vocab:
    """Kept buckets: compact index for block A and block B buckets (-1 when pruned)."""

    map_a: np.ndarray
    map_b: np.ndarray

    @property
    def dim_a(self) -> int:
        return int(self.map_a.max()) + 1

    @property
    def dim(self) -> int:
        return self.dim_a + int(self.map_b.max()) + 1


def k2_full_buckets(prep: Prepared) -> tuple[np.ndarray, np.ndarray]:
    _, items, _, c = p_tokens_and_items(prep)
    return np.unique(buckets(items)), np.unique(buckets(char4_hashes(c)))


def k2_vocab(df_a: np.ndarray, df_b: np.ndarray, threshold: int) -> K2Vocab:
    keep_a = df_a >= threshold
    keep_b = df_b >= threshold
    map_a = np.full(len(df_a), -1, np.int64)
    map_a[keep_a] = np.arange(int(keep_a.sum()))
    map_b = np.full(len(df_b), -1, np.int64)
    map_b[keep_b] = np.arange(int(keep_b.sum()))
    return K2Vocab(map_a, map_b)


def k2_context(prep: Prepared, vocab: K2Vocab) -> K2Context:
    t, items, item_tok, c = p_tokens_and_items(prep)
    return K2Context(t.close, vocab.map_a[buckets(items)], item_tok, vocab.map_b[buckets(char4_hashes(c))])


def _l2_rows(m: sp.csr_matrix) -> sp.csr_matrix:
    m = m.tocsr()
    m.data = np.log1p(m.data)
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ m


def k2_features(ctx: K2Context, vocab: K2Vocab, p_cuts: Sequence[int]) -> sp.csr_matrix:
    """Rows of K2 vectors for the given P cuts (any order)."""
    p_cuts = np.asarray(p_cuts, dtype=np.int64)
    m = len(p_cuts)
    dim_a = vocab.dim_a
    # block A: cumulative counts over the sorted cuts
    ks = np.searchsorted(ctx.tok_close, p_cuts, "right")  # tokens closed inside each prefix
    order = np.argsort(ks, kind="stable")
    ks_sorted = ks[order]
    keep = ctx.ids_a >= 0
    ids = ctx.ids_a[keep]
    tok = ctx.item_tok[keep]
    seg = np.searchsorted(ks_sorted, tok, "right")  # first sorted cut that includes the item
    ok = seg < m
    d = sp.csr_matrix((np.ones(int(ok.sum())), (seg[ok], ids[ok])), shape=(m, dim_a))
    tri = sp.csr_matrix(np.tril(np.ones((m, m))))
    a_sorted = (tri @ d).tocsr()
    inv = np.empty(m, np.int64)
    inv[order] = np.arange(m)
    a = a_sorted[inv]
    # block B: 4-grams ending inside the last TAIL_CHARS_K2 characters of each prefix
    rows, cols = [], []
    for r, pc in enumerate(p_cuts):
        lo = max(0, pc - TAIL_CHARS_K2)
        hi = max(lo, pc - 3)
        x = ctx.char_ids_b[lo:hi]
        x = x[x >= 0]
        rows.append(np.full(len(x), r))
        cols.append(x)
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    b = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, vocab.dim - dim_a))
    return sp.hstack([_l2_rows(a), _l2_rows(b)], format="csr").astype(np.float32)


def k3_text(prep: Prepared, ct: Cut) -> str:
    return prep.p_text[max(0, ct.p_cut - TAIL_CHARS_K3): ct.p_cut]


# ---------------------------------------------------------------- final answers (side table)


_BOX = re.compile(r"\\boxed\s*\{")
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_LABEL = re.compile(r"^\s*(?:final answer|answer)\s*[:：]\s*", re.IGNORECASE)


def last_boxed(text: str) -> str | None:
    ms = list(_BOX.finditer(text))
    if not ms:
        return None
    i = ms[-1].end()
    depth = 1
    j = i
    while j < len(text) and depth:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[i: j - 1] if depth == 0 else None


def final_visible_text(segments: Sequence[dict]) -> str | None:
    model = [s for s in segments if is_model(s)]
    if not model:
        return None
    last_turn = model[-1].get("turn")
    target = None
    for s in model:
        if s.get("turn") == last_turn and s["kind"] == "text" and s["text"].strip():
            target = s["text"]
    return target


def extract_answer(segments: Sequence[dict]) -> str | None:
    text = final_visible_text(segments)
    if text is None:
        return None
    b = last_boxed(text)
    if b is not None:
        return b
    tags = _ANSWER_TAG.findall(text)
    if tags:
        return tags[-1]
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines:
        return None
    last = _LABEL.sub("", lines[-1])
    return last if len(last) <= 200 else None


def normalize_answer(a: str) -> str:
    x = "".join(a.split()).lower().rstrip(".,;:!?")
    while x.startswith("\\boxed{") and x.endswith("}"):
        b = last_boxed(x)
        if b is None:
            break
        x = b.rstrip(".,;:!?")
    return x


# ---------------------------------------------------------------- pairs and cuts


def pair_L(f: float, n_a: int, n_b: int, a_a: int, a_b: int) -> tuple[int, bool]:
    """L for a pair at f with final answers hidden; (-1, lowered) when the pair is not used at f."""
    L = int(math.floor(f * min(n_a, n_b)))
    lowered = False
    cands = [a for a in (a_a, a_b) if 0 <= a < L]
    if cands:
        L = min(cands)
        lowered = True
    return (L if L >= MIN_L else -1), lowered


def group_L(f: float, ns: Sequence[int], answers: Sequence[int]) -> int:
    L = int(math.floor(f * min(ns)))
    cands = [a for a in answers if 0 <= a < L]
    if cands:
        L = min(cands)
    return L if L >= MIN_L else -1


# ---------------------------------------------------------------- metrics


def pair_correct(v_pass: np.ndarray, v_fail: np.ndarray) -> np.ndarray:
    return np.where(v_pass > v_fail, 1.0, np.where(v_pass == v_fail, 0.5, 0.0))


def task_bootstrap_weights(task_codes: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial weights per unique task for n_boot resamples: (weights [n_boot, n_tasks], task index per row)."""
    uniq, idx = np.unique(task_codes, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot).astype(np.float64)
    return w, idx


def boot_mean(values: np.ndarray, task_codes: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    w, idx = task_bootstrap_weights(task_codes, n_boot, seed)
    s = np.bincount(idx, weights=values, minlength=w.shape[1])
    n = np.bincount(idx, minlength=w.shape[1]).astype(np.float64)
    b = (w @ s) / np.maximum(w @ n, 1e-12)
    return float(values.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_r2(v_res: np.ndarray, l_res: np.ndarray, task_codes: np.ndarray, n_boot: int = 2000,
            seed: int = 0) -> tuple[float, float, float]:
    """Share of within-group label variance explained: max(0, r)^2 of group-demeaned values and labels."""
    if len(v_res) == 0:
        return float("nan"), float("nan"), float("nan")

    def r2(sxy, sxx, syy):
        r = sxy / np.sqrt(np.maximum(sxx * syy, 1e-300))
        return np.where(r > 0, r * r, 0.0)

    w, idx = task_bootstrap_weights(task_codes, n_boot, seed)
    k = w.shape[1]
    sxy = np.bincount(idx, weights=v_res * l_res, minlength=k)
    sxx = np.bincount(idx, weights=v_res * v_res, minlength=k)
    syy = np.bincount(idx, weights=l_res * l_res, minlength=k)
    point = float(r2(sxy.sum(), sxx.sum(), syy.sum()))
    b = r2(w @ sxy, w @ sxx, w @ syy)
    return point, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def group_demean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, idx = np.unique(groups, return_inverse=True)
    s = np.bincount(idx, weights=values)
    n = np.bincount(idx)
    return values - (s / n)[idx]


def own_L(g: float, n: int, answer: int) -> int:
    """A1 (JustRL II's protocol): cut at a fraction of the attempt's own length, final answer still hidden."""
    L = int(math.floor(g * n))
    if 0 <= answer < L:
        L = answer
    return L if L >= MIN_L else -1


_STATED = re.compile(r"\\boxed\{|answer is|final answer|answer:", re.IGNORECASE)


def states_answer(prep: Prepared, ct: Cut) -> bool:
    """A5: the model text of the prefix already holds a boxed or stated candidate answer."""
    return bool(_STATED.search(prep.m_text[: ct.m_cut]))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted half; nan without both classes."""
    pos = labels == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s), np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i: j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty(len(s), np.float64)
    r[order] = ranks
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
