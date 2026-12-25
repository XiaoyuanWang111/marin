"""Tests for p2lib: causality of every feature, the prefix cut, pair lengths, answers and metrics.

Run from this folder: PYTHONPATH=. python -I -m pytest -q test_p2lib.py
"""

import math
import random

import numpy as np
import pytest

import p2lib as L

WORDS = ["wait", "the", "answer", "is", "x", "=", "3", "let", "me", "check", "so", "we", "have", "\\frac{1}{2}",
         "error", "file", "def", "return", "Hmm,", "double-check", "not", "sure", "\n", "\n\n", "a" * 12, "数学"]


def char_offsets(text: str) -> np.ndarray:
    """A tokenizer with one token per character, so that the cut is exactly a function of the token count."""
    return np.arange(1, len(text) + 1, dtype=np.int64)


def rand_text(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def model_seg(kind: str, text: str, turn: int) -> dict:
    lead = 1 if kind in L.LEAD_KINDS else 0
    return dict(role="assistant", kind=kind, text=text, n_tokens=len(text) + lead, turn=turn, source="sampled",
                orig_chars=len(text))


def env_seg(text: str, turn: int) -> dict:
    return dict(role="tool", kind="tool_result", text=text, n_tokens=len(text), turn=turn, source="observation",
                orig_chars=len(text))


def rand_record(rng: random.Random, agentic: bool) -> dict:
    segs = []
    if agentic:
        turn = 0
        for turn in range(rng.randint(1, 4)):
            segs.append(model_seg("reasoning", rand_text(rng, rng.randint(5, 60)), turn))
            segs.append(model_seg("tool_call", '{"name": "shell", "arguments": "{\\"command\\": \\"cat > /app/x.py\\"}"}',
                                  turn))
            segs.append(env_seg('{"exit_code": %d, "stdout": "%s"}' % (rng.choice([0, 1]), rand_text(rng, 20)), turn))
        segs.append(model_seg("text", rand_text(rng, rng.randint(3, 30)), turn + 1))
    else:
        segs.append(model_seg("reasoning", rand_text(rng, rng.randint(40, 300)), 0))
        segs.append(model_seg("text", rand_text(rng, rng.randint(3, 20)) + " \\boxed{42}", 0))
    return dict(segments=segs, n_model_tokens=sum(s["n_tokens"] for s in segs if L.is_model(s)))


def vocab_for(recs) -> L.K2Vocab:
    dfa = np.zeros(1 << L.HASH_BITS, np.int64)
    dfb = np.zeros(1 << L.HASH_BITS, np.int64)
    for r in recs:
        a, b = L.k2_full_buckets(L.prepare(r))
        dfa[a] += 1
        dfb[b] += 1
    return L.k2_vocab(dfa, dfb, 1)


def change_after(rec: dict, prep: L.Prepared, ct: L.Cut, rng: random.Random) -> dict:
    """A copy of rec whose text after the cut differs: the cut segment keeps only its prefix, later ones change."""
    segs = [dict(s) for s in prep.segs]
    if ct.n_segs:
        j = ct.n_segs - 1
        s = segs[j]
        kept = ct.m_cut - int(prep.m_seg_start[j]) if L.is_model(s) else -1
        if L.is_model(s) and kept < len(s["text"]):
            # a segment cut inside keeps its prefix and continues differently; a whole segment ends with its own
            # closing token in the real stream, so it is left as it is
            text = s["text"][:kept] + "Q" + rand_text(rng, 15)
            segs[j] = model_seg(s["kind"], text, s["turn"])
    for i in range(ct.n_segs, len(segs)):
        s = segs[i]
        segs[i] = model_seg(s["kind"], "zz " + rand_text(rng, 10), s["turn"]) if L.is_model(s) else env_seg(
            "Traceback error " + rand_text(rng, 10), s["turn"])
    segs.append(env_seg("No such file", 9))
    return dict(rec, segments=segs)


@pytest.mark.parametrize("agentic", [False, True])
def test_features_do_not_depend_on_text_after_the_cut(agentic):
    rng = random.Random(7 if agentic else 3)
    recs = [rand_record(rng, agentic) for _ in range(30)]
    vocab = vocab_for(recs)
    paths = ["/app/x.py", "x.py"]
    for rec in recs:
        prep = L.prepare(rec)
        for _ in range(6):
            Lc = rng.randint(0, prep.n_model)
            ct = L.cut(prep, Lc, char_offsets)
            rec2 = change_after(rec, prep, ct, rng)
            prep2 = L.prepare(rec2)
            ct2 = L.cut(prep2, Lc, char_offsets)
            assert ct2 == ct
            assert prep2.p_text[: ct.p_cut] == prep.p_text[: ct.p_cut]
            assert prep2.p_text[ct.p_cut:] != prep.p_text[ct.p_cut:]
            f1 = L.k1_features(prep, L.k1_context(prep, paths), ct)
            f2 = L.k1_features(prep2, L.k1_context(prep2, paths), ct2)
            np.testing.assert_array_equal(f1, f2)
            x1 = L.k2_features(L.k2_context(prep, vocab), vocab, [ct.p_cut]).toarray()
            x2 = L.k2_features(L.k2_context(prep2, vocab), vocab, [ct2.p_cut]).toarray()
            np.testing.assert_array_equal(x1, x2)
            assert L.k3_text(prep, ct) == L.k3_text(prep2, ct2)
            assert L.states_answer(prep, ct) == L.states_answer(prep2, ct2)


def test_k2_rows_match_one_cut_at_a_time():
    rng = random.Random(11)
    recs = [rand_record(rng, True) for _ in range(10)]
    vocab = vocab_for(recs)
    for rec in recs:
        prep = L.prepare(rec)
        ctx = L.k2_context(prep, vocab)
        cuts = [rng.randint(0, len(prep.p_text)) for _ in range(7)]
        together = L.k2_features(ctx, vocab, cuts).toarray()
        for i, c in enumerate(cuts):
            np.testing.assert_allclose(together[i], L.k2_features(ctx, vocab, [c]).toarray()[0], rtol=1e-6)


def test_empty_prefix_gives_identical_features():
    rng = random.Random(5)
    recs = [rand_record(rng, a) for a in (False, True, False, True)]
    vocab = vocab_for(recs)
    k1 = [L.k1_features(p, L.k1_context(p, []), L.cut(p, 0, char_offsets)) for p in map(L.prepare, recs)]
    k2 = [L.k2_features(L.k2_context(p, vocab), vocab, [L.cut(p, 0, char_offsets).p_cut]).toarray()
          for p in map(L.prepare, recs)]
    for a in k1[1:]:
        np.testing.assert_array_equal(a, k1[0])
    for a in k2[1:]:
        np.testing.assert_array_equal(a, k2[0])


def test_cut_rules_for_tool_results_and_lead_tokens():
    segs = [model_seg("reasoning", "abcd", 0), model_seg("tool_call", "xy", 0), env_seg("RESULT", 0),
            model_seg("text", "done", 1)]
    prep = L.prepare(dict(segments=segs))
    # stream: reasoning 5 tokens (1 lead), tool call 3 (1 lead), text 4
    assert prep.n_model == 12
    ct = L.cut(prep, 8, char_offsets)  # exactly the end of the tool call: the result is left out
    assert ct.env_included == () and ct.full_model_segs == (0, 1)
    assert prep.p_text[: ct.p_cut].endswith("xy")
    ct = L.cut(prep, 9, char_offsets)  # one token later: the result is in, then 1 token of text
    assert ct.env_included == (2,)
    assert prep.p_text[: ct.p_cut].endswith("RESULT\n[text]\nd")
    ct = L.cut(prep, 1, char_offsets)  # only the opening delimiter of the reasoning
    assert prep.p_text[: ct.p_cut] == "[reasoning]\n"
    assert ct.kind_tokens == (1, 0, 0)


def test_token_char_cut_scales_when_counts_disagree():
    seg = model_seg("text", "abcdefghij", 0)
    seg["n_tokens"] = 20  # the record counts twice as many tokens as the re-tokenization
    prep = L.prepare(dict(segments=[seg]))
    assert L.token_char_cut(prep, 0, 10, char_offsets) == 5


def test_pair_length_and_answer_hiding():
    assert L.pair_L(0.5, 1000, 3000, -1, -1) == (500, False)
    assert L.pair_L(0.9, 1000, 3000, 700, 2900) == (700, True)
    assert L.pair_L(0.1, 600, 3000, -1, -1) == (-1, False)  # 60 < 64
    assert L.pair_L(0.9, 1000, 1000, 50, 900) == (-1, True)
    assert L.group_L(0.5, [400, 800, 1200], [-1, 150, 900]) == 150
    assert L.own_L(0.6, 1000, 300) == 300 and L.own_L(0.2, 200, -1) == -1


def test_doubt_and_repetition_features():
    text = "wait " * 50 + "let me double-check this. Hmm, not sure."
    rec = dict(segments=[model_seg("reasoning", text, 0)])
    prep = L.prepare(rec)
    ct = L.cut(prep, prep.n_model, char_offsets)
    f = dict(zip(L.K1_NAMES, L.k1_features(prep, L.k1_context(prep, []), ct)))
    words = 50 + 8
    assert f["doubt_wait"] == pytest.approx(1000 * 50 / (words - 1), rel=0.05)  # the last word is not closed
    assert f["doubt_double_check"] > 0 and f["doubt_let_me"] > 0 and f["doubt_hmm"] > 0
    assert f["rep1"] > 0.8 and f["share_reasoning"] == 1.0


def test_tool_group():
    segs = [model_seg("tool_call", 'shell {"command": "cat > /app/x.py << EOF"}', 0),
            env_seg('{"exit_code": 0}', 0),
            model_seg("tool_call", 'shell {"command": "python /app/x.py"}', 1),
            env_seg('{"exit_code": 1, "stderr": "Traceback"}', 1),
            model_seg("text", "end", 2)]
    prep = L.prepare(dict(segments=segs))
    ctx = L.k1_context(prep, L.prompt_paths("Fix /app/x.py and README.md"))
    ct = L.cut(prep, prep.n_model, char_offsets)
    f = dict(zip(L.K1_NAMES, L.k1_features(prep, ctx, ct)))
    assert f["error_share"] == 0.5 and f["last_result_error"] == 1.0
    assert f["log_writes"] == pytest.approx(math.log(2)) and f["ran_after_last_write"] == 1.0
    assert f["prompt_path_touched"] == 1.0 and f["prompt_path_share"] == pytest.approx(1 / 2)
    ct1 = L.cut(prep, segs[0]["n_tokens"], char_offsets)
    f1 = dict(zip(L.K1_NAMES, L.k1_features(prep, ctx, ct1)))
    assert f1["ran_after_last_write"] == 0.0 and f1["log_tool_results"] == 0.0


def test_answers():
    segs = [model_seg("reasoning", "think", 0), model_seg("text", "So it is \\boxed{\\frac{1}{2}}.", 0)]
    assert L.extract_answer(segs) == "\\frac{1}{2}"
    assert L.normalize_answer(" \\boxed{ X = 3 }. ") == "x=3"
    segs = [model_seg("text", "blah\n\nFinal answer: Yes.", 0)]
    assert L.normalize_answer(L.extract_answer(segs)) == "yes"
    assert L.extract_answer([model_seg("text", "a" * 300, 0)]) is None


def test_metrics():
    v_pass = np.array([1.0, 2.0, 0.0, 1.0])
    v_fail = np.array([0.0, 3.0, 0.0, 0.0])
    np.testing.assert_array_equal(L.pair_correct(v_pass, v_fail), [1.0, 0.0, 0.5, 1.0])
    tasks = np.array(["a", "a", "b", "c"])
    m, lo, hi = L.boot_mean(L.pair_correct(v_pass, v_fail), tasks, 500)
    assert m == pytest.approx(0.625) and lo <= m <= hi
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 8)
    lab = rng.integers(0, 2, len(groups)).astype(float)
    lres = L.group_demean(lab, groups)
    r2, lo, hi = L.boot_r2(L.group_demean(lab * 3.0 + 1, groups), lres, groups, 200)
    assert r2 == pytest.approx(1.0)
    r2, lo, hi = L.boot_r2(L.group_demean(-lab, groups), lres, groups, 200)
    assert r2 == 0.0
    noise = rng.normal(size=len(groups))
    r2, lo, hi = L.boot_r2(L.group_demean(noise, groups), lres, groups, 500)
    assert r2 < 0.01 and lo <= r2 <= hi
    assert L.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert L.auc(np.array([1.0, 1.0]), np.array([0, 1])) == pytest.approx(0.5)
