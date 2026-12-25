"""Tests of the extraction functions on a small synthetic record set.

The fixture tokenizer maps each character to its code point and the chat markers to their special ids, so
token counts are character counts plus one per marker, and every expected number below can be read by eye.
"""

import pytest

from rollout_build import contains_in_order
from rollout_extract import (
    END_THINK,
    EOT,
    START_THINK,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    Kind,
    Label,
    TokenSource,
    answer_offsets,
    conversation_segments,
    cut_text,
    family_of,
    is_model_segment,
    mask_secrets,
    split_prompt,
    split_response_tokens,
    task_grade,
)

SPECIAL = {START_THINK: "<|start_think|>", END_THINK: "<|end_think|>", TOOL_CALL_OPEN: "<tool_call>",
           TOOL_CALL_CLOSE: "</tool_call>", EOT: "<|eot_id|>"}
BY_TEXT = {v: k for k, v in SPECIAL.items()}


def decode(ids):
    return "".join(SPECIAL.get(i, chr(i)) if i >= 128000 else chr(i) for i in ids)


def encode(text):
    ids, i = [], 0
    while i < len(text):
        for marker, tid in BY_TEXT.items():
            if text.startswith(marker, i):
                ids.append(tid)
                i += len(marker)
                break
        else:
            ids.append(ord(text[i]))
            i += 1
    return ids


def gen(response_text, prompt_ids=(1, 2, 3)):
    return dict(prompt_token_ids=list(prompt_ids), response_token_ids=encode(response_text), request_options_json="{}",
                logprobs=None, response_policy_steps=None, stop_reason="stop", response_text=None, grades=[])


def msg(role, content=None, tool_calls=None):
    return dict(role=role, content=content, content_json=None, tool_calls=tool_calls, tool_call_id=None,
                attributes_json=None)


def entry(message, generation=None, invalid=None):
    return dict(message=message, invalid_message_json=invalid, generation=generation)


@pytest.mark.parametrize("task_id, expected", [
    ("nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym-" + "ab" * 32, ("reasoning_gym", None)),
    ("nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir-" + "0f" * 32, ("math_tir", None)),
    ("polaris-53k-" + "1" * 64, ("polaris-53k", None)),
    ("swe-rebench-v2-1-repaired-" + "c" * 64, ("swe-rebench-v2-1-repaired", None)),
    ("TaskTrove:DCAgent__exp_rpt_curriculum-easy-" + "d" * 64, ("tasktrove-dcagent-curriculum-easy", None)),
    ("tasktrove-curriculum_easy-" + "e" * 64, ("tasktrove-curriculum_easy", None)),
    ("contrastive_solver/software-engineering_20260613_152233_002", ("contrastive_solver", "software-engineering")),
    ("multi_solver/data-science_20260418_190236_005", ("multi_solver", "data-science")),
    ("goedel-iter2-2827", ("goedel", "iter2")),
    ("something-new", ("something-new", None)),
])
def test_family_of(task_id, expected):
    assert family_of(task_id) == expected


def grade(source, score, status="graded"):
    return dict(source=source, status=status, score=score, verdict="not_reported", score_min=0.0, score_max=1.0)


@pytest.mark.parametrize("grades, label", [
    ([grade("task_grading", 1.0)], Label.PASS),
    ([grade("task_grading", 0.0)], Label.FAIL),
    ([grade("task_grading", 0.999)], Label.PARTIAL),
    ([grade("output_capture", 1.0)], Label.NONE),
    ([grade("task_grading", None)], Label.NONE),
    ([grade("task_grading", 1.0, status="infra_error")], Label.NONE),
    ([grade("group_grader", 0.0), grade("task_grading", 1.0)], Label.PASS),
])
def test_task_grade_reads_only_the_task_grading_entry(grades, label):
    assert task_grade(grades).label == label


def test_split_response_tokens_keeps_every_token_in_order():
    ids = encode("<|start_think|>plan<|end_think|>Hi<tool_call>{\"a\":1}</tool_call><|eot_id|>")
    runs = split_response_tokens(ids)
    assert [k for k, _ in runs] == [Kind.REASONING, Kind.TEXT, Kind.TOOL_CALL]
    assert [t for _, r in runs for t in r] == ids
    # The terminator after a closed tool call joins the tool call.
    assert runs[-1][1][-1] == EOT


def test_split_response_tokens_unclosed_and_lone_close():
    runs = split_response_tokens(encode("<|start_think|>still thinking"))
    assert [k for k, _ in runs] == [Kind.REASONING]
    runs = split_response_tokens(encode("carried on<|end_think|>answer<|eot_id|>"))
    assert [k for k, _ in runs] == [Kind.REASONING, Kind.TEXT]
    assert decode(runs[1][1]) == "answer<|eot_id|>"


def conversation():
    return [
        entry(msg("user", "Solve it.")),
        entry(msg("user", "Answer in plain text.")),
        entry(msg("assistant", "", tool_calls=[dict(id="1", name="sh", arguments_json='{"c":"ls"}')]),
              gen('<|start_think|>look<|end_think|><tool_call>{"name": "sh", "arguments": {"c":"ls"}}</tool_call><|eot_id|>')),
        entry(msg("tool", "x" * 3000)),
        # A history turn: no generation; its recorded content carries literal markers.
        entry(msg("assistant", "<|start_think|>hm<|end_think|>Done.")),
        entry(None, invalid='{"role": 7}'),
    ]


def test_split_prompt():
    split = split_prompt(conversation())
    assert [m["content"] for m in split.prompt] == ["Solve it.", "Answer in plain text."]
    assert len(split.after) == 4


def test_assistant_turns_before_the_first_generation_are_task_context():
    # A pivot task: a recorded trajectory up to its pivot, then the one turn this policy sampled.
    conv = [entry(msg("user", "Do the task.")), entry(msg("assistant", "step 1")), entry(msg("user", "output 1")),
            entry(msg("assistant", "step 2"), gen("step 2<|eot_id|>"))]
    split = split_prompt(conv)
    assert [m["content"] for m in split.prompt] == ["Do the task.", "step 1", "output 1"]
    segs = conversation_segments(conv, decode, encode)
    assert [(s.kind, s.source, s.n_tokens) for s in segs] == [(Kind.TEXT, TokenSource.SAMPLED, 7)]


def test_conversation_segments():
    segs = conversation_segments(conversation(), decode, encode)
    assert [(s.role, s.kind, s.turn, s.source) for s in segs] == [
        ("assistant", Kind.REASONING, 0, TokenSource.SAMPLED),
        ("assistant", Kind.TOOL_CALL, 0, TokenSource.SAMPLED),
        ("tool", Kind.TOOL_RESULT, 0, TokenSource.OBSERVATION),
        ("assistant", Kind.REASONING, 1, TokenSource.HISTORY),
        ("assistant", Kind.TEXT, 1, TokenSource.HISTORY),
        ("invalid", Kind.TOOL_RESULT, 1, TokenSource.OBSERVATION),
    ]
    assert segs[0].text == "look" and segs[0].n_tokens == 6  # 4 characters and 2 markers
    assert segs[1].text == '{"name": "sh", "arguments": {"c":"ls"}}' and segs[1].n_tokens == len(segs[1].text) + 3
    assert segs[2].n_tokens == 3000
    assert segs[3].text == "hm" and segs[3].n_tokens == 4
    assert segs[4].text == "Done." and segs[4].n_tokens == 6  # 5 characters and the template's <|eot_id|>
    model = [s for s in segs if is_model_segment(s)]
    assert sum(s.n_tokens for s in model if s.source == TokenSource.SAMPLED) == len(conversation()[2]["generation"]["response_token_ids"])


def test_history_tool_calls_are_rendered_like_the_template():
    conv = [entry(msg("user", "q")),
            entry(msg("assistant", "ok", tool_calls=[dict(id="1", name="sh", arguments_json='{"c":1}')]))]
    segs = conversation_segments(conv, decode, encode)
    assert [s.kind for s in segs] == [Kind.TEXT, Kind.TOOL_CALL]
    assert segs[1].text == '{"name": "sh", "arguments": {"c":1}}'
    assert segs[0].n_tokens + segs[1].n_tokens == 2 + 1 + len(segs[1].text) + 2 + 1 + 1


def test_answer_offsets_boxed_and_plain():
    conv = [entry(msg("user", "q")),
            entry(msg("assistant", "So \\boxed{4}"), gen("<|start_think|>2+2<|end_think|>So \\boxed{4}<|eot_id|>"))]
    segs = conversation_segments(conv, decode, encode)
    off = answer_offsets(segs, encode)
    assert off.marker == "boxed"
    assert off.visible_start_char == 3 and off.visible_start_token == 5
    assert off.answer_char == 6 and off.answer_token == 8
    model_text = "".join(s.text for s in segs if is_model_segment(s))
    assert model_text[off.answer_char:].startswith("\\boxed{4}")
    conv[1] = entry(msg("assistant", "ninoerht"), gen("<|start_think|>rev<|end_think|>ninoerht<|eot_id|>"))
    off = answer_offsets(conversation_segments(conv, decode, encode), encode)
    assert (off.marker, off.answer_char, off.answer_token) == ("visible_start", 3, 5)
    conv[1] = entry(msg("assistant", ""), gen("<|start_think|>never closed"))
    assert answer_offsets(conversation_segments(conv, decode, encode), encode).marker == "none"


def test_cut_text_keeps_head_and_tail():
    text = "a" * 1500 + "b" * 100 + "c" * 500
    cut = cut_text(text)
    assert cut.startswith("a" * 1500) and cut.endswith("c" * 500) and "100 characters cut" in cut
    assert cut_text("short") == "short"


def test_mask_secrets():
    text, counts = mask_secrets("mail me at someone@example.org; token eyJhbGciOiJI.eyJzdWIiOiIx.c2lnbmF0dXJl; os.environ['X']")
    assert counts == {"jwt": 1, "email": 1}
    assert "<MASKED:email>" in text and "<MASKED:jwt>" in text and "os.environ['X']" in text


def test_contains_in_order():
    assert contains_in_order([1, 2, 3, 4, 5, 6], [[2, 3], [5]])
    assert not contains_in_order([1, 2, 3, 4, 5, 6], [[5], [2, 3]])
    assert not contains_in_order([1, 2, 3], [[3, 4]])


class FakeTok:
    @staticmethod
    def encode(text):
        return encode(text)


def test_masked_model_segment_gets_ids_of_its_masked_text():
    from collections import Counter

    from rollout_build import masked

    conv = [entry(msg("user", "q")),
            entry(msg("assistant", "x"), gen("<|start_think|>mail a@b.io<|end_think|>ok<|eot_id|>"))]
    segs = conversation_segments(conv, decode, encode)
    counts = Counter()
    out = masked(segs, counts, FakeTok)
    assert counts == {"reasoning:email": 1}
    assert out[0].text == "mail <MASKED:email>"
    assert out[0].ids == (START_THINK, *encode("mail <MASKED:email>"), END_THINK)
    assert out[0].n_tokens == len(out[0].ids)
    assert out[1] == segs[1]
