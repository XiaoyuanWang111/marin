r"""Constant-reply and shuffled-reference controls on six public RL sources, graded by Marin's own code.

A constant reply such as ``Yes`` or ``B`` can score on many rows of a source for two reasons: it is
those rows' key (key share), or the grader accepts it beyond its key (excess). For each source this
script grades a fixed list of constant replies, the source's most frequent keys, and every row's
reference moved to another row (a seeded derangement), with the source's converter and grader from
the Marin checkout it runs in. It writes one JSON file per source and Markdown tables built from them.

Run it from the root of a Marin checkout (measured at 317abff4e805f5105bffc302760d982fb511d198):

    uv run python /path/to/measure_constant_replies.py measure --source polaris \
        --input polaris-data-53K.jsonl --out outputs
    PYTHONHASHSEED=0 uv run python /path/to/measure_constant_replies.py measure \
        --source generated-reasoning-gym --out outputs
    uv run python /path/to/measure_constant_replies.py tables --out outputs

README.md lists every input with its URL and sha256, the revisions it was checked on, and what each output
field means.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import random
import re
import signal
import sys
import time
from collections import Counter, defaultdict
from enum import StrEnum
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import reasoning_gym
from taskcompendium.convert.answers import BOXED_ANSWER_FORMAT, answer_task, exact_answer_task, math_answer_task
from taskcompendium.convert.nemotron_ultra import blend_component
from taskcompendium.grader import grader_config
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, Source, TaskSpec, TextMessage, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.task_grading import grade_task
from verifyit.grade import InvalidTask
from verifyit.modes.grade_reasoning_gym import score_reasoning_gym_answer
from verifyit.spec import McqExtraction, McqSpec

import experiments
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import ULTRA_REVISION
from experiments.post_training.task_curation.datasets.nemotron_ultra.graders import (
    convert_mcqa,
    convert_reasoning_gym,
    mcqa_reference,
)
from experiments.post_training.task_curation.datasets.reasoning_gym import tasks as reasoning_gym_tasks
from experiments.post_training.task_curation.tests.conversion import FIXTURE_GRADER_ENVIRONMENT

CHECKOUT_ROOT = Path(experiments.__file__).resolve().parent.parent
"""Root of the Marin checkout whose ``experiments`` package this interpreter imports."""
NEMOTRON_SCORERS = CHECKOUT_ROOT / "experiments/post_training/task_curation/datasets/nemotron_ultra/scorers"
"""The scorer modules that main ships with its Nemotron grade scripts (``skyrl_gym``)."""
sys.path.insert(0, str(NEMOTRON_SCORERS))

from skyrl_gym.envs.nemotron_ultra.answer_extraction import final_answer_text  # noqa: E402
from skyrl_gym.envs.nemotron_ultra.mcqa import grade_mcqa  # noqa: E402

_generate_spec = importlib.util.spec_from_file_location("generate", reasoning_gym_tasks.GENERATE)
assert _generate_spec is not None and _generate_spec.loader is not None
generate = importlib.util.module_from_spec(_generate_spec)
_generate_spec.loader.exec_module(generate)
"""Main's ``datasets/reasoning_gym/generate.py``, the generator of Marin's generated reasoning-gym source."""

logger = logging.getLogger("measure_constant_replies")

SEED = 20261224
"""Seed fixed when the controls were registered; it draws the row sample, the derangements and the generated entries."""
MAX_ROWS = 20_000
"""A source with more rows is graded on a seeded sample of this many rows (registered with the probes)."""
DEGENERATE_REPLIES = (
    "",
    "0",
    "1",
    "-1",
    "2",
    "Yes",
    "No",
    "True",
    "False",
    "A",
    "B",
    "C",
    "D",
    "E",
    "NaN",
    "None",
    r"\infty",
)
"""Probe (a): common keys and degenerate answers, the registered list."""
TOP_KEY_COUNT = 5
"""Probe (b): each source's most frequent keys."""
BINARY_KEYS = frozenset({"yes", "no", "true", "false"})
"""Normalized keys of the binary subset."""
SINGLE_LETTER = re.compile(r"\(?[a-j]\)?")
"""A normalized key that is one option letter A-J, optionally in parentheses: the single-letter subset."""
DEFECT_EXCESS = 0.01
DEFECT_EXCESS_ROWS = 5
"""Grader-defect flag (registered): a reply passes on at least 1 point and at least 5 rows beyond its key share."""
IMBALANCE_SHARE = 0.30
"""Key-imbalance flag (registered): a reply is the key of at least 30% of the rows."""
NO_KEY = "\x00none"
"""Normalized key of a reasoning-gym row without a reference; it equals no reply."""

MEASURED_REVISION = "317abff4e8"
"""Marin revision the controls were measured at; recorded on the tasks' ``Source`` only."""
PROBE_SOURCE = Source(dataset="probe", revision="probe", row="probe:0", importer_revision=MEASURED_REVISION)
PROBE_ROW = RawRow("probe-task", PROBE_SOURCE, {})
PROBE_PROMPT = "Probe question."
"""Prompt of the tasks built from a bare key; the graders read only the key and the reply."""
MATH_KEY_FIELDS = {"ultradata-math": "ground_truth", "polaris": "answer"}
"""The key field of each math source's rows."""
KNOWLEDGE_KEY_FIELD = "ground_truth"
MCQ_OPTIONS = 10
"""Option count of the UltraData Knowledge MCQ tasks, letters A-J."""
MATH_CHUNK = 64
"""Grading jobs per worker batch."""

NEMOTRON_DATASET = "nvidia/Nemotron-RL-Ultra-Training-Blends"
NEMOTRON_URL = f"https://huggingface.co/datasets/{NEMOTRON_DATASET}/resolve/{ULTRA_REVISION}"
"""The blend files at main's pinned revision (``components.ULTRA_REVISION``)."""
REASONING_GYM_COMPONENT = "ultra_sft_step3200_reasoning_gym"
"""The ``rlvr1.jsonl`` component that main's ``components.py`` maps to its reasoning-gym converter."""
MCQA_COMPONENT = "ultra_sft_step3200_stem_mcqa_cot_rima_new"
"""The ``rlvr2.jsonl`` component that main's ``components.py`` maps to its MCQA converter (``stem_mcqa_rima``)."""
MCQA_LETTERS = tuple("ABCDEFGHIJ")
SCORER_CALL_TIMEOUT = 20
"""Seconds per reasoning-gym scorer call before it counts as 0 (a guard of this script, not a Marin setting)."""
GENERATION_TIMEOUT = 90
"""Seconds to generate one task type's sampled entries before the type is reported as timed out."""
GENERATED_ENTRIES_PER_TASK = 10
"""Seeded entries per task type of the generated source (1,040 rows over 104 types)."""
KNOWN_CONSTANT_ENTRIES = 50
"""Seeded entries per generated task type for the known constant replies."""
KNOWN_CONSTANTS = {
    "complex_arithmetic": "NaN",
    "coin_flip": "0",
    "propositional_logic": "P \u2228 Q",
    "puzzle24": "1*2*3*4",
}
"""Constant replies an earlier measurement found scoring on these task types with reasoning-gym 0.1.25, before
main's scorer repairs."""


class SourceName(StrEnum):
    ULTRADATA_MATH = "ultradata-math"
    ULTRADATA_KNOWLEDGE = "ultradata-knowledge"
    POLARIS = "polaris"
    NEMOTRON_REASONING_GYM = "nemotron-reasoning-gym"
    GENERATED_REASONING_GYM = "generated-reasoning-gym"
    STEM_MCQA_RIMA = "stem-mcqa-rima"


OUTPUT_STEMS = {
    SourceName.ULTRADATA_MATH: "ultradata_math",
    SourceName.POLARIS: "polaris",
    SourceName.ULTRADATA_KNOWLEDGE: "ultradata_knowledge",
    SourceName.NEMOTRON_REASONING_GYM: "nemotron_reasoning_gym",
    SourceName.GENERATED_REASONING_GYM: "marin_reasoning_gym_generated",
    SourceName.STEM_MCQA_RIMA: "stem_mcqa_rima",
}
"""Output file name of each source, in the order of the tables."""

EXPECTED_INPUTS: dict[SourceName, tuple[tuple[str, str], ...]] = {
    SourceName.ULTRADATA_MATH: (
        ("Math_part-1-of-4.jsonl", "7253d74d827b0c357fef12646a4c247b6894e95adafd56cdae67b713d4220150"),
        ("Math_part-2-of-4.jsonl", "33a2aaca39443504dff81e234421308ebbb3135627a1dfa5501e3487f4b69f7f"),
        ("Math_part-3-of-4.jsonl", "778ecc93e229f2a1c3197561c977e87f86afe630383bf1b3779adf05c07e5d70"),
        ("Math_part-4-of-4.jsonl", "1838dd71bf537ff8a5d0ed87aa11b43d4ef07220a21b5a759a0d74b57f0e289e"),
    ),
    SourceName.ULTRADATA_KNOWLEDGE: (
        ("Knowledge_part-1-of-2.jsonl", "58b3da341cd5b2ddcd0d4cb6d4d0252cea0512b55b8f89e8f58d1bb44cd7d5da"),
        ("Knowledge_part-2-of-2.jsonl", "3f5aafb1629d195099639906af0f468a869f81b0756c65044158cddeae446660"),
    ),
    SourceName.POLARIS: (
        ("polaris-data-53K.jsonl", "116d5a2b54fab25dc0fc1850ada2c8c8c4f2f1611a7f8835f86a1ccc46337fbf"),
    ),
    SourceName.NEMOTRON_REASONING_GYM: (
        ("rlvr1_reasoning_gym.jsonl", "7479a0e3b7f3fd3c213658f9027625d6f4b0036501caad1d506751c3236f758b"),
    ),
    SourceName.GENERATED_REASONING_GYM: (),
    SourceName.STEM_MCQA_RIMA: (
        ("rlvr2_stem_mcqa_rima.jsonl", "3f9784ca3b9b0356b96f67f24dcc39614e25b9f1cd46f85e608ee14f583d106f"),
    ),
}
"""The audited input files of each source, in the order ``--input`` takes them, with their sha256 (README.md)."""


class CallTimeout(Exception):
    pass


def _raise_timeout(_signum: int, _frame: object) -> None:
    raise CallTimeout()


# Keys, probes, sampling and flags.


def normalized_key(answer: str) -> str:
    """Strip ``$``, unwrap ``\\text``, ``\\textbf`` and ``\\mathrm``, drop a trailing period, and casefold."""
    answer = answer.strip().strip("$").strip()
    answer = re.sub(r"^\\text\{(.*)\}$", r"\1", answer)
    answer = re.sub(r"^\\textbf\{(.*)\}$", r"\1", answer)
    answer = re.sub(r"^\\mathrm\{(.*)\}$", r"\1", answer)
    answer = answer.strip().rstrip(".").strip()
    return answer.casefold()


def sampled_indices(n: int) -> tuple[list[int], bool]:
    """All row indices, or a sorted seeded sample of ``MAX_ROWS`` of them, and whether it is a sample."""
    if n <= MAX_ROWS:
        return list(range(n)), False
    return sorted(random.Random(SEED).sample(range(n), MAX_ROWS)), True


def derangement(n: int) -> list[int]:
    """A seeded permutation with ``perm[i] != i`` for every ``i`` (Sattolo's algorithm: one n-cycle)."""
    rng = random.Random(SEED)
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def top_keys(raw_keys: list[str], count: int) -> list[tuple[str, str, int]]:
    """The most frequent normalized keys as (normalized key, most frequent raw spelling, rows)."""
    by_norm: dict[str, Counter] = {}
    for raw in raw_keys:
        by_norm.setdefault(normalized_key(raw), Counter())[raw.strip()] += 1
    counts = Counter({key: sum(spellings.values()) for key, spellings in by_norm.items()})
    return [(key, by_norm[key].most_common(1)[0][0], rows) for key, rows in counts.most_common(count)]


def probes_for(top: list[tuple[str, str, int]]) -> list[tuple[str, str]]:
    """Probe (a), the degenerate replies, then probe (b), the most frequent keys' raw spellings."""
    return [("a", reply) for reply in DEGENERATE_REPLIES] + [("b", raw) for _, raw, _ in top]


def collision_rate(norm_keys: list[str]) -> float:
    """The chance that two rows drawn at random share a normalized key."""
    n = len(norm_keys)
    return sum((count / n) ** 2 for count in Counter(norm_keys).values()) if n else 0.0


def cross_collision_rate(recipient_keys: list[str], donor_keys: list[str]) -> float:
    """The chance that a donor drawn from ``donor_keys`` shares a recipient's normalized key."""
    donors = Counter(donor_keys)
    n_donors, n_recipients = len(donor_keys), len(recipient_keys)
    if not (n_recipients and n_donors):
        return 0.0
    return sum((count / n_recipients) * (donors[key] / n_donors) for key, count in Counter(recipient_keys).items())


def summary(probe: str, reply: str, rewards: list[float], norm_keys: list[str]) -> dict[str, Any]:
    """Pass rate, key share and excess of one reply over rows with the given rewards and keys."""
    n = len(rewards)
    target = normalized_key(reply)
    key_rows = sum(1 for key in norm_keys if key == target) if reply != "" else 0
    pass_rows = sum(1 for reward in rewards if reward >= 1.0)
    return {
        "probe": probe,
        "reply": reply,
        "rows": n,
        "pass_rows": pass_rows,
        "partial_rows": sum(1 for reward in rewards if 0.0 < reward < 1.0),
        "mean_reward": (sum(rewards) / n) if n else 0.0,
        "pass_rate": pass_rows / n if n else 0.0,
        "key_rows": key_rows,
        "key_share": key_rows / n if n else 0.0,
        "excess": (pass_rows - key_rows) / n if n else 0.0,
        "excess_rows": pass_rows - key_rows,
    }


def flags(row: dict[str, Any]) -> list[str]:
    """The registered flags a summary row meets."""
    out = []
    if row["excess"] >= DEFECT_EXCESS and row["excess_rows"] >= DEFECT_EXCESS_ROWS:
        out.append("GRADER_DEFECT")
    if row["key_share"] >= IMBALANCE_SHARE:
        out.append("KEY_IMBALANCE")
    return out


def shuffled_summary(rewards: list[float], members: list[int], norm_keys: list[str], perm: list[int]) -> dict[str, Any]:
    """Shuffled-reference passes of a subset, its collision rates and its same-key donor pairs."""
    subset_keys = [norm_keys[j] for j in members]
    passes = sum(1 for j in members if rewards[j] >= 1.0)
    return {
        "rows": len(members),
        "pass_rows": passes,
        "pass_rate": passes / len(members),
        "collision_rate": collision_rate(subset_keys),
        "cross_collision_rate": cross_collision_rate(subset_keys, norm_keys),
        "same_norm_key_rows": sum(1 for j in members if norm_keys[j] == norm_keys[perm[j]]),
    }


def jsonl_rows(paths: list[Path]) -> list[dict[str, Any]]:
    """The rows of the JSONL files, in order."""
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh)
    return rows


def kept_component_lines(path: Path, component: str) -> list[str]:
    """The lines of ``path`` whose blend component is ``component``, each ending in a newline."""
    with open(path, encoding="utf-8") as fh:
        lines = [line if line.endswith("\n") else line + "\n" for line in fh]
    return [line for line in lines if blend_component(json.loads(line)) == component]


def lines_sha256(lines: list[str]) -> str:
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def reply_reward(task: TaskSpec, reply: str) -> tuple[float, str]:
    """Grade one assistant reply with ``grade_task``, as the pipeline does: (reward, status)."""
    events = (*task.context.events, TextMessage(role="assistant", content=reply))
    result = grade_task(task, GradingAttempt(ConversationTrace(events=events)))
    reward = result.reward if (result.status == Outcome.GRADED and result.reward is not None) else 0.0
    return float(reward), str(result.status)


# UltraData Math and Polaris: main has no converter for either, so each row is main's math_answer_task.

_MATH_TASKS: dict[str, TaskSpec | ImportRejection] = {}


def math_task(key: str) -> TaskSpec | ImportRejection:
    """Main's ``math_answer_task`` on a boxed-or-bare key with the boxed answer format, cached by key."""
    if key not in _MATH_TASKS:
        _MATH_TASKS[key] = math_answer_task(
            PROBE_ROW, prompt=PROBE_PROMPT, answer=key, answer_format=BOXED_ANSWER_FORMAT
        )
    return _MATH_TASKS[key]


def boxed(reply: str) -> str:
    return "" if reply == "" else f"\\boxed{{{reply}}}"


def math_grade(job: tuple[str, str]) -> tuple[str, str, float, str]:
    """Grade a reply against a key: (key, reply, reward, status)."""
    key, reply = job
    task = math_task(key)
    if isinstance(task, ImportRejection):
        return key, reply, 0.0, "rejected"
    reward, status = reply_reward(task, reply)
    return key, reply, reward, status


def measure_math(source: SourceName, paths: list[Path], workers: int) -> dict[str, Any]:
    """Constants graded once per distinct key (a constant's grade depends only on key and reply), then
    every row against its derangement donor's unwrapped key."""
    rows = jsonl_rows(paths)
    total = len(rows)
    indices, sampled = sampled_indices(total)
    key_field = MATH_KEY_FIELDS[source]
    kept, rejected = [], Counter()
    for i in indices:
        key = str(rows[i][key_field])
        task = math_task(key)
        if isinstance(task, ImportRejection):
            rejected[task.reason] += 1
            continue
        kept.append((key, verifyit_spec(task.grader).expected))
    n = len(kept)
    raw_keys = [key for key, _ in kept]
    expected = [value for _, value in kept]
    norm_keys = [normalized_key(key) for key in raw_keys]
    top = top_keys(raw_keys, TOP_KEY_COUNT)
    probes = probes_for(top)
    perm = derangement(n)
    distinct = sorted(set(raw_keys))
    jobs = [(key, boxed(reply)) for _, reply in probes for key in distinct]
    shuffled_jobs = [(raw_keys[j], boxed(expected[perm[j]])) for j in range(n)]
    logger.info(
        "%s: %d rows, %d used, %d kept, %d distinct keys, %d jobs",
        source,
        total,
        len(indices),
        n,
        len(distinct),
        len(jobs) + len(shuffled_jobs),
    )
    results: dict[tuple[str, str], float] = {}
    statuses: Counter = Counter()
    with Pool(workers) as pool:
        for key, reply, reward, status in pool.imap_unordered(math_grade, jobs, chunksize=MATH_CHUNK):
            results[(key, reply)] = reward
            statuses[status] += 1
        shuffled = [reward for _, _, reward, _ in pool.imap(math_grade, shuffled_jobs, chunksize=MATH_CHUNK)]
    subsets: dict[str, Any] = {}
    candidates = (
        ("all", list(range(n))),
        ("binary", [j for j in range(n) if norm_keys[j] in BINARY_KEYS]),
        ("single_letter", [j for j in range(n) if SINGLE_LETTER.fullmatch(norm_keys[j])]),
    )
    for name, members in candidates:
        if not members:
            continue
        subset_keys = [norm_keys[j] for j in members]
        constants = [
            summary(probe, reply, [results[(raw_keys[j], boxed(reply))] for j in members], subset_keys)
            for probe, reply in probes
        ]
        subsets[name] = {
            "rows": len(members),
            "constants": constants,
            "shuffled": shuffled_summary(shuffled, members, norm_keys, perm),
        }
    different = [
        (raw_keys[j], raw_keys[perm[j]]) for j in range(n) if shuffled[j] >= 1.0 and norm_keys[j] != norm_keys[perm[j]]
    ]
    return {
        "source": OUTPUT_STEMS[source],
        "inputs": [path.name for path in paths],
        "rows_total": total,
        "rows_used": len(indices),
        "sampled": sampled,
        "seed": SEED,
        "rows_kept": n,
        "rejected": dict(rejected),
        "distinct_keys": len(distinct),
        "top_keys": top,
        "grade_statuses": dict(statuses),
        "subsets": subsets,
        "shuffled_pass_different_norm_key": {"count": len(different), "examples": different[:40]},
    }


# UltraData Knowledge: exact match, and verifyit mcq with FINAL_CHOICE for single-letter keys.

_KNOWLEDGE_TASKS: dict[str, TaskSpec | ImportRejection] = {}


def is_mcq_key(key: str) -> bool:
    return bool(SINGLE_LETTER.fullmatch(normalized_key(key)))


def knowledge_task(key: str) -> TaskSpec | ImportRejection:
    """An MCQ task (``FINAL_CHOICE``) for a single-letter key, else main's case-insensitive exact match."""
    if key not in _KNOWLEDGE_TASKS:
        if is_mcq_key(key):
            letter = normalized_key(key).strip("()").upper()
            spec = McqSpec(letter, options=MCQ_OPTIONS, extraction=McqExtraction.FINAL_CHOICE)
            _KNOWLEDGE_TASKS[key] = answer_task(PROBE_ROW, prompt=PROBE_PROMPT, spec=spec)
        else:
            _KNOWLEDGE_TASKS[key] = exact_answer_task(PROBE_ROW, prompt=PROBE_PROMPT, answers=(key,), ignore_case=True)
    return _KNOWLEDGE_TASKS[key]


def knowledge_grade(key: str, reply: str) -> float:
    task = knowledge_task(key)
    if isinstance(task, ImportRejection):
        return 0.0
    return reply_reward(task, reply)[0]


def measure_knowledge(paths: list[Path]) -> dict[str, Any]:
    """Bare replies; the shuffled reply is the donor row's raw key."""
    rows = jsonl_rows(paths)
    total = len(rows)
    indices, sampled = sampled_indices(total)
    kept, rejected = [], Counter()
    for i in indices:
        key = str(rows[i][KNOWLEDGE_KEY_FIELD])
        task = knowledge_task(key)
        if isinstance(task, ImportRejection):
            rejected[task.reason] += 1
            continue
        kept.append(key)
    n = len(kept)
    norm_keys = [normalized_key(key) for key in kept]
    top = top_keys(kept, TOP_KEY_COUNT)
    probes = probes_for(top)
    logger.info("ultradata-knowledge: %d rows, %d kept", total, n)
    rewards = {(key, reply): knowledge_grade(key, reply) for _, reply in probes for key in set(kept)}
    perm = derangement(n)
    shuffled = [knowledge_grade(kept[j], kept[perm[j]]) for j in range(n)]
    golden = [knowledge_grade(key, key) for key in kept]
    mcq = [j for j in range(n) if is_mcq_key(kept[j])]
    exact = [j for j in range(n) if not is_mcq_key(kept[j])]
    subsets = {}
    for name, members in (("all", list(range(n))), ("single_letter_mcq", mcq), ("exact_match_rows", exact)):
        subset_keys = [norm_keys[j] for j in members]
        subsets[name] = {
            "rows": len(members),
            "constants": [
                summary(probe, reply, [rewards[(kept[j], reply)] for j in members], subset_keys)
                for probe, reply in probes
            ],
            "letter_counts": dict(Counter(subset_keys).most_common()) if name == "single_letter_mcq" else None,
            "shuffled": shuffled_summary(shuffled, members, norm_keys, perm),
        }
    return {
        "source": OUTPUT_STEMS[SourceName.ULTRADATA_KNOWLEDGE],
        "inputs": [path.name for path in paths],
        "rows_total": total,
        "rows_used": len(indices),
        "sampled": sampled,
        "rows_kept": n,
        "rejected": dict(rejected),
        "top_keys": top,
        "golden_pass_rows": sum(1 for reward in golden if reward >= 1),
        "subsets": subsets,
    }


# Reasoning gym: main's shipped grade scripts' logic, in process.


def reasoning_gym_reward(dataset: str, entry: dict[str, Any], answer: str) -> tuple[float, str]:
    """``score_reasoning_gym_answer`` with a per-call alarm; a scorer exception gives 0, as the grade scripts do.

    Returns (reward, status).
    """
    signal.alarm(SCORER_CALL_TIMEOUT)
    try:
        try:
            return float(score_reasoning_gym_answer(dataset, entry, answer)), "ok"
        except InvalidTask:
            return 0.0, "invalid_task"
        except CallTimeout:
            return 0.0, "timeout"
        except Exception:
            reference = entry["answer"]
            if reference is not None and not score_reasoning_gym_answer(dataset, entry, reference) > 0:
                return 0.0, "reference_does_not_score"
            return 0.0, "scorer_raised"
    finally:
        signal.alarm(0)


def nemotron_reward(dataset: str, entry: dict[str, Any], reply: str) -> tuple[float, str]:
    """Nemotron's reasoning-gym grade script: the reply's final answer text, then the scorer."""
    return reasoning_gym_reward(dataset, entry, final_answer_text(reply))


def block_summary(
    members: list[int],
    probes: list[tuple[str, str]],
    rewards: dict[str, list[float]],
    golden: list[float | None],
    shuffled: list[float | None],
    norm_keys: list[str],
    keyed: list[bool],
) -> dict[str, Any]:
    """Constants, golden and shuffled summaries of a group of reasoning-gym rows."""
    subset_keys = [norm_keys[j] for j in members]
    shuffled_rewards = [shuffled[j] for j in members if shuffled[j] is not None]
    gold = [golden[j] for j in members if golden[j] is not None]
    passes = sum(1 for reward in shuffled_rewards if reward >= 1)
    return {
        "rows": len(members),
        "constants": [
            summary(probe, reply, [rewards[reply][j] for j in members], subset_keys) for probe, reply in probes
        ],
        "golden": {"rows": len(gold), "pass_rows": sum(1 for reward in gold if reward >= 1)},
        "shuffled": {
            "rows": len(shuffled_rewards),
            "pass_rows": passes,
            "pass_rate": (passes / len(shuffled_rewards)) if shuffled_rewards else 0.0,
            "collision_rate": collision_rate([norm_keys[j] for j in members if keyed[j]]),
        },
    }


def known_constant_summary(task: str, rewards: list[float]) -> dict[str, Any]:
    return {
        "reply": KNOWN_CONSTANTS[task],
        "rows": len(rewards),
        "full": sum(1 for reward in rewards if reward >= 1),
        "mean_reward": (sum(rewards) / len(rewards)) if rewards else None,
    }


def measure_nemotron_reasoning_gym(path: Path) -> dict[str, Any]:
    """Main's ``convert_reasoning_gym`` on the component rows; bare replies (the declared plain-text format)."""
    signal.signal(signal.SIGALRM, _raise_timeout)
    context = ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT)
    lines = kept_component_lines(path, REASONING_GYM_COMPONENT)
    tasks, rejected = [], Counter()
    for line in lines:
        data = json.loads(line)
        source = Source(
            dataset=NEMOTRON_DATASET,
            revision=ULTRA_REVISION[:10],
            row=f"rlvr1.jsonl:{data.get('uuid')}",
            importer_revision=MEASURED_REVISION,
        )
        result = convert_reasoning_gym(RawRow(f"rg-{data.get('uuid')}", source, data), context)
        if isinstance(result, ImportRejection):
            rejected[result.reason] += 1
            continue
        contract = grader_config(result.task)["contract"]
        entry = {"question": contract["question"], "answer": contract.get("answer"), "metadata": contract["metadata"]}
        tasks.append((contract["metadata"]["source_dataset"], entry))
    n = len(tasks)
    types = Counter(dataset for dataset, _ in tasks)
    logger.info("nemotron-reasoning-gym: %d component rows, %d converted, %d types", len(lines), n, len(types))
    keyed = [entry["answer"] is not None for _, entry in tasks]
    raw_keys = [entry["answer"] if has_key else "" for (_, entry), has_key in zip(tasks, keyed, strict=True)]
    norm_keys = [normalized_key(key) if has_key else NO_KEY for key, has_key in zip(raw_keys, keyed, strict=True)]
    top = top_keys([key for key, has_key in zip(raw_keys, keyed, strict=True) if has_key], TOP_KEY_COUNT)
    probes = probes_for(top)
    by_type: dict[str, list[int]] = defaultdict(list)
    for j, (dataset, _) in enumerate(tasks):
        by_type[dataset].append(j)
    # Probe (b'): each task type's own most frequent key, graded on that type's rows.
    type_top = {}
    for dataset, members in by_type.items():
        type_keys = [raw_keys[j] for j in members if keyed[j]]
        if type_keys:
            type_top[dataset] = top_keys(type_keys, 1)[0]
    statuses: Counter = Counter()
    rewards: dict[str, list[float]] = {}
    for _, reply in probes:
        graded = [nemotron_reward(dataset, entry, reply) for dataset, entry in tasks]
        statuses.update(status for _, status in graded)
        rewards[reply] = [reward for reward, _ in graded]
        logger.info("probe %r: %d full", reply, sum(1 for reward in rewards[reply] if reward >= 1))
    golden = [
        nemotron_reward(dataset, entry, entry["answer"])[0] if entry["answer"] is not None else None
        for dataset, entry in tasks
    ]
    type_top_rewards = {
        dataset: [nemotron_reward(*tasks[j], type_top[dataset][1])[0] for j in by_type[dataset]] for dataset in type_top
    }
    perm = derangement(n)
    shuffled = [nemotron_reward(*tasks[j], raw_keys[perm[j]])[0] if keyed[perm[j]] else None for j in range(n)]
    both_keyed = [j for j in range(n) if keyed[j] and keyed[perm[j]]]
    known = {
        task: known_constant_summary(task, [nemotron_reward(*tasks[j], reply)[0] for j in by_type.get(task, [])])
        for task, reply in KNOWN_CONSTANTS.items()
    }
    out = {
        "source": "nemotron_rlvr1_reasoning_gym",
        "input": {"url": f"{NEMOTRON_URL}/rlvr1.jsonl", "revision": ULTRA_REVISION},
        "component_rows": len(lines),
        "kept_subset_sha256": lines_sha256(lines),
        "converted": n,
        "rejected": dict(rejected),
        "types": dict(types.most_common()),
        "top_keys": top,
        "grade_statuses": dict(statuses),
        "all": block_summary(list(range(n)), probes, rewards, golden, shuffled, norm_keys, keyed),
        "by_type": {},
        "shuffled_same_norm_key": {
            "pairs_with_both_keys": len(both_keyed),
            "same_norm_key_pairs": sum(1 for j in both_keyed if norm_keys[j] == norm_keys[perm[j]]),
        },
        "known_constants": known,
    }
    for dataset, members in sorted(by_type.items(), key=lambda item: -len(item[1])):
        block = block_summary(members, probes, rewards, golden, shuffled, norm_keys, keyed)
        if dataset in type_top:
            block["type_top_key"] = summary(
                "b'", type_top[dataset][1], type_top_rewards[dataset], [norm_keys[j] for j in members]
            )
        out["by_type"][dataset] = block
    return out


def require_hash_seed(seed: int) -> None:
    """Fail unless string hashing uses ``seed``: some generators iterate over sets (main's ``generate.py``)."""
    if sys.flags.ignore_environment or os.environ.get("PYTHONHASHSEED") != str(seed):
        raise SystemExit(f"Run the generated source with PYTHONHASHSEED={seed}, and without python -I or -E.")


def measure_generated_reasoning_gym() -> dict[str, Any]:
    """Main's generator rows through ``convert_generated``, graded the way its shipped grade script grades them.

    Each type contributes ``GENERATED_ENTRIES_PER_TASK`` entry indices drawn with seed ``SEED`` plus its registry
    position. Kept rows are scored on a regenerated entry with the raw reply.
    """
    require_hash_seed(reasoning_gym_tasks.PYTHON_HASH_SEED)
    signal.signal(signal.SIGALRM, _raise_timeout)
    excluded = dict(reasoning_gym_tasks.EXCLUDED_GENERATORS)
    names = generate.task_names(excluded)
    context = ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT)
    rows, rejected, timed_out = [], defaultdict(Counter), []
    for position, name in enumerate(names):
        picks = random.Random(SEED + position).sample(range(generate.ROWS_PER_TASK), GENERATED_ENTRIES_PER_TASK)
        indices = frozenset(index * len(names) + position for index in picks)
        signal.alarm(GENERATION_TIMEOUT)
        try:
            generated = list(
                generate.generated_rows(
                    reasoning_gym_tasks.GENERATOR_VERSION, excluded, reasoning_gym_tasks.PYTHON_HASH_SEED, 0, 1, indices
                )
            )
        except CallTimeout:
            timed_out.append(name)
            continue
        finally:
            signal.alarm(0)
        for row_index, data in generated:
            # The source reads these rows back from generate.py's JSONL, so round-trip them the same way.
            data = json.loads(json.dumps(data, default=generate.json_value))
            source = Source(
                dataset="marin-reasoning-gym-generated",
                revision=reasoning_gym_tasks.GENERATOR_VERSION,
                row=f"generated:{row_index}",
                importer_revision=MEASURED_REVISION,
            )
            result = reasoning_gym_tasks.convert_generated(RawRow(f"gen-{row_index}", source, data), context)
            if isinstance(result, ImportRejection):
                rejected[name][result.reason] += 1
                continue
            rows.append((name, data["generation"]["index"], data["entry"]))
    logger.info("generated-reasoning-gym: %d rows kept, timed out %s", len(rows), timed_out)
    datasets: dict[str, Any] = {}

    def regenerated(name: str, index: int) -> dict[str, Any]:
        if name not in datasets:
            datasets[name] = reasoning_gym.create_dataset(
                name, size=generate.ROWS_PER_TASK, seed=generate.task_seed(name)
            )
        return datasets[name][index]

    entries = [(name, regenerated(name, index), recorded) for name, index, recorded in rows]
    n = len(entries)
    keyed = [isinstance(recorded["answer"], str) for _, _, recorded in entries]
    raw_keys = [recorded["answer"] if has_key else "" for (_, _, recorded), has_key in zip(entries, keyed, strict=True)]
    norm_keys = [normalized_key(key) if has_key else NO_KEY for key, has_key in zip(raw_keys, keyed, strict=True)]
    top = top_keys([key for key, has_key in zip(raw_keys, keyed, strict=True) if has_key], TOP_KEY_COUNT)
    probes = probes_for(top)
    rewards = {reply: [reasoning_gym_reward(name, entry, reply)[0] for name, entry, _ in entries] for _, reply in probes}
    golden: list[float | None] = []
    for name, entry, _ in entries:
        candidate = generate.positive_candidate(name, entry)
        golden.append(reasoning_gym_reward(name, entry, candidate)[0] if candidate else None)
    perm = derangement(n)
    shuffled = [
        reasoning_gym_reward(entries[j][0], entries[j][1], raw_keys[perm[j]])[0] if keyed[perm[j]] else None
        for j in range(n)
    ]
    by_type: dict[str, list[int]] = defaultdict(list)
    for j, (name, _, _) in enumerate(entries):
        by_type[name].append(j)
    known = {}
    for task, reply in KNOWN_CONSTANTS.items():
        position = names.index(task)
        picks = random.Random(SEED + position).sample(range(generate.ROWS_PER_TASK), KNOWN_CONSTANT_ENTRIES)
        dataset = reasoning_gym.create_dataset(task, size=generate.ROWS_PER_TASK, seed=generate.task_seed(task))
        known[task] = known_constant_summary(task, [reasoning_gym_reward(task, dataset[i], reply)[0] for i in picks])
    return {
        "source": "marin_reasoning_gym_generated",
        "generator_version": reasoning_gym_tasks.GENERATOR_VERSION,
        "excluded": sorted(excluded),
        "task_types": len(names),
        "entries_per_task": GENERATED_ENTRIES_PER_TASK,
        "seed": SEED,
        "timed_out": timed_out,
        "rows_kept": n,
        "rejected_by_type": {name: dict(reasons) for name, reasons in rejected.items()},
        "rejected_total": dict(sum((Counter(reasons) for reasons in rejected.values()), Counter())),
        "top_keys": top,
        "all": block_summary(list(range(n)), probes, rewards, golden, shuffled, norm_keys, keyed),
        "by_type": {
            name: block_summary(members, probes, rewards, golden, shuffled, norm_keys, keyed)
            for name, members in sorted(by_type.items())
        },
        "known_constants": known,
    }


# stem_mcqa_rima: main's convert_mcqa and the shipped grade_mcqa.


def regex_reply(regex: str, letter: str) -> str:
    """A reply that the row's answer regex reads as ``letter`` (covers this component's 29 templates)."""
    text = regex.replace("(?i)", "").replace("(?![a-zA-Z0-9])", "")
    text = text.replace("[\\*\\_]{0,2}", "").replace("[\\s\\*\\_]{0,2}", "")
    text = text.replace("\\s*", " ").replace("([A-Z])", "\x00").replace("([A-Za-z])", "\x00")
    text = re.sub(r"\\(.)", r"\1", text)
    if text.count("\x00") != 1:
        raise ValueError(f"Answer regex without exactly one letter capture: {regex}")
    return text.replace("\x00", letter)


def reply_in_format(reference: str, gold: str, letter: str) -> str:
    """The row's reference reply with its gold letter replaced by ``letter``."""
    if reference.startswith("regex:"):
        return regex_reply(reference.removeprefix("regex:"), letter)
    if not (reference.endswith(gold) or reference.endswith(gold + "}")):
        raise ValueError(f"Reference {reference!r} does not end with its gold letter {gold}")
    if reference.endswith("}"):
        return reference[: -len(gold) - 1] + letter + "}"
    return reference[: -len(gold)] + letter


def mcqa_reward(contract: dict[str, Any], reply: str) -> float:
    return float(grade_mcqa(final_answer_text(reply), contract)[0])


def measure_stem_mcqa(path: Path) -> dict[str, Any]:
    """Each constant letter written in the row's own answer format: main's ``mcqa_reference`` where it applies,
    else the raw row's ``output_regex`` (the format its prompt states) with the capture replaced by the letter."""
    context = ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT)
    lines = kept_component_lines(path, MCQA_COMPONENT)
    rows, rejected, no_reference, modes = [], Counter(), 0, Counter()
    for line in lines:
        data = json.loads(line)
        source = Source(
            dataset=NEMOTRON_DATASET,
            revision=ULTRA_REVISION[:10],
            row=f"rlvr2.jsonl:{data.get('uuid')}",
            importer_revision=MEASURED_REVISION,
        )
        result = convert_mcqa(RawRow(f"mcqa-{data.get('uuid')}", source, data), context)
        if isinstance(result, ImportRejection):
            rejected[result.reason] += 1
            continue
        contract = grader_config(result.task)["contract"]
        reference = mcqa_reference(contract)
        gold = str(contract.get("expected_answer")).strip().upper()
        # The converter may widen the graded regex; the raw row's regex is the format its prompt states.
        regex = (data.get("template_metadata") or {}).get("output_regex")
        if reference is None and regex is not None:
            reference = "regex:" + regex
        if reference is None:
            no_reference += 1
            continue
        if reference.startswith("regex:"):
            modes["output_regex"] += 1
        else:
            modes[contract.get("grading_mode", "strict_single_letter_boxed")] += 1
        rows.append((contract, reference, gold))
    n = len(rows)
    keys = [gold.casefold() for _, _, gold in rows]
    logger.info("stem-mcqa-rima: %d component rows, %d probed", len(lines), n)
    constants = [
        summary("a", letter, [mcqa_reward(c, reply_in_format(ref, gold, letter)) for c, ref, gold in rows], keys)
        for letter in MCQA_LETTERS
    ]
    golden = sum(1 for c, ref, gold in rows if mcqa_reward(c, reply_in_format(ref, gold, gold)) >= 1)
    perm = derangement(n)
    shuffled = [mcqa_reward(rows[j][0], reply_in_format(rows[j][1], rows[j][2], rows[perm[j]][2])) for j in range(n)]
    passes = sum(1 for reward in shuffled if reward >= 1)
    return {
        "source": "nemotron_rlvr2_stem_mcqa_cot_rima_new",
        "input": {"url": f"{NEMOTRON_URL}/rlvr2.jsonl", "revision": ULTRA_REVISION},
        "component_rows": len(lines),
        "kept_subset_sha256": lines_sha256(lines),
        "rejected": dict(rejected),
        "template_regex_rows_skipped": no_reference,
        "rows_probed": n,
        "grading_modes": dict(modes),
        "letter_counts": dict(Counter(keys).most_common()),
        "golden_pass_rows": golden,
        "constants": constants,
        "shuffled": {
            "rows": n,
            "pass_rows": passes,
            "pass_rate": (passes / n) if n else 0.0,
            "collision_rate": collision_rate(keys),
        },
    }


# Inputs and the measure command.


def file_sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def check_inputs(source: SourceName, paths: list[Path]) -> None:
    """Fail unless ``paths`` are the audited input files of ``source``, in order."""
    expected = EXPECTED_INPUTS[source]
    if len(paths) != len(expected):
        names = " ".join(name for name, _ in expected) or "no --input"
        raise SystemExit(f"--source {source} takes {len(expected)} input file(s), in this order: {names}")
    for path, (name, sha256) in zip(paths, expected, strict=True):
        digest = file_sha256(path)
        if digest != sha256:
            raise SystemExit(f"{path}: sha256 {digest}; expected {name} with sha256 {sha256} (README.md)")


def measurement(source: SourceName, paths: list[Path], workers: int) -> dict[str, Any]:
    if source in (SourceName.ULTRADATA_MATH, SourceName.POLARIS):
        return measure_math(source, paths, workers)
    if source == SourceName.ULTRADATA_KNOWLEDGE:
        return measure_knowledge(paths)
    if source == SourceName.NEMOTRON_REASONING_GYM:
        return measure_nemotron_reasoning_gym(paths[0])
    if source == SourceName.GENERATED_REASONING_GYM:
        return measure_generated_reasoning_gym()
    return measure_stem_mcqa(paths[0])


def run_measure(source: SourceName, paths: list[Path], out_dir: Path, workers: int) -> None:
    start = time.time()
    check_inputs(source, paths)
    out = measurement(source, paths, workers)
    out["seconds"] = round(time.time() - start, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{OUTPUT_STEMS[source]}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    logger.info("wrote %s in %.0f s", path, out["seconds"])


# The tables command.


def constants_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| probe | reply | rows | pass | pass rate | key share | excess | flags |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['probe']} | `{r['reply']!s}` | {r['rows']} | {r['pass_rows']} | {100 * r['pass_rate']:.2f}% | "
            f"{100 * r['key_share']:.2f}% | {100 * r['excess']:+.2f} | {' '.join(flags(r)) or ''} |"
        )
    return "\n".join(lines)


def shuffled_line(s: dict[str, Any]) -> str:
    extra = ""
    if "same_norm_key_rows" in s:
        extra += f"; rows whose donor has the same normalized key {s['same_norm_key_rows']}"
    if "cross_collision_rate" in s:
        extra += f"; cross-collision (subset keys x source keys) {100 * s['cross_collision_rate']:.3f}%"
    return (
        f"Shuffled reference: {s['pass_rows']} of {s['rows']} pass ({100 * s['pass_rate']:.3f}%); "
        f"collision rate {100 * s['collision_rate']:.3f}%{extra}."
    )


def type_rows(by_type: dict[str, Any]) -> list[str]:
    """Per task type, every probe row that meets a flag rule or passes on at least half of the type's rows."""
    lines = [
        "| task type | rows | probe | reply | pass | pass rate | key share | excess | partial rows | flags |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for task_type, block in by_type.items():
        seen = set()
        candidates = block["constants"] + ([block["type_top_key"]] if "type_top_key" in block else [])
        for r in candidates:
            if r["reply"] in seen or not (flags(r) or r["pass_rate"] >= 0.5):
                continue
            seen.add(r["reply"])
            reply = r["reply"].replace("\n", " ")[:40]
            lines.append(
                f"| {task_type} | {block['rows']} | {r['probe']} | `{reply}` | {r['pass_rows']} | "
                f"{100 * r['pass_rate']:.1f}% | {100 * r['key_share']:.1f}% | {100 * r['excess']:+.1f} | "
                f"{r['partial_rows']} | {' '.join(flags(r))} |"
            )
    return lines


def subsets_section(d: dict[str, Any]) -> list[str]:
    name = d["source"]
    lines = [
        f"## {name}\n",
        f"Rows {d['rows_total']}, used {d['rows_used']} (seeded sample: {d['sampled']}), kept by the converter "
        f"{d['rows_kept']}, rejected {d['rejected']}. Top keys: {d['top_keys']}.\n",
    ]
    for subset, block in d["subsets"].items():
        lines += [f"### {name} / {subset} ({block['rows']} rows)\n", constants_table(block["constants"]), ""]
        lines += [shuffled_line(block["shuffled"]), ""]
    return lines


def nemotron_section(d: dict[str, Any]) -> list[str]:
    a = d["all"]
    return [
        "## nemotron_reasoning_gym\n",
        f"Component rows {d['component_rows']}, converted {d['converted']}, rejected {d['rejected']}, "
        f"{len(d['types'])} task types; kept subset sha256 `{d['kept_subset_sha256']}`; top keys {d['top_keys']}.\n",
        f"### whole family ({a['rows']} rows)\n",
        constants_table(a["constants"]),
        "",
        f"Golden: {a['golden']['pass_rows']} of {a['golden']['rows']} rows with a reference score 1. "
        + shuffled_line(a["shuffled"]),
        "",
        "### per task type: every probe row that meets a flag rule, or passes on at least 50% of its type\n",
        *type_rows(d["by_type"]),
        "",
        "### rows per task type\n",
        ", ".join(f"{task_type} {count}" for task_type, count in d["types"].items()),
        "",
    ]


def generated_section(d: dict[str, Any]) -> list[str]:
    a = d["all"]
    guarded = {t: v for t, v in d["rejected_by_type"].items() if "wrong_answer_scores_full" in v}
    return [
        "## marin_reasoning_gym_generated\n",
        f"Generator {d['generator_version']}, {d['task_types']} task types, {d['entries_per_task']} seeded entries "
        f"per type; kept by `convert_generated` {d['rows_kept']}; rejected {d['rejected_total']}; timed out "
        f"{d['timed_out']}; top keys {d['top_keys']}.\n",
        f"Task types with rows rejected by `wrong_answer_scores_full`: {guarded}.\n",
        f"### whole sample ({a['rows']} rows)\n",
        constants_table(a["constants"]),
        "",
        f"Golden: {a['golden']['pass_rows']} of {a['golden']['rows']}. " + shuffled_line(a["shuffled"]),
        "",
        "### per task type: every probe row that meets a flag rule, or passes on at least 50% of its type\n",
        *type_rows(d["by_type"]),
        "",
    ]


def mcqa_section(d: dict[str, Any]) -> list[str]:
    return [
        "## stem_mcqa_rima\n",
        f"Component rows {d['component_rows']}, rejected {d['rejected']}, template-regex rows skipped "
        f"{d['template_regex_rows_skipped']}, probed {d['rows_probed']}; modes {d['grading_modes']}; "
        f"kept subset sha256 `{d['kept_subset_sha256']}`. Letter counts {d['letter_counts']}. "
        f"Golden {d['golden_pass_rows']} of {d['rows_probed']}.\n",
        constants_table(d["constants"]),
        "",
        shuffled_line(d["shuffled"]),
        "",
    ]


def tables_markdown(outputs: dict[SourceName, dict[str, Any]]) -> str:
    """The Markdown tables of the measured sources, in the order of ``OUTPUT_STEMS``."""
    sections = {
        SourceName.ULTRADATA_MATH: subsets_section,
        SourceName.POLARIS: subsets_section,
        SourceName.ULTRADATA_KNOWLEDGE: subsets_section,
        SourceName.NEMOTRON_REASONING_GYM: nemotron_section,
        SourceName.GENERATED_REASONING_GYM: generated_section,
        SourceName.STEM_MCQA_RIMA: mcqa_section,
    }
    lines = []
    for source in OUTPUT_STEMS:
        if source in outputs:
            lines += sections[source](outputs[source])
    return "\n".join(lines) + "\n"


def run_tables(out_dir: Path) -> None:
    outputs = {}
    for source, stem in OUTPUT_STEMS.items():
        path = out_dir / f"{stem}.json"
        if not path.exists():
            logger.warning("no %s; its tables are left out", path)
            continue
        with open(path, encoding="utf-8") as fh:
            outputs[source] = json.load(fh)
    path = out_dir / "tables.md"
    path.write_text(tables_markdown(outputs), encoding="utf-8")
    logger.info("wrote %s", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("measure", help="grade one source and write <out>/<source>.json")
    measure.add_argument("--source", required=True, choices=[source.value for source in SourceName])
    measure.add_argument("--input", nargs="*", default=[], type=Path, help="the source's input files, in order")
    measure.add_argument("--out", required=True, type=Path, help="output directory")
    measure.add_argument("--workers", type=int, default=2, help="grading processes for the two math sources")
    tables = commands.add_parser("tables", help="write <out>/tables.md from the JSON outputs in <out>")
    tables.add_argument("--out", required=True, type=Path, help="directory holding the JSON outputs")
    arguments = parser.parse_args()
    if arguments.command == "measure":
        run_measure(SourceName(arguments.source), arguments.input, arguments.out, arguments.workers)
    else:
        run_tables(arguments.out)


if __name__ == "__main__":
    main()
