r"""Compare Polaris-53K's answer keys with UltraData-RL-2609 Math's keys on the problems the two sources share.

A shared row is a Polaris row whose `problem` equals an UltraData-RL Math `query` once the query's fixed answer
instruction is removed, with whitespace collapsed on both sides. Each key is graded as a boxed reply against the
other as reference, with the checkout's `math_answer_task` (Boxed format) and `grade_task`. A Polaris row agrees
when UltraData-RL's key, as the reply, scores 1 against Polaris's key for at least one of its UltraData-RL matches.

For every row that disagrees, `disagreements.csv` gets the source row, the contracts-v7 task id, Polaris's shipped
difficulty, both keys, the UltraData-RL uuids, whether a public drop list holds the row and, given Mochi's public
rollout attempts, the run evidence. `summary.md` gets every count. The script also checks that the rows of
`outputs/sample_30.csv`, next to this script, are the seeded sample of the disagreeing rows, and counts their verdicts.

Run it from the root of a Marin checkout at e1110e2393; README.md has the inputs and the full command:

    uv run --no-sync python /path/to/compare_keys.py --polaris polaris-data-53K.jsonl \
        --ultradata Math_part-1-of-4.jsonl Math_part-2-of-4.jsonl Math_part-3-of-4.jsonl Math_part-4-of-4.jsonl \
        --out outputs
"""

import argparse
import ast
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from taskcompendium.convert.answers import BOXED_ANSWER_FORMAT, math_answer_task
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import ConversationTrace, GradingAttempt, Source, TextMessage
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.task_grading import grade_task

import experiments

CHECKOUT_ROOT = Path(experiments.__file__).resolve().parent.parent
"""Root of the Marin checkout whose code this interpreter imports."""
MAIN_DROPS = CHECKOUT_ROOT / "experiments/post_training/task_curation/scripts/big_mochi_polaris_drops.py"
"""Main's reviewed Polaris drops (`POLARIS_DROPS`)."""

POLARIS_SHA256 = "116d5a2b54fab25dc0fc1850ada2c8c8c4f2f1611a7f8835f86a1ccc46337fbf"
"""`polaris-data-53K.jsonl` of POLARIS-Project/Polaris-Dataset-53K at revision 296f8e34132e."""
ULTRADATA_SHA256 = (
    "7253d74d827b0c357fef12646a4c247b6894e95adafd56cdae67b713d4220150",
    "33a2aaca39443504dff81e234421308ebbb3135627a1dfa5501e3487f4b69f7f",
    "778ecc93e229f2a1c3197561c977e87f86afe630383bf1b3779adf05c07e5d70",
    "1838dd71bf537ff8a5d0ed87aa11b43d4ef07220a21b5a759a0d74b57f0e289e",
)
"""`data/Math/Math_part-{1,2,3,4}-of-4.jsonl` of openbmb/UltraData-RL-2609 at revision e6ecfa733708, in order."""
MAIN_DROPS_SHA256 = "cd6f4dff19789f360bf89aebf2e86ece6f02c7135613844f5179961870466604"
"""Main's `big_mochi_polaris_drops.py` at e1110e2393."""
DROPS_13543_SHA256 = "01d82597504ebab6a3d76fa294eecce06f9c61e9984e601f70f19b78a76e1ee6"
"""`big_mochi_polaris_drops.py` at 84e211abd3, the head of the closed pull request #13543."""
CONVERTER_12979_SHA256 = "184fcaba6253343a56e32e10f4d3defa058791ee4a8e1b85b39a0cf062f9335c"
"""`experiments/post_training/task_curation/datasets/polaris/tasks.py` at 92557840b2, from pull request #12979."""
ATTEMPT_SHARD_SHA256 = (
    "8d007b9a3b79bf90781d2b2b2833d19b80f7214accf3699ff4add0a3e288c8d0",
    "b12d7bc197085bf595b2fcbc94a505abc7525bdf761b9589042d01bdc716182d",
    "7da526246abe382e36d08529fca92aa2e66ed1145fd106e95001c4267436e83e",
    "a57c9dd8c8f45b3fefa04f5549f2d9328a2bb9db0cdd2da079993a47dc572c91",
    "9ff3210e3cf55c9d3747e530c6e51123de9dfde311f9acc3598edce7c0c7cac1",
    "5210ab5377f8f7e2657c8384ed6b11334c307e5039c91fee8f5ffdc9e1a603f6",
    "9b8c19696be98caba111775dd84c08f187f9cfd89b6fb9dc70d59961e1b05b31",
    "4a8bc641dcc166f25789f5137f23b7d7157da2dd3b64ff2abe4d8f8ddb58905f",
    "d9f3dc5a726d5d186e2c12277e8445bd15da54944b3746d9f425f6d999453cde",
    "838a68ec7cf37810d89e6c0a993ac2cde1df0a0babb40b07f662ed3a0f67af6b",
    "63a59735a1797c04c06ac87657ef5428483b06816a8bde9247aad3e91b099a44",
    "77e9bed90aa3b502ed69f4d0c4351a8562f1f14c06ed28f58b557d0d4cece507",
    "65bc99de900e24ceb53d9d7a62bfdce36b1eec2dc02855d688f0e4c944c2e299",
    "b8a49dfed136bae26650f90aac977147b86c7918816cdb0b3bd1c1d7fe07bbc9",
    "1c7deb13f4fe7108f47c59cf581425398f95439402e37bd826836f7c1ef89af9",
    "ac1397b2f55356d43f512f2121258e25cc43696d48baee94615d1b8e669e9802",
    "44a32723f9cee51577f0565a27753b7fcfe6378b9c03100c2277f31811ac6a04",
    "c06c6801f3f42be8e3ea798de1981ec18bc02ca90d276e0b8795758fcfc9748a",
    "6ee3f1f3d0ae8e64725097eee676e49e8a085312fbfeeff543f39d33221014a5",
    "0aa7409cc1c9499a003d87e551ebe88787714be8be7c2e9450388730ccc91f79",
    "daaa0a98eeb7fbd1b6a712e60f2c94c8579a5342f19e21fb12f86d0db1b93f6e",
    "0e00f0cde82bf80520f5d361c43ff81eaa0545cafe3d74a4b481b05458fc4949",
    "50844a919ff563f7435620f2b6c24808e77e9ff427d7efe1d38869558f98d1c2",
    "66e81c928c5c1cd40a521f7d3eddb2de29dcac72fee0b61d121f4e54399f1359",
    "27ec9d77f351a43fc4f228b6e69fda6e9495cf170011d7c1963d239c6bcff5ea",
    "7cfd87535c8bfce97704f69eff3a0db623d3bfb61b6bf523c524aa2bf302cf74",
    "d58f9de6c42003a22e7b5bf185d0cc92e7320fc53ff4067c377b8cad57f6c40c",
    "0eb2c2a8d82e89b0d83fabcd04cbfd06fb1b82565275e77fc81b770118f25555",
    "1f2f183b1cc77412d729275c1740ad756f06f65b6ae6f43792b018e354792c2f",
    "79e33199b06da8bff1cb6f6c6f654980c84144307c211771672a7b2ce3561ddb",
    "6d1e2a036b92e4ae76066cc76972b6e1ecf0e4d473be5e95c7400591b27c1c0a",
    "2ef35a13467dc8dd3964cd5b47930ede2ff2156927f737312d7b5ce3d9abb5fa",
    "196cbf81ee4287fcd90f96418bd71bc29a206bf55ea18a8d00853c5ebdec36bb",
    "ca0521cb1d1c4aefdd9c05063fd21130a032de424e82f86468939b74fe818a59",
    "ced2ac90acb3bd8739f5623cd5c0e2793a2eaa94e0c5e0a0bf95a64adb6ada01",
    "d0e1889c69ca2688e80532e9afed3a8f7f98e5be642c1e53defd5bf0b2498260",
    "31b3950a23b0a75bce509fd2ba89219d4869ce7249354737b57b94b4be6ddb9a",
    "e52030417c287375a6b2f7a4112405a657dbeafbac467e0ac1cdbec03e34d7ac",
    "5079dc8aec542c3c46cbfbf0d4127a6a2797a4fc5d9420b97d60bae02ce14173",
    "cd5c48daec2a1f8285e03c7af7e8d40c977cc66ced5a1decb958d58438c95975",
    "b04067c708b083f6c27c382da4592ec6d23b48f2b11ef406707eea2f79a54168",
    "e25b5b80cfd81c4267385862a026077572c28a10f895141428fae8c977204426",
)
"""The 42 `rollout_attempts` shards of open-athena/mochi-rl-105-loop-judge-rollouts-redacted at revision 2a7d690c8284,
in the order of their Hub paths (README.md lists the paths)."""

ULTRADATA_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
"""The answer instruction that ends every UltraData-RL Math `query` (checked on every row)."""
POLARIS_DATASET = "POLARIS-Project/Polaris-Dataset-53K"
POLARIS_REVISION = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
POLARIS_FILE = "polaris-data-53K.jsonl"
ROW_PREFIX = f"{POLARIS_FILE}:"
"""How task provenance and the drop lists name a Polaris row: the file name and the 0-based line number."""
TASK_ID_PREFIX = "polaris-53k-"
"""Prefix of a Polaris task id in the contracts-v7 release, the drop lists and the rollouts."""
CONTRACTS_V7_IMPORTER = "2026.12.04.1"
"""Importer revision of the contracts-v7 release, whose task ids the drop lists use."""
RUN_IMPORTERS = ("2026.12.02.1", "2026.12.04.1")
"""Importer revisions of the Polaris tasks in the public rollouts."""
DROP_CLASSES = frozenset({"PolarisDrop", "ReviewedDrop"})
"""Entry classes of main's drop module (`PolarisDrop`) and of #13543's (`ReviewedDrop`)."""
CONVERTER_SETS = frozenset({"WRONG_REFERENCE_ROWS", "MULTIPART_PROMPT_ROWS"})
"""The exclusion sets of #12979's Polaris converter."""
LIST_LABELS = {
    "in_main_drops": "main's `POLARIS_DROPS` (`big_mochi_polaris_drops.py` at e1110e2393)",
    "in_13543_drops": "the drops of #13543 (84e211abd3)",
    "in_12979_sets": "the exclusion sets of #12979's converter (92557840b2)",
}
"""Output column and description of each public list."""
SAMPLE_SEED = 1225
SAMPLE_SIZE = 30
SAMPLE_FILE = Path(__file__).resolve().parent / "outputs" / "sample_30.csv"
"""The 30 disagreeing rows drawn with `SAMPLE_SEED`, each with its verdict after a blind solve (README.md)."""
GRADING_SOURCE = Source(dataset="compare-keys", revision="none", row="compare-keys:0", importer_revision="none")
"""Provenance for the tasks built to grade one key against another; grading does not read it."""
KEY_SEPARATOR = " || "
"""Joins the distinct keys of a row that matches more than one UltraData-RL row, and lists of run answers."""


@dataclass(frozen=True)
class Pair:
    polaris_row: int
    ultradata_uuid: str
    polaris_key: str
    ultradata_key: str


@dataclass(frozen=True)
class Grade:
    status: str
    reward: float | None


@dataclass(frozen=True)
class SharedRow:
    """A Polaris row whose key `math_answer_task` accepts, with its matches and both directions of grading."""

    row: int
    polaris_key: str
    ultradata_keys: tuple[str, ...]
    ultradata_uuids: tuple[str, ...]
    agree: bool
    reverse_agree: bool


@dataclass(frozen=True)
class Attempt:
    task_id: str
    score: float
    extracted: str | None
    key: str | None


@dataclass(frozen=True)
class RunEvidence:
    attempts: int
    solved: int
    modal_answer: str
    modal_count: int
    keys: tuple[str, ...]
    rewarded_answers: tuple[str, ...]


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def checked(path: Path, sha256: str) -> Path:
    """Return `path` if its sha256 is the expected one; stop otherwise."""
    digest = file_sha256(path)
    if digest != sha256:
        raise SystemExit(f"{path}: sha256 {digest}, expected {sha256} (README.md lists the inputs)")
    return path


def checked_shards(folder: Path) -> list[Path]:
    """The attempt shards under `folder` in table order; stop unless its parquet files are exactly those shards."""
    found = {file_sha256(path): path for path in sorted(folder.rglob("*.parquet"))}
    if len(found) != len(list(folder.rglob("*.parquet"))) or set(found) != set(ATTEMPT_SHARD_SHA256):
        raise SystemExit(f"{folder}: expected exactly the {len(ATTEMPT_SHARD_SHA256)} attempt shards of README.md")
    return [found[digest] for digest in ATTEMPT_SHARD_SHA256]


def normalize(text: str) -> str:
    return " ".join(text.split())


def task_id(row: int, importer_revision: str) -> str:
    """The task id a Polaris importer gives a source row, as taskcompendium's `row_task_id` computes it."""
    source = Source(
        dataset=POLARIS_DATASET, revision=POLARIS_REVISION, row=f"{ROW_PREFIX}{row}", importer_revision=importer_revision
    )
    return f"{TASK_ID_PREFIX}{canonical_sha256(source.model_dump())}"


def shared_pairs(polaris: list[dict], ultradata: list[dict]) -> list[Pair]:
    """Every (Polaris row, UltraData-RL row) pair with the same problem text, in Polaris then UltraData-RL order."""
    if not all(record["query"].endswith(ULTRADATA_SUFFIX) for record in ultradata):
        raise ValueError("an UltraData-RL Math query does not end with the expected answer instruction")
    by_text: dict[str, list[dict]] = defaultdict(list)
    for record in ultradata:
        by_text[normalize(record["query"].removesuffix(ULTRADATA_SUFFIX))].append(record)
    return [
        Pair(row, match["uuid"], record["answer"], match["ground_truth"])
        for row, record in enumerate(polaris)
        for match in by_text.get(normalize(record["problem"]), [])
    ]


def reward(reference: str, reply: str) -> Grade:
    """Grade `\\boxed{reply}` against `reference` the way a Polaris math task is graded."""
    task = math_answer_task(
        RawRow("compare-keys", GRADING_SOURCE, {}),
        prompt="Question.",
        answer=reference,
        answer_format=BOXED_ANSWER_FORMAT,
    )
    if isinstance(task, ImportRejection):
        return Grade(f"rejected:{task.reason}", None)
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=f"\\boxed{{{reply}}}")))
    )
    result = grade_task(task, attempt)
    if result.status != Outcome.GRADED or result.reward is None:
        return Grade(str(result.status), None)
    return Grade("graded", float(result.reward))


def both_directions(keys: tuple[str, str]) -> tuple[Grade, Grade]:
    """UltraData-RL's key against Polaris's (forward), then Polaris's key against UltraData-RL's (reverse)."""
    polaris_key, ultradata_key = keys
    return reward(polaris_key, ultradata_key), reward(ultradata_key, polaris_key)


def shared_rows(pairs: list[Pair], grades: dict[tuple[str, str], tuple[Grade, Grade]]) -> list[SharedRow]:
    """One entry per Polaris row with at least one pair whose forward grade is graded, in source-row order."""
    by_row: dict[int, list[Pair]] = defaultdict(list)
    for pair in pairs:
        if grades[pair.polaris_key, pair.ultradata_key][0].status == "graded":
            by_row[pair.polaris_row].append(pair)
    rows = []
    for row, matches in sorted(by_row.items()):
        forward, reverse = zip(*(grades[pair.polaris_key, pair.ultradata_key] for pair in matches), strict=True)
        rows.append(
            SharedRow(
                row=row,
                polaris_key=matches[0].polaris_key,
                ultradata_keys=tuple(dict.fromkeys(pair.ultradata_key for pair in matches)),
                ultradata_uuids=tuple(pair.ultradata_uuid for pair in matches),
                agree=any(grade.reward == 1 for grade in forward),
                reverse_agree=any(grade.reward == 1 for grade in reverse),
            )
        )
    return rows


def drop_list_rows(path: Path) -> set[int]:
    """Source rows of the Polaris entries of a drop-list module, read from its `PolarisDrop(...)` or
    `ReviewedDrop(...)` calls; each entry's task id must be the contracts-v7 id of its row."""
    rows = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in DROP_CLASSES):
            continue
        entry_id, source_row = node.args[:2]
        if not (isinstance(source_row, ast.Constant) and str(source_row.value).startswith(ROW_PREFIX)):
            continue  # an entry of another source
        row = int(source_row.value.removeprefix(ROW_PREFIX))
        if ast.literal_eval(entry_id) != task_id(row, CONTRACTS_V7_IMPORTER):
            raise ValueError(f"{path.name}: the entry for row {row} does not carry the contracts-v7 task id")
        rows.add(row)
    return rows


def converter_set_rows(path: Path) -> set[int]:
    """Source rows of the exclusion sets of #12979's converter, whose members read `f"{SOURCE_FILENAME}:N"`."""
    assignments = {
        node.targets[0].id: node.value
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    assert ast.literal_eval(assignments["SOURCE_FILENAME"]) == POLARIS_FILE
    rows = set()
    for name in CONVERTER_SETS:
        call = assignments[name]  # frozenset({...})
        assert isinstance(call, ast.Call) and isinstance(call.args[0], ast.Set), ast.dump(call)
        for member in call.args[0].elts:
            assert isinstance(member, ast.JoinedStr), ast.dump(member)
            filename, suffix = member.values
            assert isinstance(filename, ast.FormattedValue) and isinstance(filename.value, ast.Name)
            assert filename.value.id == "SOURCE_FILENAME" and isinstance(suffix, ast.Constant), ast.dump(member)
            rows.add(int(suffix.value.removeprefix(":")))
    return rows


def task_grade(grades: list[dict] | None) -> dict | None:
    """The last `task_grading` grade with status `graded`, or None."""
    graded = [grade for grade in grades or [] if grade["source"] == "task_grading" and grade["status"] == "graded"]
    return graded[-1] if graded else None


def recorded_key(value: str | list[str] | None) -> str | None:
    """The key a grade detail records; some Polaris grades store it as a one-element list."""
    if isinstance(value, list):
        (value,) = value
    return value


def graded_attempts(shards: list[Path]) -> list[Attempt]:
    """Every graded Polaris train attempt of the shards, with the score and detail of its last graded task grade."""
    attempts = []
    for path in shards:
        table = pq.read_table(path, columns=["task_id", "phase", "outcome", "grades"])
        table = table.filter(pc.starts_with(table.column("task_id"), TASK_ID_PREFIX))
        for row in table.to_pylist():
            grade = task_grade(row["grades"])
            if row["phase"] != "train" or row["outcome"]["status"] != "graded" or grade is None:
                continue
            detail = json.loads(grade["detail_json"]) if grade["detail_json"] else {}
            key = recorded_key(detail.get("expected"))
            attempts.append(Attempt(row["task_id"], grade["score"], detail.get("extracted"), key))
    return attempts


def run_evidence(attempts: list[Attempt], rows: list[int]) -> dict[int, RunEvidence]:
    """Per source row seen in the runs: attempts, solves, the most common extracted answer and the recorded keys.

    An attempt with no extracted answer counts as the answer `None`; a tie goes to the answer seen first.
    """
    row_of = {task_id(row, importer): row for row in rows for importer in RUN_IMPORTERS}
    by_row: dict[int, list[Attempt]] = defaultdict(list)
    for attempt in attempts:
        if attempt.task_id in row_of:
            by_row[row_of[attempt.task_id]].append(attempt)
    evidence = {}
    for row, group in by_row.items():
        [(modal_answer, modal_count)] = Counter(str(attempt.extracted) for attempt in group).most_common(1)
        evidence[row] = RunEvidence(
            attempts=len(group),
            solved=sum(attempt.score == 1 for attempt in group),
            modal_answer=modal_answer,
            modal_count=modal_count,
            keys=tuple(dict.fromkeys(str(attempt.key) for attempt in group)),
            rewarded_answers=tuple(dict.fromkeys(str(attempt.extracted) for attempt in group if attempt.score == 1)),
        )
    return evidence


def modal_scores(rows: list[SharedRow], evidence: dict[int, RunEvidence]) -> dict[int, bool]:
    """Per disagreeing row seen in the runs: whether its most common answer scores 1 against an UltraData-RL key."""
    return {
        row.row: any(reward(key, evidence[row.row].modal_answer).reward == 1 for key in row.ultradata_keys)
        for row in rows
        if not row.agree and row.row in evidence
    }


def sample_verdicts(rows: list[SharedRow]) -> dict[int, dict[str, str]]:
    """The records of `SAMPLE_FILE` by source row, after checking that they are the seeded draw of the disagreeing
    rows and carry the computed keys."""
    disagreeing = {row.row: row for row in rows if not row.agree}
    drawn = sorted(random.Random(SAMPLE_SEED).sample(sorted(disagreeing), SAMPLE_SIZE))
    with SAMPLE_FILE.open(newline="") as fh:
        sample = {int(record["source_row"]): record for record in csv.DictReader(fh)}
    if sorted(sample) != drawn:
        raise ValueError(f"{SAMPLE_FILE.name} does not hold the rows drawn with seed {SAMPLE_SEED}: {drawn}")
    for source_row, record in sample.items():
        row = disagreeing[source_row]
        if (record["polaris_key"], record["ultradata_key"]) != (row.polaris_key, KEY_SEPARATOR.join(row.ultradata_keys)):
            raise ValueError(f"{SAMPLE_FILE.name}: the keys of row {source_row} differ from the computed keys")
    return sample


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summary(
    pairs: list[Pair],
    grades: dict[tuple[str, str], tuple[Grade, Grade]],
    rows: list[SharedRow],
    lists: dict[str, set[int]],
    sample: dict[int, dict[str, str]],
    attempts: list[Attempt] | None,
    evidence: dict[int, RunEvidence] | None,
    modal: dict[int, bool],
) -> str:
    """The counts, as Markdown."""
    polaris_rows = sorted({pair.polaris_row for pair in pairs})
    rejected = sorted(set(polaris_rows) - {row.row for row in rows})
    disagreeing = [row for row in rows if not row.agree]
    forward_statuses = Counter(grades[pair.polaris_key, pair.ultradata_key][0].status for pair in pairs)
    lines = [
        "# Polaris and UltraData-RL Math keys on shared problems (written by compare_keys.py)",
        "",
        "## Shared rows",
        "",
        f"- Pairs of a Polaris row and an UltraData-RL Math row with the same problem: {len(pairs):,}",
        f"- Polaris rows with at least one match: {len(polaris_rows):,}",
        f"- Of these, rows whose Polaris key `math_answer_task` rejects: {len(rejected)} (source rows {rejected})",
        f"- Rows graded: {len(rows):,}",
        f"- Forward grading status of the pairs: {dict(forward_statuses)}",
        "",
        "## Agreement",
        "",
        "- Rows where UltraData-RL's key, as the reply, scores 1 against Polaris's key for at least one match: "
        f"{len(rows) - len(disagreeing):,}",
        f"- Rows that disagree: {len(disagreeing)} of {len(rows):,} ({len(disagreeing) / len(rows):.1%})",
        "- Rows where Polaris's key, as the reply, scores 1 against none of the UltraData-RL keys (reverse direction): "
        f"{sum(not row.reverse_agree for row in rows)}",
        f"- Rows that disagree in both directions: {sum(not row.agree and not row.reverse_agree for row in rows)}",
        "",
        "## Public lists, on the disagreeing rows",
        "",
    ]
    on_any = set()
    for column, label in LIST_LABELS.items():
        if column not in lists:
            lines.append(f"- In {label}: not checked (input not given)")
            continue
        hits = sorted(row.row for row in disagreeing if row.row in lists[column])
        on_any |= set(hits)
        lines.append(f"- In {label}: {len(hits)} (source rows {hits})")
    if {"in_main_drops", "in_13543_drops"} <= set(lists):
        more = [row.row for row in disagreeing if row.row in lists["in_13543_drops"] - lists["in_main_drops"]]
        lines.append(f"- In #13543's drops and not in main's: {len(more)}")
    lines.append(f"- On at least one list checked: {len(on_any)}; on none: {len(disagreeing) - len(on_any)}")

    verdicts = Counter(record["verdict"] for record in sample.values())
    other_version = sorted(row for row, record in sample.items() if record["polaris_key_other_version"] == "True")
    lines += [
        "",
        f"## The {SAMPLE_SIZE} sampled rows",
        "",
        f"- `random.Random({SAMPLE_SEED}).sample(rows, {SAMPLE_SIZE})` over the {len(disagreeing)} disagreeing source "
        f"rows, sorted, gives the rows of `{SAMPLE_FILE.name}`, and its keys equal the computed keys.",
        f"- Verdicts: {dict(verdicts.most_common())}",
        f"- Polaris keys that answer another version of the problem than its text: {len(other_version)} "
        f"(source rows {other_version})",
        "",
        "## Mochi's public rollouts",
        "",
    ]
    if attempts is None or evidence is None:
        lines.append("- Not checked (`--attempts` not given)")
        return "\n".join(lines) + "\n"

    rate = {row: run.solved / run.attempts for row, run in evidence.items()}
    agree_rates = [rate[row.row] for row in rows if row.agree and row.row in rate]
    seen = [row for row in disagreeing if row.row in rate]
    rewarded = [row for row in seen if evidence[row.row].solved]
    lines += [
        f"- Graded Polaris train attempts in the {len(ATTEMPT_SHARD_SHA256)} shards: {len(attempts):,}; on graded "
        f"shared rows: {sum(run.attempts for run in evidence.values()):,}",
        f"- Shared rows seen in the runs: {len(rate)}. Mean pass rate where the keys agree: {mean(agree_rates):.3f} "
        f"({len(agree_rates)} rows); where they disagree: {mean([rate[row.row] for row in seen]):.3f} "
        f"({len(seen)} rows)",
        f"- Disagreeing rows seen: {len(seen)}; never solved: {len(seen) - len(rewarded)}; most common answer scores 1 "
        f"against UltraData-RL's key: {sum(modal.values())}",
        f"- Disagreeing rows with rewarded attempts: {len(rewarded)}, "
        f"{sum(evidence[row.row].solved for row in rewarded)} rewarded attempts in all",
        "",
        "| Source row | Polaris key | UltraData-RL key | Attempts | Solved | Most common answer (count) | "
        "Scores 1 against UltraData-RL's key | Key recorded in the runs | Rewarded answers |",
        "|---:|---|---|---:|---:|---|---|---|---|",
    ]
    for row in seen:
        run = evidence[row.row]
        cells = [
            str(row.row),
            f"`{row.polaris_key}`",
            f"`{KEY_SEPARATOR.join(row.ultradata_keys)}`",
            str(run.attempts),
            str(run.solved),
            f"`{run.modal_answer}` ({run.modal_count})",
            str(modal[row.row]),
            ", ".join(f"`{key}`" for key in run.keys),
            ", ".join(f"`{answer}`" for answer in run.rewarded_answers),
        ]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def disagreement_records(
    rows: list[SharedRow],
    shipped: dict[int, str],
    lists: dict[str, set[int]],
    evidence: dict[int, RunEvidence] | None,
    modal: dict[int, bool],
    sample: dict[int, dict[str, str]],
) -> list[dict[str, object]]:
    """One record per disagreeing row; the list and run columns appear only when their inputs were given."""
    records = []
    for row in rows:
        if row.agree:
            continue
        record: dict[str, object] = {
            "source_row": row.row,
            "v7_task_id": task_id(row.row, CONTRACTS_V7_IMPORTER),
            "shipped_difficulty": shipped[row.row],
            "polaris_key": row.polaris_key,
            "ultradata_keys": KEY_SEPARATOR.join(row.ultradata_keys),
            "ultradata_uuids": " ".join(row.ultradata_uuids),
        }
        record |= {column: row.row in members for column, members in lists.items()}
        if evidence is not None:
            run = evidence.get(row.row)
            record |= {
                "run_attempts": run.attempts if run else "",
                "run_solved": run.solved if run else "",
                "run_modal_answer": run.modal_answer if run else "",
                "run_modal_count": run.modal_count if run else "",
                "run_modal_equals_ultradata": modal[row.row] if run else "",
                "run_keys": KEY_SEPARATOR.join(run.keys) if run else "",
                "run_rewarded_answers": KEY_SEPARATOR.join(run.rewarded_answers) if run else "",
            }
        record["sample_verdict"] = sample[row.row]["verdict"] if row.row in sample else ""
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--polaris", type=Path, required=True, help="polaris-data-53K.jsonl")
    parser.add_argument(
        "--ultradata", type=Path, nargs=4, required=True, help="Math_part-{1,2,3,4}-of-4.jsonl, in order"
    )
    parser.add_argument("--drops-13543", type=Path, help="big_mochi_polaris_drops.py at 84e211abd3 (#13543)")
    parser.add_argument("--converter-12979", type=Path, help="datasets/polaris/tasks.py at 92557840b2 (#12979)")
    parser.add_argument("--attempts", type=Path, help="folder holding the 42 rollout_attempts shards")
    parser.add_argument("--workers", type=int, default=2, help="grading processes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with checked(args.polaris, POLARIS_SHA256).open() as fh:
        polaris = [json.loads(line) for line in fh]
    ultradata = []
    for path, sha256 in zip(args.ultradata, ULTRADATA_SHA256, strict=True):
        with checked(path, sha256).open() as fh:
            ultradata += [json.loads(line) for line in fh]
    lists = {"in_main_drops": drop_list_rows(checked(MAIN_DROPS, MAIN_DROPS_SHA256))}
    if args.drops_13543:
        lists["in_13543_drops"] = drop_list_rows(checked(args.drops_13543, DROPS_13543_SHA256))
    if args.converter_12979:
        lists["in_12979_sets"] = converter_set_rows(checked(args.converter_12979, CONVERTER_12979_SHA256))
    shards = checked_shards(args.attempts) if args.attempts else None

    pairs = shared_pairs(polaris, ultradata)
    keys = sorted({(pair.polaris_key, pair.ultradata_key) for pair in pairs})
    with Pool(args.workers) as pool:
        grades = dict(zip(keys, pool.map(both_directions, keys, chunksize=16), strict=True))
    rows = shared_rows(pairs, grades)
    sample = sample_verdicts(rows)

    attempts = graded_attempts(shards) if shards else None
    evidence = run_evidence(attempts, [row.row for row in rows]) if attempts is not None else None
    modal = modal_scores(rows, evidence) if evidence is not None else {}
    shipped = {row.row: polaris[row.row]["difficulty"] for row in rows}
    records = disagreement_records(rows, shipped, lists, evidence, modal, sample)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "disagreements.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    text = summary(pairs, grades, rows, lists, sample, attempts, evidence, modal)
    (args.out / "summary.md").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
