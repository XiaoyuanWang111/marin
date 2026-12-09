# Math eval-overlap tables

The tables behind https://github.com/marin-community/marin/issues/13095, shared for the Big Mochi contamination
sweep. They cover the nine math training sources of
`experiments/post_training/task_curation/datasets/skyrl/math.py` at the dataset revisions that `main`
(`daf1a69e14`) pins. The files hold IDs, digests, labels and one-line notes, and no problem text. This folder is a
hand-over and is not meant to be merged.

| File | Rows | Content |
| --- | ---: | --- |
| `overlap_tasks_2070.tsv` | 2,070 | One line per training task that states a problem of a math eval set. |
| `overlap_rows.parquet` | 159,043 | Every upstream row of those tasks (DAPO-Math-17k repeats each prompt about 100 times). |
| `flagged_other_problems.tsv` | 1,067 | Tasks that the lexical 13-gram rule flags and that are a different problem from the eval record they share text with. |

## Columns

`overlap_tasks_2070.tsv`:

- `source`: the recipe name (`dapo_math`, `numina_math`, `deepscaler`, `rlvr_math`, `hendrycks_math`).
- `locator`: one upstream row of the task, `<file>:<index>` as `taskcompendium.pipeline.conversion.row_source`
  builds it. The task's other rows are in `overlap_rows.parquet`.
- `context_digest`: `canonical_sha256` of the converted task's `context`, the key the task selection uses for a
  conversation. Every row that converts to the same conversation has the same digest.
- `eval_problem`: the eval problem the task states. For `rule` tasks it is the eval record in the form
  `<set>:<file>:<row>`, comma-separated when several records hold the same problem. For `reviewed` tasks it is a
  readable name such as `MATH test algebra 454`.
- `listed`: `rule` when the eval problem's tokens run contiguously through the task's prompt, `reviewed` when the
  pair was found by reading (edited wording or notation, a figure left out, another answer form, the problem as one
  part of the task, the original of a problem that IMO-AnswerBench retells).

`overlap_rows.parquet`: `dataset`, `revision`, `row` (the upstream locator), `source`, `context_digest`,
`eval_problem`, `reasons` (`["EVAL_OVERLAP"]`). With the importer revision of a retained release, `{task_id,
reasons}` rows follow from `source`, `dataset`, `revision` and `row`.

`flagged_other_problems.tsv`: `source`, `locator`, `context_digest`, `closest_eval_record` (the corpus record with
the most shared 13-grams) and `note` (what differs).

## Counts

| Source | Tasks listed | by the token rule | reviewed | Upstream rows |
| --- | ---: | ---: | ---: | ---: |
| `dapo_math` | 1,570 | 1,341 | 229 | 158,200 |
| `numina_math` | 302 | 97 | 205 | 637 |
| `deepscaler` | 168 | 60 | 108 | 176 |
| `rlvr_math` | 24 | 7 | 17 | 24 |
| `hendrycks_math` | 6 | 3 | 3 | 6 |
| all | 2,070 | 1,508 | 562 | 159,043 |

`asdiv`, `gsm8k`, `hardmath` and `svamp` hold no listed task.

The eval sets are the math benchmarks that `experiments/evaluation/benchmarks` declares (the MATH test split,
MATH-500, AIME 2024 and 2025, AMC23, OlympiadBench, IMO-AnswerBench, IMO-ProofBench and the GSM8K test split) and the
catalog's AIME 2024 source. The listed tasks state 1,457 of the 5,000 MATH test problems (39 of the 500 that form
MATH-500), 26 of AMC23's 40, 18 IMO-AnswerBench problems, 5 OlympiadBench problems and one IMO-ProofBench problem.

## How the lists were made

- **Token rule.** Text is tokenized the way the Lean overlap check reads informal text
  (`datasets/lean/eval_overlap.py`). A task is listed when an eval problem's tokens run contiguously through its
  prompt; a problem of fewer than six tokens matches only a prompt that is the whole problem.
- **Reviewed tasks.** Candidate pairs came from three places: the prompts that contain a problem of fewer than six
  tokens, the pairs that the Lean check's similarity test selects (Jaccard similarity of at least 0.2 over
  five-token shingles, with every number of the eval problem in the task) on the whole prompt and on the question
  alone, and the unlisted tasks that the 13-gram rule flags. The pairs were labelled with a language model against
  one written criterion (the same givens and the same question, whatever the wording, notation or answer form), and
  each task proposed as a copy was read a second time or checked against its reference answer.
- **The 13-gram rule** was rebuilt from public files: `marin.datakit.decon` at the settings
  `finestore/rl/curation.py` pins (13-grams, overlap 0.5, at least two matched features), with MATH test, GSM8K test
  and the Micro210 references as the corpus. It flags 1,131 of the 2,070 listed tasks and 1,067 tasks that are
  other problems; all 1,067 were read.

## What the tables do not show

- A copy reworded below the similarity threshold, or with a number written another way, is not found. Recall is
  unknown.
- Seven of the 1,508 rule-listed tasks are another problem: the eval problem's words with a condition added before
  or after them. Their tokens do not tell them from a copy with a note appended, so they are listed.
- Each listed task's reference answer was compared with the eval problem's answer: 1,542 are equal, 343 are the sum
  of the integers in the eval's answer (the `m + n` form), and the other 185 were looked at one by one. Some of
  those carry a source answer that differs from the eval's on the same statement.
- AIME 1983-2024 is not among the eval sets here. DAPO and DeepScaleR each hold about half of its 933 problems.

## Checksums (SHA-256)

- `overlap_tasks_2070.tsv`: `613d117ff32860455a36289d097623fcaa806d5229a105c277cdd478c05cce91`
- `overlap_rows.parquet`: `da1d3dee146436689826630e49979bc5aa94b97cb8cded58efa100b7cc2047f3`
- `flagged_other_problems.tsv`: `83c57a1fe2014ced937dfbc643abd10206f2a133d4f376a28520108934b7f9a1`
