# IMO-Bench and SuperGPQA lists for the RL math sources

A second look at the Big Mochi RL decontamination sweep (https://github.com/marin-community/marin/issues/13111),
asked for on https://github.com/marin-community/marin/issues/13095: which rows of the four RL math sources
`dapo_math`, `deepscaler`, `numina_math` and `polaris` state a question of IMO-AnswerBench, IMO-ProofBench or
SuperGPQA, and whether the sweep's stage 1 gate (at least 2 of 6 spread 20-character windows, or containment of the
stripped stream) holds them. The files hold IDs, digests, labels and window counts, and no problem text. This folder
is a hand-over and is not meant to be merged.

Update of 2026-12-11: `../shingle_rule_13172/` lists 272 real pairs that this review did not find, in its
`new_pairs.tsv` with the same join keys and gate columns. 153 of them are IMO-AnswerBench pairs on 62 questions,
mostly restatements with renamed points or variables, which hold few of the masked windows this review searched
with. The counts under "Counts" below are therefore lower bounds and the gate's pass rates there are upper bounds;
the figures over both tables are in that folder's README ("The sweep's stage 1 gate on these pairs" and "Columns of
`policy_questions.tsv`").

| File | Rows | Content |
| --- | ---: | --- |
| `pairs.tsv` | 825 | One line per pair of a training row and an eval item that we labelled `copy` or `changed`. |
| `gate_cost.tsv` | 48 | Candidates that each gate variant raises over a whole source (12 variants, 4 sources). |

## Pins

- Code: `main` at `85b3a9e4`. `text_stream`, `template_bounds`, `candidate_windows`, `readings` and
  `record_window_hashes` are imported from `lib/marin/src/marin/datakit/decon_keys.py` and called, not rewritten.
- Training sources, at the revisions `experiments/post_training/task_curation/datasets/skyrl/math.py` pins:
  `BytedTsinghua-SIA/DAPO-Math-17k@65877096` (1,791,700 rows, 17,398 distinct prompts),
  `agentica-org/DeepScaleR-Preview-Dataset@b6ae8c60` (40,315 rows), `AI-MO/NuminaMath-CoT@9d8d210c` (859,494 rows).
  Polaris: the public upstream `POLARIS-Project/Polaris-Dataset-53K@296f8e34` (53,291 rows). The pool the sweep
  reads, `open-athena/polaris-project-polaris-dataset-53k-contracts-v7-20261204-v1` (51,767 rows), is private and its
  converter is not on `main`, so Polaris rows carry digests instead of task ids.
- Eval items: IMO-Bench `answerbench_v2.csv` and `proofbench_v2.csv` at `SUPERHUMAN_REVISION` (SHA-256 equal to
  `ANSWERBENCH_SHA256` and `PROOFBENCH_SHA256`); 399 AnswerBench rows in `ANSWERBENCH_CATEGORIES`, 60 ProofBench
  rows. SuperGPQA at `SUPERGPQA_REVISION`: 26,529 questions; `supergpqa-2500` is the 2,500 with the smallest `uuid`
  SHA-256 (`SAMPLE_MAX_UUID_SHA256`), the other 24,029 are `full-only`. Only the question text is compared (for
  SuperGPQA the `question` field without its choices).

## Columns of `pairs.tsv`

- `source`, `locator`: the recipe name and one upstream row, `<file>:<index>` as
  `taskcompendium.pipeline.conversion.row_source` builds it (Polaris: `polaris-data-53K.jsonl:<0-based index>`).
- `row_task_id`, `converter_status`, `context_digest` (`dapo_math`, `deepscaler`, `numina_math`): each row goes
  through the pipeline's staging reader and the source's own converter on `main`. `row_task_id` is
  `row_task_id(recipe, row_source(recipe, locator))`; `converter_status` is `task` or `rejected:<reason>`;
  `context_digest` is `canonical_sha256` of the converted task's `context`, as in `../README.md`. The digests equal
  those of `../overlap_tasks_2070.tsv` on all 36 locators the two tables share.
- `upstream_rows`: for `dapo_math` the locator is the first of the rows with the same prompt (DAPO repeats each
  prompt about 100 times); all of them convert to the same `context_digest`, and each has its own task id. Other
  sources: 1.
- `polaris_line`, `problem_sha256`, `problem_stream_sha256` (Polaris): the 1-based line number in
  `polaris-data-53K.jsonl` at `296f8e34`, the SHA-256 of the UTF-8 bytes of the row's `problem` string, and the
  SHA-256 of `text_stream(problem)`.
- `prompt_sha12`, `question_sha12`: the first 12 hex digits of the SHA-256 of the prompt we compared and of the eval
  question.
- `benchmark` (`imo-answerbench`, `imo-proofbench`, `supergpqa`), `split` (`policy`, `policy-2500`, `full-only`),
  `eval_item` (AnswerBench and ProofBench `Problem ID`, SuperGPQA `uuid`).
- `label`, `label_basis`, `tier`: see below.
- `item_stream_chars`: length of the eval question's `text_stream`.
- `held_of_6`, `held_of_16`: how many of the item's 6 or 16 gate windows occur in the prompt.
- `gate_contained`, `gate_6_2`, `gate_6_1`, `gate_16_2`, `gate_16_4`: whether the pair passes the gate with N
  windows and at least K hits (`gate_N_K`), containment included.
- `ngram13`: the pair shares a whitespace 13-gram of the lowercased texts (our assumption for the sweep's 13-gram
  arm, whose exact definition is not public).

## How the pairs were found and labelled

- Candidates: both sides as `text_stream`, then digit-masked (each digit run becomes `0`). Every 20-character
  masked window of every eval question is indexed (windows held by more than 8 questions are dropped). A (row,
  item) pair is a candidate when the row holds at least 4, or at least 25%, of the item's distinct masked windows
  ("share").
- Tiers: `exact` = the item stream is contained in the prompt stream (stream of at least 20 characters); `masked`
  = the masked item stream is contained in the masked prompt stream (at least 40); `near` = share at least 0.5 and
  a common masked substring of at least 60 characters; `read` = below those, share at least 0.15 and aligned
  coverage at least 0.5 (the share of the masked question inside `difflib` matching blocks of at least 16
  characters), IMO only.
- Labels: `copy` = the row states the eval question (wording, notation, an answer-format request or a template
  around it may differ); `changed` = the same problem with numbers, labels or names changed, a parameter
  specialised or generalised, a distractor added, or the source statement whose result gives the eval's answer
  (for example the proof version of a "find the least value" question); `different` = anything else. A row that
  keeps only a generic frame of the question ("Find the remainder when ... is divided by ...", "How many solutions
  does the equation ... have", a Chinese-remainder exercise with other moduli) is `different`.
- `label_basis`: `read` = read side by side by eye; `contained` = not read, exact tier with an item stream of at
  least 70 characters (222 SuperGPQA pairs over 72 items; each of the 72 items was checked once). No pair is
  labelled by default.
- Read side by side: every pair of the `masked` and `near` tiers, every `exact` pair with an item stream under 70
  characters, the one `exact` IMO-Bench pair, and in the `read` tier every IMO pair with
  aligned coverage of at least 0.6; between 0.5 and 0.6, the two best rows of each of the 83 questions, and every
  row of the 13 questions where one of them was a copy.

## The gate as we read it

The item's stream inside `template_bounds` (group = benchmark), N windows placed by `candidate_windows` with
`WINDOWS_PER_ITEM` set to N, which puts the window starts at `low + round(k * last / (N - 1))` for k = 0..N-1 (evenly
spread, first and last window included; `main`'s default N is 16). A pair passes with K hits when at least K windows
occur in the stream of any of `main`'s `readings` of the prompt, or when the whole item stream is contained.

## Counts

Training rows / distinct eval items, label `copy` or `changed`:

| Source | IMO-AnswerBench | IMO-ProofBench | SuperGPQA-2500 | SuperGPQA full-only |
| --- | ---: | ---: | ---: | ---: |
| `dapo_math` | 31 / 29 | 0 | 11 / 8 | 76 / 67 |
| `deepscaler` | 37 / 36 | 1 / 1 | 8 / 8 | 69 / 59 |
| `numina_math` | 110 / 80 | 8 / 5 | 11 / 11 | 302 / 88 |
| `polaris` | 60 / 39 | 2 / 1 | 8 / 8 | 84 / 60 |
| all four, distinct items | 92 | 5 | 16 | 107 |

The converter rejects 24 of the `numina_math` rows (15 `invalid_reference`, 9 `missing_final_answer`), so they are
not RL tasks. Without them `numina_math` has 98 / 73, 6 / 4, 10 / 10 and 293 / 82, and the distinct items over the
four sources are 86, 4, 15 and 101. `dapo_math` and `deepscaler` have no rejected row; Polaris rows were not
converted.

Label `copy` only: AnswerBench 1 row / 1 item (in `numina_math`; AnswerBench v2 rewrote its problems, so the
originals in these sources are `changed`), ProofBench 0, SuperGPQA-2500 32 rows / 13 items, SuperGPQA full-only 289
rows / 92 items.

Distinct rows per source over the three benchmarks (and those with an item in policy: AnswerBench, ProofBench,
SuperGPQA-2500): `dapo_math` 117 (41), `deepscaler` 114 (45), `numina_math` 431 (129), or 407 (114) without the
rejected rows, `polaris` 154 (70).

Stage 1 gate on the 825 pairs: 2 of 6 passes 769 (IMO 202 of 249, SuperGPQA 567 of 576); 4 of 16 passes 795 (IMO
225, SuperGPQA 570); 2 of 16 passes 820 (IMO 249, SuperGPQA 571); 1 of 6 passes 816. Every `copy` pair passes 2 of
6; the 56 that fail are all `changed`. For 20 AnswerBench questions no pair passes 2 of 6, and for 16 of them none
shares a 13-gram either.

## `gate_cost.tsv`

For each source and each variant (N windows, at least K hits, N in 6, 10, 16 and K in 1 to 4): the candidate
(row, item) pairs the variant raises over the whole source against the 2,946 items of AnswerBench, ProofBench and
SuperGPQA-2500 that have at least one window, how many of them are pairs labelled `copy` or `changed` here, the
others, and the number of items reached. Containment is not counted there (it adds only pairs that hold every
window). For `dapo_math` a row is a distinct prompt.

## What the tables do not show

- Pairs with a masked-window share under 0.15 were not looked at, and IMO pairs with aligned coverage under 0.5,
  or between 0.5 and 0.6 beyond the rows read, were not labelled. Copies there would add to the counts and lower
  the recall figures; the recall figures are upper bounds for the same reason (every pair here holds masked windows).
- SuperGPQA was searched with the question only. The 99 SuperGPQA questions whose stream is under 20 characters
  have no window and were not examined.
- `changed` covers number-changed siblings of templated questions, which NuminaMath holds in numbers (302 SuperGPQA
  full-only rows in `numina_math`, 80 of them `copy`). Whether such siblings count as contamination is a policy
  choice; the `label` column keeps them apart.
- The Polaris rows come from the public upstream, not from the private v7 pool, and carry no task id.
- No independent review of the labels was made.

## Checksums (SHA-256)

- `pairs.tsv`: `dd8d3bc4092d5b4d091e81a06a17617a65851d3977357573e50d1ce2768abb92`
- `gate_cost.tsv`: `58ecedd86c3320533673af917025261604ecae98c37c6d7b943eae59455a9ec1`
