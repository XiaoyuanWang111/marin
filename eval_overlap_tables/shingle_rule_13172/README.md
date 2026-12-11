# The shingle rule of marin #13172 on hand-labelled IMO-Bench and SuperGPQA pairs

A measurement of the decontamination rule proposed in https://github.com/marin-community/marin/pull/13172
(`flag_tasks` in `experiments/post_training/task_curation/decontamination.py`) against pairs of training rows and eval
items that were labelled by hand in an earlier review of the Big Mochi RL decontamination sweep
(`../rl_sweep_review/pairs.tsv` and its README, "the review" below). It asks which labelled pairs the rule finds,
which it misses and why, what it flags outside them, and how a few variants of the rule (shingle length, token and
text folds, names numbered inside each shingle, threshold) change those numbers. For the eval policy's three
benchmarks (IMO-AnswerBench, IMO-ProofBench and SuperGPQA's `policy-2500` sample) every pair that the variant `k5_LM`
flags at overlap 0.4 or more was read as well, so `policy_questions.tsv` can say, question by question, which training
rows are known to hold the source problem and which variants find them. Thank you for proposing the rule; these tables
are offered in case they help its review. The files hold IDs, digests, labels, counts and short notes, and no problem
text. This folder is a hand-over and is not meant to be merged.

| File | Rows | Content |
| --- | ---: | --- |
| `rule_pairs.tsv` | 776 | One line per labelled real pair (`copy` or `changed`) whose training row is in the population. |
| `new_pairs.tsv` | 272 | Real pairs, found by reading flags of the rule or of a variant, that the review's `pairs.tsv` does not hold, with the sweep's stage 1 gate columns of that table. |
| `policy_questions.tsv` | 476 | One line per question of the policy's three benchmarks (all 399 AnswerBench and 60 ProofBench questions, and the 17 `policy-2500` SuperGPQA items with a known real row): real rows by source, and whether each cell finds one. |
| `grid.tsv` | 83 | One line per variant cell and threshold: labelled pairs found, rows flagged, templates. |

## Pins

- Rule, first home: `flag_tasks` in `experiments/post_training/task_curation/decontamination.py` at the head of
  #13172, `c8549edb`, blob `40c8a00c5461394c18d12b35fd538b6a5a38458b`, loaded from `git show` of that blob and
  executed unchanged. Only imports that the measured functions never call were replaced by stub modules; numpy,
  pyarrow and taskcompendium are the real packages.
- Rule, second home: https://github.com/marin-community/marin/pull/13189 (head `80e431e5`, stacked on #13172) moves
  the same matcher to `lib/marin/src/marin/datakit/decon_shingles.py` as `flag_records` (blob
  `4efb3be5d3d191d5f8996fe71b3e4b302b6c38d8`). Loaded the same way (stubs only for rigging, zephyr,
  `marin.datakit.decon` and `marin.datakit.normalize`, which `flag_records` never calls) and run unchanged on the same
  inputs (the 831,562 population texts as records, one source per training source; the 26,988 rendered eval prompts
  as questions, one eval per benchmark), it flags the same 541 rows as `flag_tasks`, record for record: the same rows,
  the same flagged items and the same overlaps. The numbers given here for the rule as written hold for both homes.
- `main` at `85b3a9e4` for the converters and the eval rendering; the eval policy file `marin-2026-12-10` from
  `pull/13084/head` (`bebe20e6`).
- Data: `BytedTsinghua-SIA/DAPO-Math-17k@65877096`, `agentica-org/DeepScaleR-Preview-Dataset@b6ae8c60`,
  `AI-MO/NuminaMath-CoT@9d8d210c`, `POLARIS-Project/Polaris-Dataset-53K@296f8e34` (the public upstream; see Limits),
  SuperGPQA `4430d445`, IMO-Bench `9b620a92`.
- Every process that hashes ran with `PYTHONHASHSEED=0`. Results inside one process depend on the seed only through
  64-bit hash collisions.

## How each side is rendered

- Training side: every row of `dapo_math`, `deepscaler` and `numina_math` goes through the pipeline's own
  `convert_record` and `admit_converted_row`; the text is the PR's `task_text` of the converted task. `dapo_math`
  keeps its upstream instruction wrapper in the user message (a fixed instruction before the problem and a reminder
  sentence after it); the other three are the bare problem. Polaris has no converter on `main`, so its text is the
  upstream `problem` field.
- Eval side ("rendered"): the user message of the eval policy's converted task. SuperGPQA: the authors' zero-shot
  instruction, the question, then one `A) ...` line per option. IMO-AnswerBench and IMO-ProofBench: the problem.
  "Bare" (cell `W` only): question and options joined by newlines, as `item_questions` joins them.
- One `flag_tasks` call over all four sources with one eval group per benchmark, so the eval template (shingles of
  more than 5 questions) is computed per benchmark.

## Population after deduplication

- 831,562 training tasks: `dapo_math` 17,391, `deepscaler` 38,833, `numina_math` 722,047, `polaris` 53,291. The
  pipeline's `deduplicate_group` keeps the first of identical tasks and rejects groups with conflicting references,
  and selection reads only the `final/` view, so DAPO's 1,791,700 rows give 17,391 distinct tasks (7 prompt groups,
  1,400 rows, are rejected as conflicting). The converter rejects 91,059 `numina_math` rows.
- Of the review's 825 real pairs, 776 have their row in the population. 7 of those rows are exact duplicates that
  `deduplicate_group` drops; they count through the kept row (`membership` `duplicate`, column `population_row`).
  The other 49 rows (converter-rejected or in a conflicting group) are not in the population and not in these
  tables.
- Eval items: IMO-AnswerBench 399, IMO-ProofBench 60, SuperGPQA 26,529 (the 2,500 of the policy sample are split
  `policy-2500`, the other 24,029 `full-only`).
- Check: the cell `k8_none` at overlap 0.5 is the rule as written. In the same process the unmodified `flag_tasks`
  flags 541 rows, and the instrumented copy's kept pairs thresholded at 0.5 equal those flags record for record.

## Labels

- `copy`, `changed` and `different` are the review's labels, defined in its README: `copy` = the row states the eval
  question; `changed` = the same problem with numbers, labels or names changed, a parameter specialised or
  generalised, a distractor added, or the source statement whose result gives the eval's answer; `different` =
  anything else, including a row that keeps only a generic frame of the question. The review read 1,186 pairs in
  the population that it labelled `different`; they are not listed here, and `grid.tsv` counts how many of them each
  cell flags.
- Flags outside the labelled pairs were read for this measurement, side by side with the eval item they were flagged
  with, and given one of four labels: same question (a restatement with renamed points or variables counts as the
  same question), same problem with other numbers or another ask, shared template only, unrelated. The first two are
  written as `copy` and `changed` in `new_pairs.tsv`; the last two are not real pairs. The reading of the policy
  benchmarks' `k5_LM` flags used the review's three labels directly; as in the readings above, a row that states the
  eval question with renamed points or variables, other wording or notation, or an added answer-format request is
  `copy`. All labels of both kinds are one reader's.

## Columns of `rule_pairs.tsv`

- `source`, `locator`, `row_task_id`, `converter_status`, `context_digest`, `upstream_rows`, `polaris_line`,
  `problem_sha256`, `problem_stream_sha256`, `benchmark`, `split`, `eval_item`, `label`: as in the review's
  `pairs.tsv` (checked equal for every line), so the two tables join on (`source`, `locator`, `eval_item`).
- `membership`: `task` (the row is a task of the population) or `duplicate` (see above); `population_row`: the
  locator of the population task the pair is measured with (equal to `locator` for `task`).
- `task_shingles`, `question_shingles`: the sizes of the two shingle sets that the rule as written compares, after
  the source template is removed from both sides and the eval template from the question.
- `shared`: shingles in both sets. `overlap`: `shared` divided by the smaller of the two sizes, rounded to 4
  digits, as the rule computes it.
- `found_as_written`: the rule as written flags the row with this eval item (overlap at least 0.5 and both sets at
  least `MIN_SHINGLES` = 8).
- `found_k5_none_0.5`, `found_k5_LM_0.5`, `found_k5_LM_0.4`, `found_N_0.5`, `found_W_0.5`, `found_k5_A_0.5`,
  `found_k5_AL_0.5`: the same in the cell named (cells below), at the overlap after the cell name.
- `main_miss_cause`, `miss_cause_basis`: for a pair the rule as written misses and whose two texts were read in
  full side by side with the token difference of the PR's normalization, basis `read` and one main cause. IMO-Bench
  (141 pairs): by precedence `parameter specialised`, else `numbers changed`, else `wording` (changed wording, a
  restated problem, another or a narrowed ask, rewritten expressions, a changed or reordered condition), else
  `names renamed only`, else `other` (notation, list markup, extra text on the smaller side). SuperGPQA `copy` (52
  pairs): the cause whose removal alone would give overlap 0.5 by the numbers (`notation`; `DAPO wrapper`, the
  shingles that straddle the instruction and the problem; `answer-format request` appended on the smaller task side;
  `answer-format request and notation`; `extra text on both sides`, where the task carries a solution or extra parts
  so the options cannot match; `MIN_SHINGLES`). The 121 SuperGPQA `changed` pairs the rule misses were not read
  (basis `not read`). Empty for pairs the rule finds.

## Columns of `new_pairs.tsv`

- Join-key columns, `benchmark`, `split`, `eval_item`: as in `rule_pairs.tsv`, computed with the review's own
  join-key script (`main`'s converters; every one of the 208 non-Polaris rows converts to a task; the 64 Polaris
  rows by line and digests). No line of this table is a pair of the review's `pairs.tsv`.
- `label`: `copy` (read as the same question) or `changed` (read as the same problem with other numbers or another
  ask). Every line was read.
- `found_by`: the cell and threshold whose flags were being read when the pair was found: `as written` (the rule as
  written, 53 pairs), `k5_none@0.5` (43), `k5_LM@0.5` (107), `k5_LM@0.4` (54; overlap 0.4 to 0.5), `k5_LM@0.3` (15;
  overlap 0.3 to 0.4).
- `reading`: which reading found the pair (see "What was read and what was not"): `flags of the rule as written
  outside labels` (53), `rows outside labels, best pair` (115), `every unread policy pair` (89), `best row of an
  AnswerBench question with none` (15).
- `overlap_as_written`, `overlap_k5_none`, `overlap_k5_LM`: the pair's overlap in the rule as written and in the
  cells `k5_none` and `k5_LM` (3 digits; empty below 0.3, where no pair is kept).
- `found_as_written`, `found_k5_none_0.5`, `found_k5_LM_0.5`, `found_k5_LM_0.4`, `found_N_0.5`, `found_W_0.5`,
  `found_k5_A_0.5`, `found_k5_AL_0.5`: as in `rule_pairs.tsv`.
- `sweep_band`, `sweep_share`, `sweep_lcs_masked`: where the pair stood in the review's candidate list (both sides
  as `text_stream`, digit runs masked; `share` = the part of the item's distinct 20-character masked windows that the
  row holds; `lcs_masked` = the longest common masked substring in characters): `not a candidate`; `candidate,
  share < 0.5`; `share >= 0.5, LCS < 60` (below the review's `near` tier); with `masked-contained item under 40
  characters` added where the masked item is contained but shorter than the `masked` tier's 40 characters.
- `item_stream_chars`, `held_of_6`, `held_of_16`, `gate_contained`, `gate_6_2`, `gate_6_1`, `gate_16_2`, `gate_16_4`,
  `ngram13`: the sweep's stage 1 gate as the review read it, defined in the review's README (its columns of
  `pairs.tsv` and "The gate as we read it"). They were computed with the review's own functions on the texts it
  compares (the eval question, for SuperGPQA without its choices, and the row's prompt as the review reads it).
  Recomputed the same way, the review's 825 lines give the values of its `pairs.tsv` on every line. `template_bounds`
  groups by benchmark, here over the review's items and this table's; the questions of each benchmark share no common
  prefix or suffix, so every bound is the whole question stream, as it also is over every question of each benchmark.
- `note`: the reader's short note (what differs), without problem text.

## The sweep's stage 1 gate on these pairs

Pairs that pass each gate (containment included in every `gate_*` column; `contained` = `gate_contained`):

| Pairs | Lines | `gate_6_2` | `gate_6_1` | `gate_16_2` | `gate_16_4` | contained | `ngram13` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AnswerBench, `new_pairs.tsv` | 153 | 31 | 72 | 97 | 31 | 0 | 14 |
| AnswerBench, the review's `pairs.tsv` (226 rows in the population, 12 converter-rejected) | 238 | 191 | 234 | 238 | 214 | 1 | 146 |
| AnswerBench, both | 391 | 222 | 306 | 335 | 245 | 1 | 160 |
| SuperGPQA `policy-2500`, `copy`, `new_pairs.tsv` | 5 | 5 | 5 | 5 | 5 | 0 | 0 |
| SuperGPQA `policy-2500`, `changed`, `new_pairs.tsv` | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| SuperGPQA `full-only`, `copy`, `new_pairs.tsv` | 39 | 26 | 32 | 31 | 23 | 4 | 7 |
| SuperGPQA `full-only`, `changed`, `new_pairs.tsv` | 74 | 47 | 61 | 64 | 52 | 0 | 15 |

By AnswerBench question. Over the review's `pairs.tsv` alone the columns give its figures: of its 92 questions, 20
have no row that passes `gate_6_2`, and for 16 of them no row shares a 13-gram either. With `new_pairs.tsv`, 147
questions have a real pair in either table (55 of them only in `new_pairs.tsv`): for 63 no row passes `gate_6_2`, and
for 59 no row passes `gate_6_2` or shares a 13-gram. Counting only rows in the population leaves 143 questions (the
other 4 have real rows only outside it), and again 63 and 59: `imo-bench-geometry-006` drops out, and
`imo-bench-geometry-023` comes in, whose only passing row is converter-rejected. None of the review's 20 questions
gains a passing row from `new_pairs.tsv`. Of the 63 questions in the population, 19 have a population row in the
review's table and 44 have rows only in `new_pairs.tsv` (the review's population rows alone: 86 questions, 19 with no
row passing `gate_6_2`, 15 with no 13-gram either).

## Columns of `policy_questions.tsv`

A real row of a question is a training row in the population that a review label or a line of `new_pairs.tsv` pairs
with it as `copy` or `changed`, counted once per population row (a `duplicate` counts through its kept row).

- `benchmark`, `item`, `category` (IMO-Bench's category; empty for SuperGPQA).
- `review_<source>`: real rows from the review's `pairs.tsv` for that source. `new_<source>`: lines of
  `new_pairs.tsv` for that source.
- `review_rows_rejected_by_converter`, `review_rows_in_conflicting_groups`: the review's real rows for the question
  that are not in the population.
- `found_as_written`, `found_k5_none_0.5`, `found_k5_M_0.5`, `found_k5_M_0.4`, `found_k5_LM_0.5`, `found_k5_LM_0.4`,
  `found_k5_A_0.5`, `found_k5_A_0.4`, `found_k5_AL_0.5`, `found_k5_AL_0.4`: at least one real row of the question is
  flagged with it by that cell at that overlap; empty when the question has no real row.
- `best_k5_LM_overlap_if_no_real_row`: for a question with no real row, the highest `k5_LM` overlap of any row with
  it (3 digits, or `below 0.3`).

Questions with a real row, from the review alone and with `new_pairs.tsv`:

| Benchmark | Review | With `new_pairs.tsv` | Questions |
| --- | ---: | ---: | ---: |
| IMO-AnswerBench | 86 | 143 | 399 |
| - Algebra | 4 | 12 | 99 |
| - Combinatorics | 54 | 62 | 100 |
| - Geometry | 27 | 62 | 100 |
| - Number theory | 1 | 7 | 100 |
| IMO-ProofBench | 4 | 4 | 60 |
| SuperGPQA `policy-2500` | 15 | 16 | 2,500 |

By source, with `new_pairs.tsv`: AnswerBench `dapo_math` 41, `deepscaler` 56, `numina_math` 122 (142 in at least one
of these three), `polaris` 71 (1 only in `polaris`); ProofBench `deepscaler` 1, `numina_math` 4, `polaris` 1;
SuperGPQA `policy-2500` 9, 8, 12 (16), `polaris` 8 (none only in `polaris`). Real rows outside the population only:
4 AnswerBench questions, 1 ProofBench question, 1 SuperGPQA item. Of the 256 AnswerBench questions with no real row,
181 have no row at overlap 0.3 or more in `k5_LM`, 52 have a best row at 0.3 to 0.4, 13 at 0.4 to 0.5 and 10 at 0.5
or more (each of those best rows was read and is not real); of the 56 ProofBench questions, 32, 11, 5 and 8.

Real pairs found (one pair per population row and item):

| Pairs | Count | As written | `k5_none` 0.5 | `k5_none` 0.4 | `k5_M` 0.5 | `k5_M` 0.4 | `k5_LM` 0.5 | `k5_LM` 0.4 | `k5_A` 0.5 | `k5_A` 0.4 | `k5_AL` 0.5 | `k5_AL` 0.4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AnswerBench, all known | 377 | 88 | 137 | 160 | 275 | 325 | 280 | 328 | 281 | 327 | 282 | 330 |
| AnswerBench, review only | 224 | 88 | 130 | 150 | 178 | 189 | 181 | 190 | 181 | 190 | 182 | 189 |
| ProofBench (review) | 9 | 6 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| SuperGPQA `policy-2500`, all known | 43 | 30 | 35 | 39 | 32 | 40 | 34 | 42 | 34 | 41 | 36 | 41 |
| SuperGPQA `policy-2500`, review only | 37 | 29 | 31 | 33 | 30 | 37 | 32 | 37 | 32 | 37 | 34 | 37 |

The "all known" lines favour `k5_LM` and `k5_M`: 149 of the 153 AnswerBench pairs added by `new_pairs.tsv` were found
by reading `k5_LM`'s flags and 4 by reading `k5_none`'s, and the rule as written flags none of them. For `k5_A` and
`k5_AL` no reading of their own was done: a pair they flag that `k5_LM` does not flag at 0.4 or more may be unread
(counted as unread below, not as real). The "review only" lines are free of that bias but carry the review's own: it
missed renamed restatements (see Limits). By question, of the 143 AnswerBench questions with a real
row, a real row is found for 35 by the rule as written, 51 by `k5_none` at 0.5, 100 / 115 by `k5_M` at 0.5 / 0.4,
101 / 116 by `k5_LM`, 101 / 117 by `k5_A` and 103 / 120 by `k5_AL` at 0.5 / 0.4.

Flagged pairs of the policy benchmarks, by label (real / `different` / unread):

| Cell | AnswerBench | ProofBench | SuperGPQA `policy-2500` |
| --- | --- | --- | --- |
| as written | 88 / 1 / 0 | 6 / 0 / 0 | 30 / 4 / 0 |
| `k5_none` 0.5 | 137 / 10 / 0 | 7 / 0 / 0 | 35 / 5 / 0 |
| `k5_none` 0.4 | 160 / 40 / 19 | 7 / 11 / 2 | 39 / 17 / 0 |
| `k5_M` 0.5 | 275 / 24 / 0 | 7 / 73 / 0 | 32 / 15 / 1 |
| `k5_LM` 0.5 | 280 / 24 / 0 | 7 / 97 / 0 | 34 / 14 / 0 |
| `k5_LM` 0.4 | 328 / 121 / 0 | 7 / 226 / 0 | 42 / 46 / 0 |
| `k5_A` 0.5 | 281 / 20 / 0 | 7 / 21 / 0 | 34 / 11 / 0 |
| `k5_A` 0.4 | 327 / 78 / 7 | 7 / 102 / 6 | 41 / 43 / 0 |
| `k5_AL` 0.5 | 282 / 13 / 0 | 7 / 21 / 2 | 36 / 7 / 0 |
| `k5_AL` 0.4 | 330 / 61 / 23 | 7 / 109 / 12 | 41 / 37 / 0 |

Here `different` includes the readings' `shared template only` and `unrelated`. On ProofBench the letter folds flag
functional equations wholesale: of the 194 ProofBench pairs at 0.4 or more that no earlier reading had labelled, all
are `different`: other equations on the frame 'find all functions f: R -> R such that ...', the polynomial frame
'a_n x^n + ... + a_0', 'find all pairs ... such that' frames, and one truncated row. Numbering the names instead of
folding them (`k5_A`) keeps 20 of the 97 ProofBench pairs `k5_LM` flags at 0.5 that are not real, 19 of its 24
AnswerBench and 10 of its 14 SuperGPQA `policy-2500` ones, and finds all 280 real AnswerBench pairs `k5_LM` finds at
0.5; `k5_AL` keeps 21, 13 and 6 of them and finds 277 of the 280. The unread pairs of these lines are flagged by none
of `k5_none`, `k5_M` and `k5_LM` at 0.4 or more and were not read (see "What was read and what was not").

## Cells and columns of `grid.tsv`

A cell is the rule with one change point, the token list that enters the shingles: the PR's own normalization
statements (NFKC, casefold, `LATEX_LAYOUT`, `TOKEN`, `SYNONYMS`, read from the PR module), then a token fold, then
shingles of `k` tokens. Cells `M`, `LM`, `A` and `AL` also apply a text fold to the raw text of both sides before
the PR's statements, and `A` and `AL` number the names inside each shingle before it is hashed. `MIN_SHINGLES`,
`TEMPLATE_COUNT`, `TEMPLATE_SHARE` and every matching statement are the PR's; templates are recomputed in each cell
from that cell's shingles. Every (task, question) pair with overlap at least 0.3 is kept, and the thresholds 0.5 (the
PR's), 0.4 and 0.3 are applied to that one list.

- Cell names: `k<k>_<fold>` with `k` the shingle length in tokens (the PR uses 8).
- `none`: no fold. `k8_none` at 0.5 is the rule as written.
- `D`: every all-digit token becomes one placeholder token. `DL`: `D`, and every single-letter token becomes a second
  placeholder. `L`: every single-letter token becomes a placeholder; digits are kept. (Placeholders contain `#`,
  which the PR's `TOKEN` pattern never produces.)
- `M` (text fold): inside math regions, every maximal run of ASCII letters that is not a LaTeX command name becomes
  one placeholder word (lowercase letters that occur in no text of either side), so renamed points and variables
  give the same tokens; text outside math, command names, digits and operators are unchanged. Regions open at `$$`,
  `$`, `\(` or `\[` and close at the matching delimiter; escaped `\$` and `\\` neither open nor close a region; an
  opener with no closing delimiter before the next blank line or the end of the text is left as text. The blank-line
  limit matters on the eval side: the policy's SuperGPQA instruction ends with a lone `$` in `'Answer: $LETTER'`
  followed by a blank line, which would otherwise pair with the question's first `$`.
- `LM`: `M`, then every single-letter token left after the PR's normalization becomes `M`'s placeholder word (so a
  name written `$x$` on one side and plain `x` on the other gives the same token).
- `A` (names numbered inside each shingle): the names are exactly what `LM` folds, but each keeps its identity. Inside
  math regions (found as for `M`) every maximal run of ASCII letters that is not a LaTeX command name is one name
  whose identity is the run, casefolded with the text (`AB` is one name); outside math every single-letter token left
  after the PR's normalization is a name whose identity is the letter, so `$x$` on one side and a plain `x` on the
  other are the same name, and a one-letter word such as the article "a" is a name too, as in `LM`. A math run is
  carried through the PR's statements as one marker word (a fixed prefix of lowercase letters plus the run; the prefix
  occurs in no text of either side, checked on every text). In each window of `k` tokens the name tokens become `#1`,
  `#2`, ... in order of first appearance inside that window (the same name gets the same number inside the window),
  and the window is then hashed. A one-to-one renaming of the names (a to p and b to q, or a swap of two names)
  leaves every shingle unchanged, while windows whose names follow different patterns differ: `x+y` gives `#1 + #2`
  and `a+a` gives `#1 + #1`, where `LM` gives the same tokens for both. Because the article "a" is a name, renaming a
  name to `a` in a window that also holds the article is not one-to-one there. On every text of both sides, `A`'s
  tokens with each name replaced by `M`'s placeholder equal `LM`'s tokens.
- `AL`: as `A`, but inside math every ASCII letter of a run is its own name (`ABCD` gives four names), so `AB` and
  `ABCD` share the names `A` and `B`. A run of n letters gives n tokens here and one token in `A` and `LM`.
- `N` (k = 8, overlap 0.5 only): notation folds taken from the SuperGPQA `copy` pairs the rule misses, on both sides
  after `SYNONYMS`. Dropped tokens: `\mathbb`, `\bbb`, `\dots`, `\limits`, `\vert`, `\rm`, `\bullet`, `\item`,
  `\begin` and `\end` with the environment name after them. Mapped: `\equal` to `=`, `\geqslant` and `\leqslant` to
  `\geq` and `\leq`, `\arctan` and `\tan` to `arctan` and `tan`. Joined: each run of single-digit tokens into one
  token (SuperGPQA's spaced digits).
- `W` (k = 8, overlap 0.5 only): the DAPO wrapper stripped from every `dapo_math` task, and the bare eval text.

Columns:

- `cell`, `k`, `fold` (`none, wrapper-free` for `W`), `overlap` (the threshold).
- `AB_found`, `AB_of`: IMO-AnswerBench real pairs found, of 226 in the population (1 `copy`, 225 `changed`).
  `PB_found`, `PB_of`: IMO-ProofBench, of 9.
- `SG_copy_found`, `SG_copy_of`: SuperGPQA `copy` pairs, both splits, of 321. `SG_changed_found`, `SG_changed_of`:
  SuperGPQA `changed`, of 220. `SG2500_copy_*` (of 31) and `SG2500_changed_*` (of 6): the `policy-2500` split alone
  (included in the two before).
- `different_found`, `different_of`: pairs labelled `different` that the cell flags, of 1,186.
- `AB_questions_no_row`, `AB_questions`: AnswerBench questions with at least one labelled real row in the population
  (86) for which the cell finds none of those rows.
- `new_real_found`: how many of the 53 `new_pairs.tsv` lines with `found_by` `as written` the cell finds.
- `read_unrelated_flagged`: of the 34 flags of the rule as written that were read and labelled unrelated (not listed
  here), how many the cell still flags.
- `rows_outside_labels`: flagged rows none of whose flagged (row, item) pairs is a labelled pair of the review (any
  label) or one of the 87 read flags of the rule as written (53 real, 34 unrelated).
- `rows_flagged`: rows flagged in all. `rows_<source>`, `share_<source>_pct`: rows flagged in that source and their
  percentage of its population. `largest_share_source`, `largest_share_pct`: the source with the largest share.
- `eval_text`: `rendered` or `bare`. `template_union`: shingles in the union of the four source templates.
  `supergpqa_prompt_template`: shingles of the SuperGPQA eval template (removed from questions only).
  `supergpqa_questions_under_min_shingles`: SuperGPQA questions left with fewer than 8 shingles, which cannot be
  flagged.

Selected lines (overlap 0.5 unless stated):

| Cell | AB /226 | AB questions with no row /86 | SG copy /321 | SG changed /220 | `different` /1,186 | Rows flagged | Rows outside labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k8_none` (as written) | 88 | 51 | 269 | 99 | 2 | 541 | 0 |
| `k5_none` | 130 | 37 | 306 | 126 | 4 | 737 | 98 |
| `k5_LM` | 183 | 17 | 300 | 111 | 4 | 954 | 308 |
| `k5_LM` at 0.4 | 192 | 12 | 315 | 153 | 11 | 1,615 | 892 |
| `k5_A` | 183 | 17 | 301 | 112 | 4 | 900 | 250 |
| `k5_A` at 0.4 | 192 | 12 | 317 | 151 | 8 | 1,494 | 773 |
| `k5_AL` | 184 | 16 | 305 | 110 | 4 | 894 | 242 |
| `k5_AL` at 0.4 | 191 | 13 | 317 | 154 | 7 | 1,501 | 786 |

## What was read and what was not

- The rule as written: all 52 SuperGPQA `copy` pairs and all 141 IMO-Bench pairs it misses (main cause in
  `rule_pairs.tsv`); all 87 rows it flags outside the real pairs that were not labelled `different` (53 real, in
  `new_pairs.tsv`; 34 unrelated); the 2 `different` pairs it flags. Of those two, the label of `numina_math`
  `data/train-00002-of-00005.parquet:3091` with `imo-bench-number_theory-097` stands (only a generic frame is
  shared), and `numina_math` `data/train-00002-of-00005.parquet:105505` with SuperGPQA
  `0cc86e0a34584fca8efcc6fcc2945f1e` should be `changed` rather than `different` (the same task with a parameter
  changed); the flag is right there.
- `k5_none` at 0.5: all 98 rows outside labels (16 same question, 27 other numbers or ask, 2 shared template only, 53
  unrelated). `k5_LM` at 0.5: 308 rows outside labels; 58 of them are among the 98 above (24 real), and a seeded 100
  (seed 13172) of the other 250 were read (32, 20, 0, 48). `k5_LM` at 0.4: of the 584 rows outside labels it adds,
  9 are among the 98 (8 real), and a seeded 100 of the other 575 were read (7, 13, 1, 79). By a 95% Wilson interval
  the unread rest holds about 106 to 154 real pairs at 0.5 and 77 to 166 among the rows added at 0.4 (all benchmarks
  together, estimated before the policy benchmarks' pairs among them were read in full below). `N`'s 1 row and `W`'s
  5 rows outside labels: 1 same question, 1 shared template only, 4 unrelated. Each row was read at its best pair
  (the flagged item with the highest overlap).
- The 4 `different` pairs that `k5_none` and `k5_LM` flag at 0.5 (the same 4 in both) were reread: the label stands
  in all 4. Three are rows with `imo-bench-number_theory-097` that share only the frame of counting ordered
  quadruples under a condition; one is a row with SuperGPQA `21ea26a1266b46c09ee82dd10c580751` that shares an
  introductory paragraph and asks something else.
- The policy benchmarks in `k5_LM`: every (row, item) pair it flags at 0.4 or more that no reading above had
  labelled, each pair of a row on its own rather than only the row's best pair. AnswerBench at 0.5: 66 pairs (38
  `copy`, 17 `changed`, 11 `different`); at 0.4 to 0.5: 109 (6, 27, 76). SuperGPQA `policy-2500` at 0.5: 6 (all
  `different`); at 0.4 to 0.5: 29 (1 `copy`, 28 `different`). ProofBench at 0.5: 76; at 0.4 to 0.5: 118 (all
  `different`). Then, for each of the 88 AnswerBench questions that still had no real row and have a row at 0.3 to
  0.4, its best such row: 87 read (3 `copy`, 12 `changed`, 72 `different`), 1 already labelled. Every pair `k5_LM`
  flags at 0.4 or more for these benchmarks is now labelled.
- The numbered cells `A` and `AL`: no pair was read for them; their columns use the labels above. Of the pairs of
  the three policy benchmarks that `k5_A` flags at 0.5 (301 AnswerBench, 28 ProofBench, 45 SuperGPQA `policy-2500`)
  every one carries a label; `k5_AL` at 0.5 flags 295, 30 and 43, of which 2 ProofBench pairs are unread. At 0.4,
  `k5_A` flags 412, 115 and 84, of which 7 AnswerBench and 6 ProofBench pairs are unread, and `k5_AL` flags 414, 128
  and 78, of which 23 AnswerBench and 12 ProofBench pairs are unread. These unread pairs are counted as unread in the
  table above, not as real or `different`. Their `grid.tsv` lines (and those of `k6_A`, `k6_AL`, `k8_A`, `k8_AL`)
  count, like every line there, only the review's labels and the 87 read flags of the rule as written.
- Not read: the SuperGPQA `full-only` pairs of the 150 of the 250 and 475 of the 575 rows above that were outside the
  seeded samples (their pairs with the policy benchmarks are in the reading just above); the rows that any other cell
  flags outside labels, among them 19 AnswerBench and 2 ProofBench pairs that `k5_none` flags at 0.4 to 0.5 and 1
  SuperGPQA `policy-2500` pair that `k5_M` flags at 0.5, and the policy pairs of `k5_A` and `k5_AL` counted as unread
  above; AnswerBench pairs of `k5_LM` at 0.3 to 0.4 other than the
  best rows above; ProofBench and SuperGPQA `policy-2500` pairs below 0.4 (11 ProofBench questions with no real row
  have their best row there); the `different` pairs that other cells flag; the 121 SuperGPQA `changed` pairs the rule
  as written misses (their sizes and overlaps are in `rule_pairs.tsv`, with no cause). Pairs labelled `different`
  earlier were not reread for the policy table, apart from the 4 above. No pair was labelled without being read.

## Limits

- Four math sources against three benchmarks only. The PR also matches against the 1.56M-item Data Kit table and
  other panels, on a training mix that includes non-math sources; neither was measured here.
- Polaris is the public upstream `POLARIS-Project/Polaris-Dataset-53K@296f8e34` (53,291 rows), not the pinned private
  pool that the pipeline reads (51,767 rows), and its text is the raw `problem` field because `main` has no Polaris
  converter.
- Recall is measured against the pairs that were found, and both ways of finding them have a bias. The review missed
  renamed restatements: its candidate list was built from 20-character masked windows, and of the 153 AnswerBench
  pairs in `new_pairs.tsv` 111 were candidates with share under 0.5 and 42 were not candidates; 55 of their 62
  AnswerBench questions have no real pair in the review's `pairs.tsv`. The pairs added here were found by reading
  flags of the cells, mostly `k5_LM`, so they favour those cells. The numbered cells `A` and `AL` were scored with
  those labels only: a pair they flag that `k5_LM` does not flag at 0.4 or more may be unread, and an unread pair is
  counted neither as real nor as `different`. Pairs that neither the review nor a read cell found are not counted
  anywhere.
- `different_of` counts the pairs the review read and labelled `different`, not every pair that is not
  contamination; flags outside labels are judged from the readings and samples above.
- All labels (the review's and the readings here) are one reader's, with no independent second reading.

## Checksums (SHA-256)

- `rule_pairs.tsv`: `20c37b8de460cb09771c5b17ac9fe0793c3d9ce69bd4c6080ba67ece51f2ba71`
- `new_pairs.tsv`: `69306b6bc09dcdcb713a57fa0c2efd8c2616c656b662f70b9d36cc7d446f4a00`
- `policy_questions.tsv`: `76e7512ae495e8e28bd1c05a1fd85baffca5cd40e247a251dda89cd6eb6e2638`
- `grid.tsv`: `5d7ed0605f7b08bd575b487bccfdd9e893c67f7a28bbeb5908808c7cfbb8b79a`
