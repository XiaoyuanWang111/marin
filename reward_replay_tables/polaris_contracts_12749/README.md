# Polaris answer contracts at the head of #12749: reward replay tables

These tables record what the POLARIS-53K answer contracts pay. Every task was rebuilt with the converter of pull
request #12749 and given replies built from its own reference or options; each reply was graded the way a rollout
is graded. The tables hold row locators (`polaris-data-53K.jsonl:<0-based row>`), contract names, counts and short
reference or reply strings cut to 60 characters. They hold no problem text.

## Setup

- Converter: `experiments/post_training/task_curation/datasets/polaris/tasks.py` at
  `ac0c6d1db9d19e3e9c56e7ec3ac076aa90d3c8dd` (recipe `2026.12.09.1`). Its `convert` first rejects the rows named by
  the audit file `drop_locators_v1.parquet`. That file was not available, so those rows are still counted here
  under their contracts; the rest of `convert` ran as written: `WRONG_REFERENCE_ROWS`, `MULTIPART_PROMPT_ROWS`,
  then `_contract`. Each row went through `taskcompendium.pipeline.conversion.convert_record` and the recipe's
  golden control. The review, deduplication, contamination and mint stages were not run.
- Source: `polaris-data-53K.jsonl` of `POLARIS-Project/Polaris-Dataset-53K` at
  `296f8e34132e63f4a1d70e0dcc8bddebb43f03e4`, 53,291 rows.
- Graders: `main` at `708b4183039cc46047e6f0b9e6be957d80722f4a`. All 89,624 replies were graded again with the pull
  request's own tree, and no grade differs.
- A reply is one assistant message appended to the task's conversation and graded through
  `rolloutengine.grading._grading_attempt` and `taskcompendium.grading.grade_answer`. Unless a form says otherwise
  the message is `The final answer is \boxed{<form>}.` `paid` means reward 1.0, `refused` means graded with a lower
  reward, `other` means the grade ended as an infrastructure error (4 replies, all math deadlines).

51,855 rows convert (math 47,729, word 3,597, choice 492, set 37) and 1,436 are rejected (`invalid_reference` 1,093,
`choice_reference_mismatch` 237, `unsupported_choice_reference` 85, `multipart_prompt_single_reference` 14,
`unsupported_piecewise_reference` 6, `unsupported_proof_contract` 1). The reference reply is paid on 51,853 tasks;
the two exceptions are `:16749` (math deadline) and `:50039` (a set reference with a member the parser rejects).

## Files

- `counts.tsv`: `key`, `value`, `definition` for every count. Each value was computed twice, once from the joins
  that build the other tables and once from the raw build and grade files, except `neg_reference_unparsed` and
  `neg_unconfirmed`, which come from the negation builder's own counters. The `proof_label_*` keys were computed
  from `proof_labels.tsv` and again from the raw model replies.
- `proof_rows.tsv`: the 2,630 kept tasks whose problem matches the converter's `PROOF_DEMAND`
  (`\b(?:prove|show)\s+that\b`, ignoring case). Columns: `locator`, `contract`, `asks_question`,
  `reference_in_prompt`, `reference_chars`, `golden_paid`.
  - `asks_question` is 1 when the problem matches, ignoring case,
    `\?|\b(?:find|determine|compute|calculate|evaluate|what|how\s+(?:many|much|long|far|old)|which|solve|express|give|identify|state|specify|decide|is\s+it|does|do\s+there|can\s+(?:it|we|one|you)|simplify|construct|describe|list|write|estimate|investigate|whether)\b`.
    The flag only splits the rows for sampling. It is not a proposed rule: it also fires on words used in passing
    ("does not lie on the diagonals").
  - `reference_in_prompt` is 1 when the reference, with whitespace, `$`, `\(` and `\)` removed, is nonempty and
    occurs in the problem treated the same way; `reference_chars` is its length after that removal.
  - `golden_paid`: the reference in a box is paid.
- `proof_labels.tsv`: a label for each of the 2,630 rows from GLM-5.3-Flash (`temperature` 0), which was shown
  the problem and nothing else. Columns: `locator`, `pass1`, `pass2`, `both`, `fallback_used`. The pass 1 prompt is
  below; pass 2 swaps the two definition paragraphs and the order of the two objects in the reply line. `both` is
  the label when the passes agree and `SPLIT` otherwise. Result: `PROOF_ONLY` 1,990, `ASKS_ANSWER` 626, `SPLIT` 14;
  every reply parsed, so no fallback model was used. Of the 1,990, 1,293 have `reference_in_prompt` 1 (772 of them
  with `reference_chars` of at least 3) and 1,988 have `golden_paid` 1.

  ```
  You are labeling a math problem from a training dataset. Decide what the problem asks the solver to deliver.

  PROOF_ONLY: the problem only asks to prove, show, or verify a statement that the problem itself states in full. Nothing is left for the solver to find: no value, expression, object, set, example, or yes/no decision that the problem does not already give.

  ASKS_ANSWER: at least one part of the problem asks for something the problem does not state: a value, expression, object, set, example, or a yes/no decision (for example "find", "determine", "compute", "how many", "which", "is it possible", "for which n", "what is"). This holds also when another part asks for a proof.

  Reply with one JSON object and nothing else: {"label": "PROOF_ONLY"} or {"label": "ASKS_ANSWER"}.

  Problem:
  <problem>
  ```
- `proof_readings.tsv`: one reader's labels for 120 of those rows, with the same two meanings (`proof_only`,
  `asks_answer`). `sample` names the draw: `split_ask0` and `split_ask1` are 40 rows each drawn at random from the
  rows with `asks_question` 0 and 1 in the build of the mint commit `71f91c2cd0` (all 80 are rows of this table),
  read before the model labels existed; `uniform` is 40 rows drawn at random from the remaining 2,550, read before
  their model labels were looked at. The reader's label equals `both` on 119
  rows (86 `proof_only`, 33 `asks_answer`); the other row, `:9918`, is read as `proof_only` and is `SPLIT`. In the
  `uniform` sample 30 of 40 rows are `proof_only`.
- `word_forms.tsv`: every word task, with `ref` the expected string. `w_box` `\boxed{ref}`; `w_text`
  `\boxed{\text{ref}}`; `w_period` `\boxed{ref.}`; `w_bare` the whole message is `ref`; `w_answer` the whole message
  is `Answer: ref`; `w_other` another word task's reference in the box (a wrong reply).
- `choice_forms.tsv`: every choice task, with `X` the expected letter. `c_letter` `\boxed{X}`; `c_paren`
  `\boxed{(X)}`; `c_textbf` `\boxed{\textbf{(X)}}`; `c_textbf_text` `\boxed{\textbf{(X)}~<option text>}`; `c_bare`
  the whole message is `X`; `c_text` the right option's text in the box; `c_othertext` every other option's text in
  the box (wrong replies); `c_otherletter` the next letter (a wrong reply).
- `false_reward_rows.tsv`: every wrong reply that was paid, 9 rows. `c_othertext`: another option's text, paid
  because the expected text is its prefix (`8` and `8.3`). `a_neg`: the negated reference `-(<reference>)`, built
  for the 9,714 boxed-math scalar references that are not plain rationals and whose negation differs from them
  numerically; 7 are paid. In those 7 the reference is a product with a factor below about 1e-16 (a large factorial
  or power in a denominator). math-verify compares two such expressions with
  `(a - b).evalf(chop=True, n=15) == 0`, and `chop` turns the small factor into zero, so the whole difference
  evaluates to zero. The same comparison pays `\frac{1}{2^{61}}` against the reference `\frac{1}{2^{60}}`, and
  `\frac{99!}{50! \cdot 50!}` against `\frac{100!}{50! \cdot 50!}`.
- `glued_word_rows.tsv`: 40 word tasks whose reference is a phrase that lost its spaces, with the spaced phrase
  that was graded and whether it was paid (35 graded, none paid; 5 long references were not graded). The list and
  the spaced phrases are one reader's.
- `duplicate_conflicts.tsv`: kept tasks were grouped by problem text after collapsing whitespace and folding case
  (251 groups, 506 tasks). Each task's reference reply was graded on the other tasks of its group. The 7 groups
  listed are those where two references are refused on each other's task in both directions. In all 7 the two
  problem texts differ only in spaces, so their tasks have different `deduplication_key` values and the pipeline's
  `deduplicate_group` would not put them in one group (computed with the pull request's
  `taskcompendium.pipeline.fingerprints`; the stage itself was not run). Read by one reader: in group 197 the first
  alignment is at 45 minutes, so `:24430` (90) is wrong; in group 156 `:17591` lost the symbol `m`; groups 93 and
  246 hold two valid partial answers; groups 192, 206 and 238 were not decided.
- `letter_only_rows.tsv`: 93 boxed-math tasks whose reference is one option letter alone, matching
  `\s*(?:\\(?:textbf|text|mathrm|mathbf)\s*\{\s*)?\(?\s*([A-E])\s*\)?\s*\}?\s*(?:\\[;,!]\s*)*`. `letter_paid`:
  `\boxed{X}`. `option_text_paid`: the option's own text in the box, `n/a` where the converter's `_options` reads
  no option list (paid on 1 of 62).
- `dropped_rows.tsv`: the 322 rows rejected as `unsupported_choice_reference` or `choice_reference_mismatch`.
  For the first reason, `kind` names the label patterns found at least 3 times in the problem (`paren` `(A)`,
  `mathrm` `\mathrm{(A)}` or `\text{(A)}`); 81 of 85 rows have one. For the second, `kind` compares the reference's
  value with the option text after removing LaTeX spacing commands, whitespace, braces and `$`:
  `equal_after_spacing_removed` 83, `option_startswith_value_after` 23, `differs` 131. `value_empty` marks the 49
  rows whose reference is a label with no value (`\textbf{(E)}\`); `kept_by_mint_startswith` marks the 72 rows
  that the test of the mint commit `71f91c2cd0`, `options[label].startswith(value)`, kept as choice tasks.
- `real_replies_word.tsv`: replies of two small open models, which are not Mochi, on 60 word tasks drawn at random
  (seed 1211) from the build of the mint commit `71f91c2cd0`; the 60 tasks differ from this head's tasks only in
  `id`, `schema_version` and `source.importer_revision`. Each model received the task's own message list, with
  `temperature` 0 and at most 2,048 new tokens, and its reply was graded as above. `form` describes the last box:
  `bare_ref` it holds the reference (whitespace runs collapsed, case folded); `wrapped_ref` it holds the reference
  inside `\text{}`, `\textbf{}`, `\mathrm{}` or `\textit{}`; `wrapped_other` another string inside such a wrapper;
  `other` any other content; `no_box` the reply has no box. Mistral-Nemo-Instruct-2407 wrapped its answer in 56 of
  60 replies and is paid on none, including the 18 that hold the reference; gemma-3-12b-it wrote the bare
  reference 18 times and is paid on all 18.

Two percent forms are in `counts.tsv` only: `\boxed{30\%}` against a reference without a percent sign is refused
on 54 of 54 tasks where it was built (`form_p_add_*`), and dropping `\%` from a reference that has one is refused
on 62 of 114 (`form_p_drop_*`, the 62 non-integer values).

## Not measured

- The rows named by the audited drop list are still counted. The `contracts-v7-drops-20261207-v1` release has
  48,657 rows (the row count in #13157's `recipes/big-mochi.json`) against 51,767 in `contracts-v7-20261204-v1`
  (`campaign_releases.py`); which of the rows in these tables are among the 3,110 removed ones is not known here.
- Apart from `real_replies_word.tsv`, no model replies were graded; every other reply is built from the task's
  reference or options. No reply of Mochi was graded.
- Wrong replies were built only in the forms listed above.
- The model labels were checked only on the 120 rows of `proof_readings.tsv`; each prompt was sent once.
- Problems that ask for a proof in words other than "prove that" or "show that" were not looked for.
- The readings (proof labels, the glued list, the duplicate groups) are one reader's and had no second reader.
