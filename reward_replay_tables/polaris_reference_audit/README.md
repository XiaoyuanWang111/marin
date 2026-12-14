# Polaris rows whose reference public strong-model solutions contradict

Rows of `POLARIS-Project/Polaris-Dataset-53K` at revision `296f8e34132e63f4a1d70e0dcc8bddebb43f03e4`, named by
locator (`polaris-data-53K.jsonl:<0-based row>`), whose reference answer is wrong, incomplete or malformed according
to public solutions and independent references of the same problem, graded with the run's own grader.

This is the second version of the tables. The first version (1,435 rows) is at commit
`8de0b9cac6c5f4614ae9374d38dc1301a5f67a4d`. What changed is in the last section.

## How the rows were found

1. Every row was converted with the Polaris converter at #12749's head (`685f56ffd`), without the audited drop
   list (it is not public): 51,855 tasks.
2. Each task was matched to the same problem in public sets (exact normalized text, or a near-duplicate with the
   same multiset of numbers). DeepSeek-R1 solutions come from OpenR1-Math-220k, DeepMath-103K, OpenThoughts-114k and
   OpenR1-Math-Raw (`8d393c2b3e26e522ba5a9f57ded43211a55e65c7`); QwQ-32B solutions from NuminaMath-QwQ-CoT-5M
   (`ba3b9e4083982f67a2140bddb098d9e6678cbf77`); independent references from OpenR1 `answer`, DeepMath
   `final_answer` and NuminaMath-1.5 `answer`. Of 40 near-duplicate pairs read per set, the same problem was found
   in 37 (the first four sets together), 39 (OpenR1-Math-Raw) and 33 (NuminaMath-QwQ-CoT-5M).
3. 36,897 tasks (71.2%) have at least one complete DeepSeek-R1 solution, and 41,294 (79.6%) have one from either
   solver. The figures are over all converted rows; which of them a given lock holds cannot be told from here.
4. Each solution's final boxed answer and each independent reference were graded against the task with verifyit
   through TaskCompendium, as a rollout is.
5. Rows were flagged by the written rules below. Samples of every class were then read row by row against the
   problem, and checked by computation where a value could be computed.

## Classes of `candidates.tsv` (2,277 rows; a row can fall in several)

"Sample" is the random sample drawn when the class was first built: for the rows of the first version, 25 of that
version's rows; for added rows, 25 of the rows that entered (all of them where fewer entered).

| class | rule | rows | sample, first version | sample, added rows |
|---|---|---:|---:|---:|
| `several_final_answers` | at least 2 DeepSeek-R1 solutions close with 2 or more distinct boxed answers, and the key equals exactly one of them (the solutions may have been paid) | 1,636 | 24 of 25 | 23 of 25 |
| `several_final_answers_qwq` | the same, seen only when QwQ-32B solutions are counted | 258 | | 25 of 25 |
| `several_final_answers_1_solution` | 1 such DeepSeek-R1 solution, and an independent reference that holds several parts of which the key is one | 23 | 23 of 25 | |
| `several_final_answers_1_solution_qwq` | the same with 1 QwQ-32B solution | 2 | | 1 of 1 |
| `several_values` | no solution or no independent reference is paid, and an independent reference lists the solutions' answer and the key as separate parts, or the key is one part of the answer | 311 | 25 of 25 | |
| `several_values_qwq` | the same, seen only when QwQ-32B solutions are counted | 64 | | 23 of 25 |
| `key_is_prefix` | the key is a strict prefix of every independent reference (`M` for `M \geq 2`, `-2` for `-2, 8`), and the grader refuses that reference | 207 | see below | |
| `other_answer_3_solutions` | at least 3 DeepSeek-R1 solutions, none paid, agree (share >= 0.75) on another answer, and an independent reference agrees with them or none exists | 308 | 21 of 25 | 15 of 17 |
| `other_answer_2_solutions` | 2 unpaid DeepSeek-R1 solutions and an independent reference agree on another answer | 23 | 23 of 25 | |
| `other_answer_1_solution` | 1 unpaid DeepSeek-R1 solution and an unpaid independent reference agree on another answer | 18 | 23 of 25 | |
| `option_label_in_key` | math-contract key with an option label glued to its value (`95\textbf{(E)}`, `(C)\frac{25}{4}`) | 43 | 24 of 25 | |

The closing section of a solution is the text after its last "Final Answer" heading, or else the paragraph that holds
its last box. A key that holds every boxed value (`4;8`, a tuple) is not flagged. Classes of added rows whose sample
fell below 20 of 25 are not in the file: added `several_values` (8 of 12), added `other_answer_2_solutions` (4 of
7) and `other_answer_1_solution` (0 of 7), and wrong-value classes that rest on QwQ-32B solutions alone (15 of 25).
`precision.tsv` has every count with its interval, the later re-readings included.

**`key_is_prefix` should not be used on its own.** Of its 230 rows in the first version, 190 are also in a
several-answers or several-values class and 6 in an `other_answer_*` class. The 34 rows that no other class flagged
were all read afterwards: 11 are defects, 18
have a right key (the longer public reference is wrong, as on `:34021`, or only adds words or a unit), and 5 are
unclear. The 11 stay in `candidates.tsv`; the other 23 are in `withdrawn.tsv`.

Columns: `change` is `posted` for a row of the first version, `added` for a row that entered under the same rules
once OpenR1-Math-Raw's solutions were counted, and `added_second_solver` for a row that only the QwQ-32B solutions
flag. `r1_solutions`, `r1_paid`, `qwq_solutions` and `qwq_paid` count each solver's complete boxed solutions and how
many of them the grader pays under the key. `read_label` and `read_note` are filled for the 305 rows that were read
and found to be defects; no row read as not a defect or as unclear is in the file.

## `withdrawn.tsv` (49 rows of the first version)

Rows of the first version that a reading found not to be defects (37) or unclear (12): the 23 `key_is_prefix` rows
above; 10 rows that the first version already carried with that label; and 16 rows (15 of the
`other_answer_*` classes, 1 of `several_values`) read after the added solutions were paid under the key or moved the
solvers' majority.
Typical cases: the question asks for a derived quantity (`p+q`) and the earlier solutions boxed the underlying
value; the earlier solutions answered a near-duplicate problem; the solvers were wrong and the key right.

## Reviewing the wrong-value rows

For rows that only `other_answer_*` classes flag (228 rows), the solver counts order the review:

| evidence now | rows | read (withdrawn rows included) | defects |
|---|---:|---:|---:|
| no solution of either solver is paid, and at least 2 QwQ-32B solutions exist | 108 | 43 | 40 |
| no QwQ-32B solution exists, and no DeepSeek-R1 solution is paid | 68 | 19 | 16 |
| at least one solution of either solver is paid under the key | 45 | 38 | 23 |
| other | 7 | 3 | 1 |

The readings in this table are not a random sample: rows that the added solutions contradicted were read on
purpose, so the third line is read far more densely than the first two.

## `proof_pattern_overlap.tsv` (202 rows)

Rows that meet the rules but match the converter's `PROOF_DEMAND` rule, kept apart since #13265 already excludes
proof requests.

## `figure_dependent.tsv` (1,427 rows, not part of the list above; unchanged from the first version)

Rows whose prompt holds an image link (322), or refers to a figure in words without drawing code (1,105). Of the 25
rows read from each group, 12 and 10 cannot be answered from the text; 3 more in each group are ambiguous, and
the rest describe the figure fully in words. The rows are candidates to check, not exclusions. Most have a paid
public solution, which does not settle the question: the matched public problem may describe the figure, or the
solver may know the problem.

## Limits

- Recall is limited. Of 14 rows reported from rollout readings on #13265 and #13276 that could be located here by
  their text, `candidates.tsv` holds 3 (`:35337`, `:46033`, and now `:33113`) and `figure_dependent.tsv` holds 3
  (`:19960`, `:45164`, `:52603`). Wrong values that a public reference repeats are missed by design: on `:5733` and
  `:23101` every solution of both solvers gives the answer reported on #13265, but a rule for that case (both
  solvers agree on another answer, whatever the references say) reached only 19 defects in 30 rows read, because
  it also catches answers the grader refuses for their form (an option letter for the option's value, a percent
  sign), so it is not in the file. A row's absence from the list says nothing about it.
- Which rows are already among the 3,110 rows the pinned v7-drops release removed could not be checked, since that
  table is not public. Rows are named by source locator, not by task id, because the release's task ids depend on
  the conversion commit.
- Each read row had one reader; there was no independent review. Notes say where a value was computed and where it
  was not.

## What changed since the first version

- Evidence: DeepSeek-R1 solutions from OpenR1-Math-Raw (2,451 more tasks with a solution, and more solutions on
  tasks that had few) and QwQ-32B solutions from NuminaMath-QwQ-CoT-5M.
- 594 rows added under the unchanged rules (580 of them in `several_final_answers`), and 297 rows added that only
  the QwQ-32B solutions flag, all in several-answers or several-values classes.
- 49 rows withdrawn (see above); 1,386 of the 1,435 rows stay.
- The several-answers and several-values classes together hold 1,992 rows now (1,095 in the first version).
