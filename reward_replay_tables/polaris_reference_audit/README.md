# Polaris rows whose reference public strong-model solutions contradict

Rows of `POLARIS-Project/Polaris-Dataset-53K` at revision `296f8e34132e63f4a1d70e0dcc8bddebb43f03e4`, named by
locator (`polaris-data-53K.jsonl:<0-based row>`), whose reference answer is wrong, incomplete or malformed according
to public strong-model solutions and independent references of the same problem, graded with the run's own grader.

## How the rows were found

1. Every row was converted with the Polaris converter at #12749's head (`685f56ffd`), without the audited drop
   list (it is not public): 51,855 tasks.
2. Each task was matched to the same problem in NuminaMath-1.5, OpenR1-Math-220k, DeepMath-103K and
   OpenThoughts-114k (exact normalized text, or a near-duplicate with the same multiset of numbers; 37 of 40
   near-duplicate pairs read row by row were the same problem). 34,446 tasks (66.4%) have at least one complete
   strong-model solution (the DeepSeek-R1 generations shipped with OpenR1-Math-220k, DeepMath-103K and
   OpenThoughts-114k); 29,188 have an independent reference (OpenR1 `answer`, DeepMath `final_answer`,
   NuminaMath-1.5 `answer`).
3. Each solution's final boxed answer and each independent reference were graded against the task with verifyit
   through TaskCompendium, as a rollout is. `main` at `95314059c` grades these replies exactly as #12749's head does.
4. Rows were flagged by the written rules below. 25 rows of every class were then read row by row against the
   problem, and checked by computation where a value could be computed.

## Classes of `candidates.tsv` (1,435 rows; a row can fall in several)

| class | rule | rows | read | defects | Wilson 95% |
|---|---|---:|---:|---:|---|
| `several_final_answers` | at least 2 solutions close with 2 or more distinct boxed answers, and the key equals exactly one of them (the solutions may have been paid) | 1,012 | 25 | 24 | 0.80-0.99 |
| `several_final_answers_1_solution` | 1 such solution, and an independent reference that holds several parts of which the key is one | 47 | 25 | 23 | 0.75-0.98 |
| `several_values` | no solution or no independent reference is paid, and an independent reference lists the solutions' answer and the key as separate parts, or the key is one part of the answer | 334 | 25 | 25 | 0.87-1.00 |
| `key_is_prefix` | the key is a strict prefix of every independent reference (`M` for `M \geq 2`, `-2` for `-2, 8`), and the grader refuses that reference | 230 | 22 | 22 | 0.85-1.00 |
| `other_answer_3_solutions` | at least 3 solutions, none paid, agree (share >= 0.75) on another answer, and an independent reference agrees with them or none exists | 230 | 25 | 21 | 0.65-0.94 |
| `other_answer_2_solutions` | 2 unpaid solutions and an independent reference agree on another answer | 102 | 25 | 23 | 0.75-0.98 |
| `other_answer_1_solution` | 1 unpaid solution and an unpaid independent reference agree on another answer | 33 | 25 | 23 | 0.75-0.98 |
| `option_label_in_key` | math-contract key with an option label glued to its value (`95\textbf{(E)}`, `(C)\frac{25}{4}`); the bare value is refused on 43 of 44 | 44 | 25 | 24 | 0.80-0.99 |

The closing section of a solution is the text after its last "Final Answer" heading, or else the paragraph that holds
its last box. A key that holds every boxed value (`4;8`, a tuple) is not flagged. `key_is_prefix` first held 25
read rows; in 3 of them the grader pays the independent reference (a unit added, or a restated claim), and 2 of those
were not defects, so rows of that kind were taken out of the class.

182 rows of `candidates.tsv` were read, and 172 are defects (`read_label`, `read_note`): mostly several values or
parts with a one-part key, then wrong values (for example `:20105` and `:33547`, checked by enumeration), malformed
keys, and a few bundled or ill-posed problems. The 9 read as not defects stay in the file with their label (3 false
matches, 3 final asks rephrased so that the key is right, 2 rows where the public reference is the wrong one, 1 glued
option label whose value is still paid), and 1 is ambiguous.

115 more rows meet the rules but match the converter's `PROOF_DEMAND` rule; they are in
`proof_pattern_overlap.tsv`, since #13265 already excludes proof requests.

## `figure_dependent.tsv` (1,427 rows, not part of the list above)

Rows whose prompt holds an image link (322), or refers to a figure in words without drawing code (1,105). Of the 25
rows read from each group, 12 and 10 cannot be answered from the text; 3 more in each group are ambiguous, and
the rest describe the figure fully in words. The rows are candidates to check, not exclusions. Most have a paid
public solution, which does not settle the question: the matched public problem may describe the figure, or the
solver may know the problem.

## Limits

- Recall is limited. Of 14 rows reported from rollout readings on #13265 and #13276 that could be located here by
  their text, `candidates.tsv` holds 2 (`:35337`, `:46033`) and `figure_dependent.tsv` holds 3 (`:19960`, `:45164`,
  `:52603`). Of the other 9, 7 have no public strong-model solution. A row's absence from the list says nothing
  about it.
- Which rows are already among the 3,110 rows the pinned v7-drops release removed could not be checked, since that
  table is not public. Rows are named by source locator, not by task id, because the release's task ids depend on
  the conversion commit.
- Each read row had one reader; there was no independent review. Notes say where a value was computed and where it
  was not.
