# The retrieval step of marin #13137 on hand-labelled IMO-Bench and SuperGPQA pairs

A measurement of the retrieval step of the targeted semantic pass proposed in
https://github.com/marin-community/marin/pull/13137 (`experiments/datakit/decontam/encoder/semantic.py`) on the
hand-labelled pairs of `../shingle_rule_13172/`: pairs of a math training task and an eval item that either state the
same problem or were flagged by a shingle rule and read as different problems. It asks how many of the labelled pairs
the retrieval reaches at its two similarity thresholds, and what changes when both sides are embedded a second time
in a view that renames the capital letters inside math. Thank you for the pass; the tables are offered in case they
help its review. The files hold IDs, labels, similarities and short notes, and no problem text. This folder is a
hand-over and is not meant to be merged.

| File | Rows | Content |
| --- | ---: | --- |
| `pairs.tsv` | 1,581 | One line per labelled pair: its label and its similarity as the PR embeds it and in the renamed view. |
| `thresholds.tsv` | 32 | For thresholds 0.60 to 0.90: labelled pairs reached and candidates raised on a task sample, per view. |
| `sample_candidates.tsv` | 704 | Every candidate at 0.78 or more on a sample of 40,000 tasks, per view, with the label on file and what a reader found. |
| `math_name_view.py` | | The renamed view as one function with three checks. |

## Pins

- Code: `semantic.py` at the head of #13137, `4925b814234f1f8fc49c655b60be4cea1615a83a`, imported unchanged. Run
  unchanged: `item_embed_text`, `record_chunks` with its defaults (1,000 characters, stride 500),
  `_DenseEncoder.load` and `embed_numpy` (`BAAI/bge-m3` as `load` fetches it, hub `main` at `5617a9f6`; CLS pooling,
  L2-normalized, 512 tokens for items and 320 for chunks), `select_record_candidates` with its defaults, and the
  module's `RETRIEVE_MIN_SIM` (0.78) and `JUDGE_SIM_GATE` (0.85). The matmul and top-10 lines of `_topk_item_matches`
  were applied to stored vectors.
- Not run: `score-and-gate` (the stage-2 models), the judges, `merge-judged`, and the exclusion of stage-1 pairs. A
  pair at 0.85 or more would enter the judge through the similarity gate; whether a pair between 0.78 and 0.85 would
  enter it through the stage-2 score is not measured.
- Vectors of the labelled pairs (`sim`, `sim_renamed`): the PR's encoder on CPU, where `load` uses float32. The
  float16 path that `load` takes on a GPU was not run.
- Vectors of the task sample, and the columns `sim_hosted` and `sim_hosted_renamed`: a hosted copy of the same
  checkpoint, with a text over the token limit cut by the bge-m3 tokenizer before it is sent. On the 1,864 texts of
  the labelled pairs the cosine between the two vectors of a text is 0.9969 or more (median 1.0000). No pair's
  similarity differs by more than 0.016 between the two, and three pairs fall on different sides of 0.78 or 0.85
  (two at 0.78, one at 0.85; all three as embedded).
- Pairs and labels: `../shingle_rule_13172/rule_pairs.tsv` and `new_pairs.tsv` for the real pairs (`copy`: the task
  states the eval question, renamed or reworded; `changed`: the same problem with other numbers, a specialised or
  generalised parameter, or another ask), with the label definitions of that folder's README. The pairs with status
  `not real` were flagged by a shingle variant and read as a different problem; `unread` pairs were flagged and not
  read. The eval benchmarks are IMO-AnswerBench, IMO-ProofBench and SuperGPQA; as far as
  `experiments/datakit/decontam/prepare_eval_corpus.py` and `pinned_references.py` show, they are not in the Data Kit
  item table, so the tables measure the retrieval on restated math problems and not on production pairs.
- Texts: the eval side is the question, for SuperGPQA with its options as `item_embed_text` renders choices. The
  task side is the task's prompt as the task-curation converters render it (the problem statement; DAPO-Math-17k
  with its instruction wrapper), chunked by `record_chunks`. A pair's similarity is the largest cosine between the
  item and a chunk of the task.

## What the retrieval reaches

Labelled pairs at 0.78 or more and at 0.85 or more (`pairs.tsv`, columns `sim` and `sim_renamed`):

| Pairs | Count | As embedded | Renamed view | Either (0.78 as embedded, or 0.82 renamed) |
| --- | ---: | --- | --- | --- |
| IMO-AnswerBench, `copy` | 81 | 21 / 1 | 73 / 65 | 73 |
| IMO-AnswerBench, `changed` | 296 | 177 / 125 | 219 / 177 | 217 |
| IMO-ProofBench, real | 9 | 9 / 4 | 9 / 4 | 9 |
| SuperGPQA, `copy` | 364 | 346 / 278 | 340 / 270 | 346 |
| SuperGPQA, `changed` | 291 | 187 / 107 | 194 / 109 | 190 |
| Not real: IMO-AnswerBench | 135 | 3 / 1 | 5 / 1 | 3 |
| Not real: IMO-ProofBench | 226 | 65 / 12 | 65 / 12 | 65 |
| Not real: SuperGPQA `policy-2500` | 52 | 0 / 0 | 0 / 0 | 0 |

Of the 81 IMO-AnswerBench `copy` pairs, 80 are noted `renamed` in `../shingle_rule_13172/new_pairs.tsv`: the eval
question gives the points, variables or sets other letters than the training task, in some pairs with a few words
changed as well. The other pair is a verbatim copy at 0.999. The 80 pairs cover 29 eval items, and 70 of the pairs have
a geometry item. As embedded their similarity runs from 0.60 to 0.85 with a median of 0.75: 20 reach 0.78 and none
reaches 0.85. In the renamed view the median is 0.94, 72 reach 0.78 and 64 reach 0.85. The view changes 68 of the 80
pairs. Of the other 12, 4 reach 0.78 as embedded and 8 are reached by neither view.

## The renamed view

`math_name_view.py`: inside math delimiters every capital ASCII letter becomes `A`, `B`, `C`, ... in order of first
appearance over the text; LaTeX command names and the brace argument of `\mathbb`, `\text` and similar commands are
kept; everything else is unchanged. The view is applied to the item after `item_embed_text` and to each chunk after
`record_chunks`. A statement's meaning does not depend on the letters chosen for its points, and the view removes
that choice on both sides before the encoder sees the text.

- It changes 794 of the 2,959 policy items and 8,684 of the 42,783 chunks of the sample below; only a changed text
  needs a second vector.
- Alone it lowers some pairs: 8 real pairs that reach 0.78 as embedded do not reach it renamed. 7 of them have a
  DAPO-Math-17k task (6 SuperGPQA `copy` pairs and one IMO-AnswerBench `changed` pair): the instruction wrapper of
  that source holds a math region that takes the first letter, so the task and the item are numbered differently.
  The eighth moves from 0.7800 to 0.7799. Keeping a pair that reaches the threshold in either view loses none.
- The renamed threshold of 0.82 in the last column was chosen on these pairs: it is the highest step of
  `thresholds.tsv` that still reaches the 73 `copy` pairs. It is a starting point, not a tested setting.
- Two variants were measured and are not in these tables. Renaming small letters as well, tried on 36 pairs,
  puts 8 of the 12 most similar not-real IMO-AnswerBench pairs at 0.78 or more, where capitals alone leave 3.
  Restarting the numbering in every math region (hosted vectors) reaches one more `copy` pair and raises 933
  candidates on the sample where this view raises 513.

## Candidates on a task sample

10,000 tasks drawn from each of the four sources (`numina_math`, `polaris`, `deepscaler`, `dapo_math`; seed 13137)
after the deduplication that `../shingle_rule_13172/README.md` describes, 42,783 chunks, against the 2,959 items of
the three benchmarks (399 IMO-AnswerBench, 60 IMO-ProofBench, the 2,500 SuperGPQA items of the policy sample), with
`select_record_candidates` unchanged and the hosted vectors (`sample_candidates.tsv`, `thresholds.tsv`):

| | Pairs | Tasks | Labelled real | Labelled not real |
| --- | ---: | ---: | ---: | ---: |
| As embedded, 0.78 or more | 191 | 171 | 45 | 9 |
| Renamed view, 0.78 or more | 513 | 411 | 60 | 10 |
| Either (0.78 as embedded, or 0.82 renamed) | 226 | 204 | 62 | 9 |

- As embedded, 136 of the 191 pairs have no label and no flag of the shingle variant with numbered names. The 40
  strongest of them were read: 8 are real (4 `copy`, 4 `changed`; `reading_note` says how each differs) and 32 are
  different problems.
- The renamed view at 0.78 raises 334 pairs that are not candidates as embedded, 294 of them with an
  IMO-AnswerBench geometry item: 18 are labelled real, and the 35 that were read are different problems (the same
  kind of figure with another question). With the renamed threshold at 0.82 it adds 35 pairs to the 191: 17 are
  labelled real, and the other 18 were read and are different problems.
- No task has more than three candidates as embedded or four renamed, so the cut of five per record never applies
  here.

`thresholds.tsv` gives counts for every threshold from 0.60 to 0.90 in steps of 0.02 and both views: the
IMO-AnswerBench `copy` and `changed` pairs reached and the not-real IMO-AnswerBench and IMO-ProofBench pairs reached
(the PR's encoder), and the sample's candidate pairs and tasks (the hosted vectors).

## Columns

`pairs.tsv`: `benchmark_split` (`imo-answerbench/policy`, `imo-proofbench/policy`, `supergpqa/policy-2500`,
`supergpqa/full-only`), `status` (`real`, `not real`, `unread`), `label` (`copy`, `changed`, `different`, or empty),
`shingle_class` (what the rule of #13172 finds: `as written`, `k5_A only` for the variant with 5-token shingles and
numbered names at 0.5, `neither`), `source`, `locator` (the upstream row, as in the other tables), `eval_item`,
`chunks` (chunks of the task), `sim` and `sim_renamed` (the PR's encoder), `sim_hosted` and `sim_hosted_renamed`
(the hosted copy), `item_changed` and `task_changed` (whether the view changes the item and any chunk of the task).

`thresholds.tsv`: `threshold`, `view` (`as embedded`, `renamed`), `ab_copy` (of 81), `ab_changed` (of 296),
`ab_not_real` (of 135), `pb_not_real` (of 226), `sample_pairs`, `sample_tasks`.

`sample_candidates.tsv`: `view`, `source`, `locator`, `eval_item`, `benchmark`, `sim`, `label_on_file` (`real`, `not
real`, `unread`, or `none`), `found_k5_A_0.5`, `also_as_embedded` (whether the pair is also a candidate as embedded),
`reading` and `reading_note` (for the pairs read for this measurement), `reader`.

Similarities are written with six decimals; every count above is the same on the unrounded values.

## Limits

- The stage-2 gate, the judges and the production item table were not part of the measurement.
- The labelled pairs were embedded in float32 on CPU and the sample by a hosted copy of the checkpoint; the float16
  GPU path of the PR was not run.
- The view only acts inside math delimiters; names written in plain text are not renamed.
- The numbering starts at the first capital of the text, so a chunk that begins after other math is numbered
  differently from the item. The DAPO wrapper above is the one case of it on these pairs.
- The readings of candidates are one reader's each (7 pairs were read by two readers, with the same result).
- The sample covers 40,000 of the 831,562 tasks of the four sources.

## Checksums (SHA-256)

- `pairs.tsv`: `0b93eb8c66eda5c0c112cc682b06eb7b75c7ab1ef147fda5d550e2d1211063a6`
- `thresholds.tsv`: `7a28e1b19539148034d1e2da47d95a6d87ef9690097d7b45bc050465e2e1a5b3`
- `sample_candidates.tsv`: `5196e75d569408c064d6b5a2d32a85bd329fb3a04ba9c1e03d7e1cf14836aca0`
- `math_name_view.py`: `dccf05333197867201550afe0b50866689d29b14b8cab114a5149f199895e62f`
