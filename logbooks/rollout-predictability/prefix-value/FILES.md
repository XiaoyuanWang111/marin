# Files to rerun the prefix value measurement from the Hub dataset

The data is `open-athena/mochi-rl-105-loop-judge-rollouts-redacted` at
`2a7d690c8284d96e26424026a074e5279154951b`. Paths are relative to this folder, where the report's Reproduce
commands run; `../shared/` holds the census and build files, which the
[group-predictability analysis](../group-predictability/GROUP_PREDICTABILITY_REPORT.md) uses too. Sizes are in
bytes.

## ../shared/build/ and ../shared/census/

Listed with sizes in [the group-predictability inventory](../group-predictability/FILES.md). This analysis uses
`rollout_labels.py`, `rollout_build.py`, `rollout_extract.py`, `rollout_finalize.py`, `rollout_answers.py`,
`rollout_checks.py` and their outputs, `test_rollout_extract.py`, `hf_file_list_2a7d690c.json` and
`dl_attempts.txt`.

## Scripts (this folder)

| File | Bytes | What it is |
|---|---:|---|
| `p2lib.py` | 28,619 | prefixes, features, pair metrics |
| `p2_plan.py` | 15,097 | stage 1: metadata, pairs, cuts, folds, grader-noise sample, K2 vocabulary |
| `p2_features.py` | 4,696 | stage 2: K1 and K2 features, K3 input texts |
| `p2_embed.py` | 3,387 | K3 embeddings |
| `p2_fit.py` | 13,114 | stage 3: fits, selection, scores |
| `p2_metrics.py` | 26,871 | stage 4: the tables |
| `p2_report.py` | 8,980 | stage 5: headline rows and forecast grades |
| `p2_coef.py` | 5,387 | largest weights of K1 and K2 |
| `p2_eye.py` | 5,860 | prints short fragments for reading by eye (to the work folder only) |
| `p2_eye_counts.py` | 3,219 | counts over the pairs read by eye |
| `p2_tables_md.py` | 10,198 | Markdown tables from the CSV tables |
| `p2_synthetic.py` | 8,446 | planted-signal control |
| `test_p2lib.py` | 10,705 | tests of `p2lib.py` (11 passed) |
| `run_part2.sh` | 3,919 | the order of the stages: `bash run_part2.sh S STAGE` |
| `synthetic_k1k2.csv` | 2,363 | output of `p2_synthetic.py` for K1 and K2 |
| `synthetic_k3.csv` | 1,219 | output of `p2_synthetic.py` for K3 |

## tables/

24 tables, 1,832,501 bytes in all: `a1_own.csv` 59,803; `a2_pooled.csv` 29,379; `a3_ev.csv` 46,744; `a4_length.csv` 5,995; `a5_stated.csv` 8,693; `answer_extraction.csv` 282; `answers.csv` 17,491; `best_choice.json` 380; `coef_k1_agentic.csv` 5,625; `coef_k1_single.csv` 5,773; `coef_k1text_agentic.csv` 4,654; `coef_k2_agentic.csv` 5,793; `coef_k2_single.csv` 5,448; `eye_counts.txt` 1,686; `forecast_grades.csv` 2,760; `grader_noise_marks.csv` 9,027; `grader_noise_sample.csv` 5,800; `headline.csv` 19,891; `hiding.csv` 1,928; `main.csv` 1,012,005; `rules.csv` 47,486; `selection.csv` 8,691; `shuffled.csv` 7,342; `variance.csv` 519,825.

## public/

| File | Bytes | What it is |
|---|---:|---|
| `count_records.py` | 2,703 | counts of records and pairs, from the outputs of `p2_plan.py` |
| `counts.csv` | 3,404 | output of `count_records.py` |
| `check_prompt_twins.py` | 3,095 | exploratory check of prompt texts shared by two task ids |
| `prompt_twins.csv` | 2,794 | output of `check_prompt_twins.py` |

## Run times quoted in the report

One run each, on 2026-12-25, UTC. Steps not listed here were not timed: the shard download, `run_part2.sh stepc`,
`count_records.py`, `check_prompt_twins.py`, `p2_synthetic.py` for K1 and K2, and `test_rollout_extract.py` (28
passed, no time recorded).

| Step | Time | From, to |
|---|---|---|
| `rollout_labels.py` | 1 min 13 s | 10:12:31, 10:13:44 (a rerun, whose output equalled the saved `labels_output.txt`) |
| `rollout_build.py stream` | 55 min 22 s | 06:38:06, 07:33:28 (`../shared/build/build.log`, lines 1 and 597) |
| `rollout_finalize.py` | 8 s | not recorded (on a linked copy of the build) |
| `rollout_answers.py` | 18 min 56 s | 10:13:52, 10:32:48 (a rerun on a linked copy; `answer_offsets.parquet` byte-identical) |
| `rollout_checks.py` | under 2 min | 07:33:45, done by 07:35:41 |
| `run_part2.sh plan` | under 6 min | from 07:34; the next stage started at 07:39:28 |
| `run_part2.sh features` | 27 min 8 s | 07:39:28, 08:06:36 |
| `run_part2.sh lanes` | 83 min 41 s | 08:07:01, 09:30:42 |
| `p2_synthetic.py`, K3 | about 8 min | 06:41, 06:49 |
| `test_p2lib.py` | 11 passed in 4.13 s | rerun at 09:38 |

## Tables that hold text from rollouts

- `tables/grader_noise_marks.csv` (80 rows: family, item, rollout id, mark, note). The notes are short answer values
  and paraphrases of at most 100 characters, such as "45 degrees against passing pi/4". The rollout ids are the
  dataset's own 32-hex `rollout_id` values.
- `tables/grader_noise_sample.csv` (80 rows: family, rollout id, draw time, number of candidates).
- `tables/coef_k1_agentic.csv`, `coef_k1_single.csv`, `coef_k1text_agentic.csv`: feature names and weights only.
- `tables/coef_k2_agentic.csv`, `coef_k2_single.csv` (50 rows each): each hashed bucket is named by its most frequent
  string, at most 16 characters (word n-grams such as `model:me check`, character 4-grams such as `char4:'Wait'`).

## Not in this archive

- The attempt shards and conversation files: they are the Hub dataset at the pinned revision. The work folder of the
  stages (`WORK/part2/full`: plan, features, scores, embeddings) and the fragments printed for reading by eye are not
  stored.
- One step of the original `run_part2.sh` read label lists of another analysis, which are not public; that step, its
  script and its three tables are left out, and `p2_tables_md.py` no longer prints the two tables that used them. No
  number of the report comes from them.
- The scripts here are the ones that wrote the tables, with comments cleaned and the build scripts renamed. They were
  not rerun after that; their unit tests were.
