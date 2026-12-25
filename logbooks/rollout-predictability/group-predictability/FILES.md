# Files behind the group-predictability report

The files behind [the report](GROUP_PREDICTABILITY_REPORT.md) and [its definitions](DEFINITIONS.md). Paths are
relative to this folder; `../shared/` holds the census and build files, which the
[prefix-value analysis](../prefix-value/PREFIX_VALUE_REPORT.md) uses too. Sizes are in bytes.

## ../shared/census/

| File | Bytes | What it is |
|---|---:|---|
| `hf_file_list_2a7d690c.json` | 174,513 | repository, commit, path, size and sha256 of all 888 files of the dataset at the pinned revision; the build's file list |
| `dl_attempts.txt` | 4,519 | size and path of the 42 attempt tables |
| `dl_attempts.sh` | 751 | downloads the 42 attempt tables under flat names: `bash dl_attempts.sh DEST dl_attempts.txt` (it checks sizes, not sha256) |

## ../shared/build/

| File | Bytes | What it is |
|---|---:|---|
| `rollout_extract.py` | 16,466 | pure extraction functions: labels, families, segments, cuts, secret masking |
| `rollout_labels.py` | 8,409 | label table of all attempt rows from the 42 attempt tables; prints `labels_output.txt` |
| `rollout_build.py` | 20,694 | streams the 595 conversation files (download, size and sha256 check, delete), writes `rollouts/`, `prompt_parts/` and the ledger |
| `rollout_finalize.py` | 3,988 | `prompts.parquet`, `prompt_variants.parquet` and the sha256 list of the outputs |
| `rollout_answers.py` | 5,628 | alternative final-answer cuts for the single-answer families; prints `answers_output.txt` |
| `rollout_checks.py` | 10,354 | coverage and pair checks; prints `checks_output.txt` |
| `rollout_tokcheck.py` | 5,869 | the pinned tokenizer against the token ids the records carry; not needed to rerun |
| `test_rollout_extract.py` | 10,007 | tests of `rollout_extract.py` on synthetic records (28 passed) |
| `build.log` | 119,662 | log of the stream; its first and last lines time the build (`workers=3` counts processes) |
| `ledger.jsonl` | 294,369 | one line per conversation file: path, size, sha256, rows |
| `outputs_sha256.txt` | 231,157 | sha256 of every build output, so that a rebuild can be checked |
| `labels_output.txt` | 13,324 | output of `rollout_labels.py` |
| `checks_output.txt` | 21,946 | output of `rollout_checks.py` |
| `answers_output.txt` | 2,220 | output of `rollout_answers.py` |

The build's outputs (rollout records with conversation text, prompt tables) are not in this archive; they are
rebuilt from the Hub dataset, and `outputs_sha256.txt` checks the rebuild. The tokenizer is `tokenizer.json` of
`marin-community/marin-tokenizer-tools` at revision `3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`, sha256
`6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45`. The build scripts ran under other file names; the
copies here were renamed, with their imports and usage lines changed to match, and their comments were cleaned. One
heading of `labels_output.txt` (line 161) was reworded with the matching line of `rollout_labels.py`; no number
changed.

## part1/

| File | Bytes | What it is |
|---|---:|---|
| `part1_lib.py` | 13,605 | shared definitions: families, subtypes, splits, AUC, bootstrap |
| `extract_attempts.py` | 3,425 | slim attempt table with labels |
| `step_a.py` | 19,939 | labels, eligible groups, families, persistence, splits, screen |
| `step_a2.py` | 25,341 | shares comparable with #13681, cross-run reliability, oracle, yardstick |
| `step_a3_decay.py` | 3,805 | decay of a step-1 screen by cap, with the matched reference |
| `step_a4_crossrun.py` | 13,867 | cross-run tables by what differs between runs; run provenance and prompt identity |
| `step_a5_screen_yield.py` | 11,333 | cross-run yield of a k-attempt screen; dropped tasks later |
| `step_a6_variance.py` | 4,231 | variance split: family, task inside family, draw |
| `build_run_prompts.py` | 2,654 | per-run prompt keys and token counts (no text) |
| `embed_prompts.py` | 2,330 | frozen prompt embeddings at the pinned revision |
| `step_b.py` | 35,333 | prompt predictors on both splits, controls |
| `grade_part1.py` | 4,583 | grades the forecast rows |
| `report_part1.py` | 7,432 | renders the prompt-model tables as Markdown |
| `test_part1.py` | 14,196 | 16 tests, the synthetic checks among them |

## part1/tables/

60 tables, 773,713 bytes in all; their longest text cells are family names, run names and task ids of the public dataset:
`coverage_S1.csv` 523; `coverage_S2.csv` 352; `cross_run_by_factor.csv` 13,374; `cross_run_reliability.csv` 6,382; `family_by_arm.csv` 832; `family_by_stepbin_groups.csv` 708; `family_by_stepbin_mixed_share.csv` 1,407; `family_table.csv` 1,382; `forecast_grades.csv` 1,252; `label_vs_reward_by_arm.csv` 166; `length_terciles_S1.csv` 11,282; `length_terciles_S2.csv` 9,056; `oracle_ceiling.csv` 2,249; `pass_rate_correlations_S1.csv` 4,831; `pass_rate_correlations_S2.csv` 3,905; `pass_rate_r2_S1.csv` 30,287; `pass_rate_r2_S2.csv` 11,832; `persistence_auc.csv` 2,918; `persistence_pairs.csv` 191,560; `persistence_ratios.csv` 5,107; `prompt_identity_by_family.csv` 624; `prompt_models.csv` 47,361; `prompt_models_shuffled.csv` 25,845; `prompt_models_shuffled_seed1.csv` 25,845; `prompt_models_shuffled_seed2.csv` 25,845; `prompt_models_shuffled_seed3.csv` 25,845; `prompt_models_shuffled_seed4.csv` 25,845; `reliability_pooled.csv` 13,798; `reliability_pooled_shuffled.csv` 6,100; `reliability_pooled_shuffled_seed1.csv` 5,955; `reliability_pooled_shuffled_seed2.csv` 6,265; `reliability_pooled_shuffled_seed3.csv` 6,243; `reliability_pooled_shuffled_seed4.csv` 6,143; `retest_control_vs_treatment_at_step_1.csv` 606; `retest_same_run_same_step.csv` 353; `run_caps.csv` 1,896; `run_provenance.csv` 4,939; `runs_step_structure.csv` 2,540; `screen_class_given_class_k8.csv` 6,247; `screen_decay.csv` 5,126; `screen_decay_by_cap_matched.csv` 2,073; `screen_decay_by_family.csv` 25,926; `screen_dropped_over_time.csv` 11,317; `screen_later_groups.csv` 34,441; `screen_table.csv` 9,206; `screen_yield_k_attempts.csv` 16,823; `solver_subtypes.csv` 2,109; `split_s1_folds.csv` 1,375; `split_s2.csv` 781; `tasks_with_step1_group_by_family_run.csv` 2,767; `upstream_first_appearance.csv` 1,184; `upstream_state_shares_family.csv` 929; `upstream_state_shares_family_stepbin.csv` 5,549; `upstream_state_shares_pooled_stepbin.csv` 517; `variance_family_task_draw.csv` 2,839; `yardstick_compare_S1.csv` 19,562; `yardstick_compare_S2.csv` 16,170; `yardstick_k_attempts.csv` 6,414; `yield_at_screen_share_S1.csv` 47,932; `yield_at_screen_share_S2.csv` 22,973.

## checks/

| File | Bytes | What it is |
|---|---:|---|
| `token_shares.py` | 3,218 | token shares by group class; writes `token_shares.csv`, the table of (e) |
| `curve_calibration.py` | 3,975 | `group_informative_curve` against the measured share; writes `curve_calibration.csv`, the table of (d) |
| `screen_group_ids.py` | 1,033 | the screen group of every (run, task), from the reproduction script's functions |
| `token_screen.py` | 5,509 | the cross-run screen counted in tokens; writes `token_screen.csv`, the table of (e) |
| `screen_economics.py` | 3,395 | rollouts per informative group under four rules; writes `screen_economics.csv`, the table of (f) |
| `token_shares.csv` | 2,693 | table of (e) |
| `curve_calibration.csv` | 2,063 | table of (d) |
| `token_screen.csv` | 1,905 | table of (e) |
| `screen_economics.csv` | 3,992 | table of (f) |

## reproduce/

| File | Bytes | What it is |
|---|---:|---|
| `predictability_report.py` | 35,084 | the standalone report: downloads and checks the 42 tables, writes the CSVs and `REPORT.md` |
| `test_predictability_report.py` | 9,045 | its tests |

`reproduce/REPORT_PUBLIC_105/` is the script's output on the dataset, with `RUN.md`, the record of that run: `REPORT.md` 36,708; `RUN.md` 2,508; `class_shares.csv` 4,012; `counts.csv` 970; `curve.csv` 4,668; `inputs.csv` 9,923; `persistence.csv` 5,200; `persistence_auc.csv` 1,283; `screen.csv` 18,453; `screen_classes.csv` 10,012; `variance.csv` 4,827.

## marin_port/ and the Marin module

The same report as a Marin module is [`experiments/post_training/informative_groups.py`](../../../experiments/post_training/informative_groups.py) (30,776 bytes; `--records` or `--exported`, `--informative {task-grade,reward}`) with its tests, [`test_informative_groups.py`](../../../experiments/post_training/test_informative_groups.py) (8,613 bytes), at their Marin locations in this branch. `marin_port/` holds its runs on the dataset:

| File | Bytes | What it is |
|---|---:|---|
| `compare_rules.py` | 3,947 | group states under both rules of `--informative`, run with the branch root on the Python path |
| `compare_rules_output.txt` | 3,591 | its output, quoted in the report |
| `compare_reports.py` | 4,259 | cell-by-cell comparison of the module's CSVs with the reproduction's |
| `compare_reports_output.txt` | 830 | its output |
| `public_runs.log` | 445 | times of the two module runs |

`marin_port/REPORT_PUBLIC_105_MARIN/` is its output with `--informative task-grade`: `REPORT.md` 57,227; `class_shares.csv` 4,018; `counts.csv` 901; `curve.csv` 4,674; `inputs.csv` 9,567; `persistence.csv` 5,290; `persistence_auc.csv` 1,283; `screen.csv` 18,525; `screen_classes.csv` 10,138; `variance.csv` 4,899. `marin_port/REPORT_PUBLIC_105_MARIN_REWARD/` is its output with `--informative reward`: `REPORT.md` 57,265; `class_shares.csv` 4,041; `counts.csv` 900; `curve.csv` 4,664; `inputs.csv` 9,567; `persistence.csv` 5,275; `persistence_auc.csv` 1,284; `screen.csv` 18,501; `screen_classes.csv` 10,235; `variance.csv` 4,910.

## Not in this archive

- The attempt tables and conversation files: they are the Hub dataset at the pinned revision. Work files of the runs
  (`WORK/` in the report's Reproduce: the slim attempt table, groups, embeddings, per-group scores) are not stored.
- The run order of the prompt-model analysis was kept in a script outside this archive; the report's Reproduce section
  reconstructs it from each script's usage line, and that order has not been rerun end to end.
- The provenance reading (31 `resolved-launch.yaml` and `run_inputs.json` files of the dataset: same SFT checkpoint,
  seed and temperature) was done by reading the files; no script or saved output repeats it.
- Tables that rest on label lists of another analysis, which are not public, and the two scripts that wrote them are
  left out. No number of the report comes from them; `step_b.py --exclude` is the option that wrote such tables, and
  the report does not use it.
- The scripts here are the ones that wrote the tables, with comments cleaned and the build scripts renamed. They were
  not rerun after that; their unit tests were.
