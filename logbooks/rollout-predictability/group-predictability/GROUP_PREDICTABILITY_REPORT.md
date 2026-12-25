# Can a prompt predict whether its group of 8 will have varying rewards?

An offline version of the first box of
[marin-community/marin#13495](https://github.com/marin-community/marin/issues/13495) on public Mochi RL rollouts. Exact
definitions are in [DEFINITIONS.md](DEFINITIONS.md); the files, and the layout that the paths below follow, are in
[FILES.md](FILES.md). Nothing here has been independently reviewed.

## Summary

From the prompt alone (subtype, length and a frozen embedding), whether a group of 8 attempts holds both a pass and a
fail is predictable inside a family with a pooled AUC of 0.607 [0.590, 0.624] on unseen prompts, and 0.576 [0.552,
0.600] on unseen prompts at updates 21 and later after a fit on updates 1 to 10. One earlier group of the same prompt
under the same policy reaches 0.802, and an oracle that knows each group's pass probability 0.954
(`part1/tables/prompt_models.csv`, `retest_control_vs_treatment_at_step_1.csv`, `oracle_ceiling.csv`). Only
reasoning_gym exceeds 0.7 (0.758). Of the tasks whose step-1 group was informative in one run, 0.746 of their step-1
groups in another run from the same checkpoint and cap were informative, against 0.329 for all tasks
(`reproduce/REPORT_PUBLIC_105/screen.csv`). 0.511 of the 941.9M generated tokens went to groups with no reward variance
(`checks/token_shares.csv`); reusing groups that already exist costs 10.7 rollouts per informative group against 24.3
for uniform sampling, while 2 fresh screening attempts per task cost 28.7 unless each kept task then gets more than 1.31
groups (`checks/screen_economics.csv`).

## The question

#13495 ("[mochi] Test within-family Thompson sampling and token-based batching") asks: "Can prompt attributes predict
which groups within a family will contain a trainable action with nonzero final advantage?" Its first box:

> **Check predictability offline.** Audit topic and difficulty coverage in `big-mochi@2026.12.14.14583276`. Compare
> family-only predictions with task subtype, prompt length and frozen prompt embedding clusters. Fit on early updates
> and test on later, unseen prompts. Report coverage, calibration and yield by family and length. Keep uniform sampling
> where bins fail to generalize.

Its conclusion: "Open. Proceed to a live sampler comparison only if earlier rollouts predict useful variation within
families." Big Mochi's rollouts are not public, so the audit of `big-mochi@2026.12.14.14583276` is not done here; the
rest is run on the public rollouts of another Mochi experiment, at the level of whole groups.

## Data

The dataset [`open-athena/mochi-rl-105-loop-judge-rollouts-redacted`](https://huggingface.co/datasets/open-athena/mochi-rl-105-loop-judge-rollouts-redacted)
at revision `2a7d690c8284d96e26424026a074e5279154951b`: 42 `rollout_attempts` tables in Marin's FineStore rollout-record
format (1,191,701,739 bytes, `../shared/census/dl_attempts.txt`) and 595 conversation files (53,096,348,870 bytes,
`../shared/build/ledger.jsonl`), read only for prompt texts and token counts. The attempt tables hold 1,532,280 rows in
33 runs, the control and treatment arms of the loop-judge program; 130,333 are graded: 85,042 pass, 43,988 fail and
1,303 partial, all in reasoning_gym. Left out as not graded: 1,395,215 `unavailable`, 4,841 `submission_failure`
(reward 0; 1,885 polaris-53k and 1,722 reasoning_gym attempts among them stopped by length at a median of 24,576
tokens, `../shared/build/checks_output.txt`), 1,860 `infra_error` and 31 `invalid_task`. That leaves 15,629 eligible
groups over 5,760 tasks in 32 runs, 13,027 with all 8 attempts and 5,275 at policy step 1
(`reproduce/REPORT_PUBLIC_105/counts.csv`, `../shared/build/labels_output.txt`); the table of (a) gives them by family.

Every run with provenance files in the dataset (`resolved-launch.yaml`, `run_inputs.json`, read by hand; no script here
repeats that reading) starts from the same SFT checkpoint with the same seed and temperature 0.7; the one run without
them is the twin of a run that names the same checkpoint. The response cap is 126,976 tokens in 22 of the 32 runs and
24,576 in 10, and every 24,576-token run draws from a task-set version that no 126,976-token run uses
(`part1/tables/run_provenance.csv`). 26 runs have eligible groups at policy step 1 only; six run 9 to 50 updates
(`part1/tables/runs_step_structure.csv`). So these are not Big Mochi's records: one starting checkpoint, at most 50
updates, other task sets, and a copy the publisher redacted. In the treatment arms a loop judge shaped the reward the
trainer optimized; the stored `outcome.reward` is the reward before shaping and equals the task-grade label on every
graded attempt in both arms (`part1/tables/label_vs_reward_by_arm.csv`).

## Definitions in brief

A **group** is the attempts of one task at one policy step of one run that share a `group_id`; the **label** is the last
`task_grading` grade (pass at 1, fail at 0); a group is **eligible** with at least 6 pass or fail attempts and
**informative** (`mixed` in the tables) with at least one of each. A **family** is the task id without its trailing hash
or index. **S1** tests unseen prompts in 5 folds grouped by task id; **S2** fits on updates 1 to 10 and tests on updates
21 and later, on tasks absent from the fit set (four runs reach them). Predictors, fitted inside each family on the
prompt only: F0 (the family's share), F1 (plus log prompt length, its square and the subtype), F2-lin (plus 32 principal
components of `BAAI/bge-small-en-v1.5`, MIT, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 512-token inputs),
F2-clu (k-means clusters of the embedding) and kNN. The graded F1 and F2-lin predict the pass rate p and score 1 - p^8 -
(1 - p)^8; the direct heads are fitted on `mixed` itself. A step-aware reference also uses other tasks' outcomes in the
same run near the same step, which no sampler has before generation. AUC is over (informative, non-informative) pairs of
one family, pooled over families inside (family, fold) strata; yield is the informative share of a family's top half of
prompts over the family's share; intervals are 95% intervals from 2,000 bootstrap resamples of tasks.

This "informative" is not the trainer's. `reward/informative_group_fraction` counts groups whose shaped per-token reward
totals differ, and the curriculum's `observe` reads the shaped optimization totals (vendored SkyRL trainer at
`e1110e2393a78599ffe205385ac3ddbd198328c6`: `batch_metrics.py` l.180 and l.188, `curriculum.py` l.512-525,
`rollouts/buffer.py` l.1085; the stored reward is set at `rollouts/archive.py` l.156). No shaped component is stored, so
the trainer's count cannot be computed from the attempt tables. Counting every attempt that has an `outcome.reward`
(which brings in the submission failures at 0) changes the state of 1,288 of 18,577 groups and moves the pooled
informative share from 0.311 to 0.343 (`marin_port/compare_rules_output.txt`).

## Results

**(a) Prompt predictors on unseen prompts.** AUC of `mixed` inside the family (`part1/tables/prompt_models.csv`):

| Family | Groups | Tasks | Base | F1 | F2-lin, S1 | kNN | F2-lin, S2 | Ceiling |
|---|---:|---:|---:|---:|---|---:|---|---:|
| reasoning_gym | 2,709 | 1,146 | 0.218 | 0.578 | 0.758 [0.725, 0.789] | 0.810 | 0.701 | 0.970 |
| polaris-53k | 2,724 | 1,176 | 0.167 | 0.524 | 0.542 [0.498, 0.586] | 0.498 | 0.543 | 0.978 |
| swe-rebench-v2-1-repaired | 2,248 | 891 | 0.546 | 0.532 | 0.523 [0.489, 0.555] | 0.489 | 0.498 | 0.923 |
| nemotron-terminal-pivot | 1,303 | 621 | 0.400 | 0.638 | 0.638 [0.595, 0.680] | 0.500 | 0.630 | 0.943 |
| TaskTrove (both sets) | 2,993 | 816 | 0.197 | 0.651 | 0.592 [0.545, 0.638] | 0.473 | 0.585 | 0.974 |
| contrastive_solver | 2,689 | 788 | 0.419 | 0.549 | 0.603 [0.566, 0.642] | 0.585 | 0.552 | 0.944 |
| multi_solver | 864 | 254 | 0.377 | 0.510 | 0.554 [0.481, 0.623] | 0.599 | 0.462 | 0.948 |
| pooled (with math_tir, goedel) | 15,629 | 5,760 | 0.311 | 0.563 | 0.607 [0.590, 0.624] | 0.579 | 0.576 [0.552, 0.600] | 0.954 |

The direct F2-lin head gives 0.612 pooled. The step-aware reference gives 0.615 on the first five families (F2-lin
0.611) and lifts contrastive_solver to 0.829 and multi_solver to 0.810, whose informative share differs between runs.
All terminal-pivot prompts get one embedding (they share an opening longer than the 512-token input), so its 0.638 is
length alone: F2-lin equals F1 and kNN is 0.500 [0.500, 0.500]. Top-half yield on S1: reasoning_gym 1.592, polaris
1.042, swe-rebench 1.045, terminal-pivot 1.258, TaskTrove 1.203, mean of the five 1.228 [1.182, 1.280] (F1 1.166, F0
1.013); on S2 1.182 [1.121, 1.259]. The graded score ranks but is not a probability (ECE 0.402 over 10 bins; the 5,673
groups scored 0.9 to 1.0 are informative at 0.420), while the direct head is calibrated (0.018; F0 0.011;
`part1/tables/reliability_pooled.csv`). Coverage, the share of test prompts whose F2-clu cluster had at least 20 fit
prompts, is 0.952 of 6,115 on S1 and 0.969 of 2,690 on S2, with gaps in goedel (0), math_tir (0.514) and swe-rebench
(0.899) (`part1/tables/coverage_S1.csv`, `coverage_S2.csv`). By length tercile inside the family (median 145, 243 and
519 tokens) the informative share is 0.255, 0.324 and 0.354 and F2-lin's AUC 0.636, 0.569 and 0.585
(`part1/tables/length_terciles_S1.csv`). Of the stable task-level variance of the pass rate, F2-lin recovers 0.131 and
one screening attempt from the same group 0.614 (`part1/tables/pass_rate_r2_S1.csv`).

**(b) Seen prompts.** Only the two TaskTrove sets repeat a task inside a run at two steps (800 pairs over 508 tasks in 3
runs). Five or more updates after an informative group the task is informative again at 0.596, against 0.173 for its
family near the later step of the same run: a ratio of 3.44 [2.95, 3.93] (156 pairs); after an all-pass group 0.40
[0.27, 0.54], after an all-fail group 0.38 [0.14, 0.71]; AUC 0.790 [0.743, 0.834] over 794 pairs
(`part1/tables/persistence_ratios.csv`, `persistence_auc.csv`). Across runs with the same cap, a task's two step-1 groups
agree on the class (all-fail, informative, all-pass) in 0.832 [0.811, 0.855] of 13,976 run pairs over 863 tasks, and the
Pearson correlation of their pass rates, the share of step-1 pass-rate variance that is stable task difficulty, is 0.904
[0.873, 0.919], 0.792 to 0.982 by family (`part1/tables/cross_run_by_factor.csv`). A screen of the task's step-1
group in one run, against the task's step-1 group in another same-cap run (`reproduce/REPORT_PUBLIC_105/screen.csv`, task
weights):

| Earlier screen | Tasks kept | Informative share if kept | Share of informative groups kept | Informative share if dropped |
|---|---:|---|---:|---:|
| first 2 attempts not unanimous | 0.136 | 0.790 [0.753, 0.825] | 0.327 | 0.256 |
| first 4 attempts not unanimous | 0.250 | 0.784 [0.753, 0.811] | 0.597 | 0.177 |
| group of 8 informative | 0.329 | 0.746 [0.714, 0.774] | 0.746 | 0.124 |

No task went from all-fail in one run to all-pass in another or back (0 of 5,421 and 0 of 14,018 ordered pairs,
`part1/tables/screen_class_given_class_k8.csv`). A task id is not a prompt: 389 of 6,393 ids carry more than one prompt
text across runs, all in contrastive_solver (285) and multi_solver (104), and two groups of one id under two prompts
agree in 0.123 of 326 pairs over 11 tasks (`part1/tables/prompt_identity_by_family.csv`, `cross_run_by_factor.csv`).
Against later groups of the task in another same-cap run, the step-1 screen's Pearson is 0.670 to 0.809 from updates 2-5
to 41-50, with no trend; where the later run also has a step-1 group of the task (TaskTrove only), the later group
agrees with the screen as well as with that run's own step-1 group: 0.948 against 0.950 at updates 21-30, 0.908 against
0.938 at 31-40 and 0.970 against 0.978 at 41-50 (`part1/tables/screen_decay_by_cap_matched.csv`).

**(c) Where the variance sits.** Over 4,944 step-1 groups on 993 tasks, the variance of `mixed` is 0.116 [0.091, 0.156]
between families, 0.505 [0.460, 0.538] between tasks inside a family and 0.379 [0.343, 0.416] between draws; of the pass
rate 0.403, 0.543 and 0.054 (binomial draw 0.051). The task share of `mixed` runs from 0.389 (polaris) to 0.796
(multi_solver) (`part1/tables/variance_family_task_draw.csv`).

**(d) `group_informative_curve`.** The curve 1 - p^n - (1 - p)^n (`vendor/skyrl/skyrl-train/skyrl_train/curriculum.py`
l.283 at `e1110e23`) at a family's pooled pass rate gives 0.499 to 0.988 against a measured informative share of 0.167 to
0.546: a group-weighted mean gap of 0.492 over eight families and 0.463 over nine subtype bins, with a Spearman
correlation of 0.405 over the families. The same curve at each task's own pass rate, averaged over groups, is within
0.031 of the measurement in every family; it reuses the same attempts, so it is an in-sample reference. Pooled: 0.956 at
the pooled rate, 0.299 over tasks, 0.311 measured (`checks/curve_calibration.csv`).

**(e) Tokens with no reward variance.** Of 941.9M model tokens in eligible groups, 0.255 are in all-fail, 0.489 in
informative and 0.256 in all-pass groups, so 0.511 sit in groups with no variance (group shares 0.208, 0.311 and 0.481;
9,944, 12,662 and 4,239 tokens per attempt). swe-rebench and contrastive_solver hold 0.609 of the tokens; step 1 holds
313.5M, 0.508 of them with no variance (`checks/token_shares.csv`). For Big Mochi, #13681 reports "43.4% of response
tokens and 44.0% of rollout wall time go to zero-variance groups". Keeping a task only when its step-1 group in another
run with the same cap and prompt was informative keeps 0.464 [0.416, 0.509] of the tokens, 0.786 [0.745, 0.823] of them
in informative groups against 0.468 without selection (27,906 ordered pairs, pair weights, 1,000 resamples;
`checks/token_screen.csv`).

**(f) Cost of a screen.** Rollouts generated per informative group, groups of 8, on the 863 tasks of (b)
(`checks/screen_economics.csv`, arithmetic on `reproduce/REPORT_PUBLIC_105/screen.csv`):

| Rule | Rollouts per informative group | Against uniform | Informative groups reached | Break-even groups per kept task |
|---|---:|---:|---:|---:|
| uniform | 24.3 | 1.00 | 1.00 | |
| group of 8 already generated (earlier run, same checkpoint) | 10.7 | 0.44 | 0.75 | |
| 2 fresh attempts per task, then a group for kept tasks | 28.7 | 1.18 | 0.33 | 1.31 |
| 4 fresh attempts per task, then a group for kept tasks | 30.6 | 1.26 | 0.60 | 1.44 |
| stop a group after 2 unanimous attempts | 20.7 | 0.85 | 0.41 | |
| stop a group after 4 unanimous attempts | 20.0 | 0.82 | 0.76 | |

A fresh screen is paid once, so it beats uniform sampling when each kept task then receives more groups than the last
column while its class holds; by family the break-even is 0.84 to 3.41, and 2 fresh attempts beat uniform at one group
only in contrastive_solver (0.93) and multi_solver (0.90). The early-stop rows lose the informative groups whose first
attempts agree.

**(g) Visit budget of a Big Mochi-sized run.** Inputs: 128 groups per update (#13495: "679 of 1,152 groups" in updates 1
to 9; the #13681 [report](https://gist.github.com/karansag/5ca3384ef59f09353d327236d4868ddb): "Each one trained on 128
prompts with 8 rollouts per prompt"), 200 updates (the same report: "ran for 200 updates"), and a task set of 76,038 rows
(penfever's comment of 2026-12-16 16:21:32 UTC on [#13543](https://github.com/marin-community/marin/pull/13543): "75,849
training rows (76,038 − 140 POLARIS − 11 STEM MCQA − 8 if_calendar − 30 SWE-rebench)") or 68,652 rows (#13199: "The full
lock `2026.12.14.14583276` contains 68,652."). 25,600 group draws give 0.337 draws per row on 76,038 rows and 0.373 on
68,652, so at most 0.34 to 0.37 of the rows can be drawn at all in such a run. #13681 also reports that tasks "average
1.38 appearances"; the window of that figure is not stated beside it, so it is not combined with these inputs. In the
public data a task has 1.078 eligible groups per run in which it appears (15,629 over 14,498 first appearances,
`part1/tables/upstream_first_appearance.csv`).

## Controls and the oracle ceiling

- Labels shuffled inside each family and the whole S1 pipeline refitted, five seeds: the graded F1 and F2-lin give 0.497
  to 0.509 and 0.496 to 0.510 on the pooled and five-family rows, every interval containing 0.5; the direct F2-lin gives
  0.502 to 0.511 pooled and 0.501 to 0.517 on the five families (seed 0: 0.517 [0.504, 0.529]), so it may carry a small
  bias. swe-rebench's shuffled AUCs (0.483 to 0.529) cover its measured 0.523
  (`part1/tables/prompt_models_shuffled*.csv`).
- On a synthetic set with a planted signal, a linear head fitted on `mixed` did not recover it, because `mixed` is an
  inverted U of difficulty, while a head that predicts the pass rate first did; this was settled before the real fits
  and is why the graded heads predict the pass rate (`part1/test_part1.py`, 16 tests, holds the synthetic checks).
- Pooling out-of-fold scores of different folds made F0 rank below chance, because each fold's F0 is fitted on the other
  folds, so every S1 ranking metric is computed inside (family, fold) strata; this was found in a dry run on part of the
  prompts, before the real fits.
- The oracle is a beta-binomial fit per family whose simulated score 1 - p^n - (1 - p)^n knows each group's own p: 0.915
  to 0.978 by family on S1, 0.931 to 0.977 on S2 (`part1/tables/oracle_ceiling.csv`). Both fitted Beta parameters are
  below 1 in seven of the nine families (polaris a = 0.215, b = 0.054): pass rates are U-shaped, which is also why the
  pooled-rate curve of (d) overstates.

## What this shows and what it does not

On this data, prompt attributes predict informative groups inside a family to a useful degree only in reasoning_gym, and
the pooled prediction goes about a third of the way from chance to what one earlier group of the same prompt gives. The
earlier group predicts well, and held over 50 updates where it could be followed (TaskTrove, same cap, same prompt).
Inside a family, pass rates differ between tasks more than between families (0.543 against 0.403 of the variance),
which is why the curve at a family's pooled pass rate overstates the informative share and the curve at each task's own
rate does not.

It does not cover Big Mochi: one starting checkpoint, at most 50 updates, S2 on four runs, persistence inside a run on
two TaskTrove sets in three runs, and math_tir and goedel too small to read. Cap and task-set version always change
together here, so no cap effect is measured. The label is the task grade before shaping; its validity is not measured
here, and #13681 found for Big Mochi that "58% of normal-stop Polaris zeros are correct answers". One frozen embedding
with 512-token inputs was tried. The screen rows of (b) and (f) are measured against another run's step-1 group, not the
test groups of (a). The forecasts were written before any fit: 6 of the 8 range forecasts held (two of them, polaris and
swe-rebench, at the lower edge of their ranges and not above chance) and the 2 that missed are the persistence ones,
measured above their ranges; 2 of the 3 probability forecasts held (`part1/tables/forecast_grades.csv`).

## A suggestion for the first box

If it helps, one reading for the first box: fitted on updates 1 to 10 and tested on later updates, as the box asks,
the prompt fit's 95% interval lies above 0.5 only in reasoning_gym (0.701), nemotron-terminal-pivot (0.630) and the two
TaskTrove sets taken together (0.585) (`part1/tables/prompt_models.csv`, split S2), so "keep uniform sampling where bins
fail to generalize" would apply to the other families here, while a prompt's own earlier groups carry most of the
signal. Since a run of Big Mochi's size can draw at most about a third of its rows
at all, attempt records from an earlier run of the same lineage may be the more useful input to a within-family sampler.
The reproduction script reads Marin's own rollout-record format, so the same tables could be computed on Big Mochi's
records to check this there.

## Reproduce

In order, from this folder, each script with `python -I` and the arguments of its usage line. `DATA` is the download
of step 1, `FLAT` the same attempt tables under flat names (`<run>@<version>@rollout_attempts@<file>`), `T` the tables
folder.

1. `reproduce/predictability_report.py --hf-dataset open-athena/mochi-rl-105-loop-judge-rollouts-redacted --revision
   2a7d690c8284d96e26424026a074e5279154951b --cache DATA --out REPORT` (51.8 s, `reproduce/REPORT_PUBLIC_105/RUN.md`).
2. From the folder above `DATA`, with `FLAT` created: `(cd DATA && find . -path '*/rollout_attempts/*.parquet' | sed
   's|^\./||') | while read -r f; do ln -s "$PWD/DATA/$f" "FLAT/$(echo "$f" | tr '/' '@')"; done`.
3. `../shared/build/rollout_labels.py FLAT BUILD/attempts.parquet`; `../shared/build/rollout_build.py stream
   ../shared/census/hf_file_list_2a7d690c.json BUILD/attempts.parquet TOKENIZER_JSON BUILD --dl-dir DL --workers 3`
   with `tokenizer.json` of `marin-community/marin-tokenizer-tools` at `3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`
   (sha256 `6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45`; 55 min 22 s between the first and last
   lines of `../shared/build/build.log`); `../shared/build/rollout_finalize.py BUILD SHA_LIST`.
4. `part1/extract_attempts.py FLAT WORK/slim.parquet`; `step_a.py WORK/slim.parquet WORK/groups.parquet T`; `step_a2.py
   WORK/slim.parquet WORK/groups.parquet FLAT T WORK`; `step_a3_decay.py WORK/groups.parquet FLAT T`;
   `step_a4_crossrun.py WORK/groups.parquet FLAT T BUILD/prompt_parts/*.parquet`; `step_a5_screen_yield.py
   WORK/slim.parquet WORK/groups.parquet FLAT T`; `step_a6_variance.py WORK/groups.parquet FLAT T` (not timed).
5. `part1/build_run_prompts.py WORK/run_prompts.parquet BUILD/prompts.parquet BUILD/prompt_parts/*.parquet`;
   `embed_prompts.py WORK/emb.npz HF_HOME BUILD/prompt_parts/*.parquet`; `step_b.py WORK/groups.parquet
   WORK/run_prompts.parquet WORK/emb.npz WORK/yardstick.parquet T WORK`, again with `--shuffle` and with `--shuffle
   --shuffle-seed=N` for N = 1 to 4; `grade_part1.py WORK T`; `report_part1.py T OUT.md`; `python -m pytest -c /dev/null
   part1/test_part1.py` (not timed; `-c /dev/null` keeps out the pytest settings of Marin's root `pyproject.toml`).
6. `checks/token_shares.py BUILD OUT.csv`; `checks/curve_calibration.py BUILD OUT.csv`; `checks/screen_group_ids.py
   reproduce DATA WORK/screen_groups.csv`; `checks/token_screen.py BUILD WORK/run_prompts.parquet OUT.csv
   WORK/screen_groups.csv`; `checks/screen_economics.py REPORT/screen.csv OUT.csv` (not timed).
7. As a Marin module: this branch adds
   [`experiments/post_training/informative_groups.py`](../../../experiments/post_training/informative_groups.py) and its
   test to Marin `e1110e23`. From the branch root, `uv run python -m experiments.post_training.informative_groups
   --exported DATA --informative task-grade --out OUT` (14.9 s, and 15.9 s with `--informative reward`;
   `marin_port/public_runs.log`); with the branch root on the Python path, `marin_port/compare_rules.py DATA OUT
   OUT_REWARD` prints `marin_port/compare_rules_output.txt` (not timed).
