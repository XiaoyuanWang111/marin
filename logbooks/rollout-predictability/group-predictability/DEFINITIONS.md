# Definitions of the group-predictability measurement

These definitions belong to [the report](GROUP_PREDICTABILITY_REPORT.md). Sections 1 to 8 were written before any fit
and before the attempt tables were read for this analysis. Section 9 lists what was added or changed afterwards, each
item with the stage of the analysis it was written at; only its last item was added after the final fits. No definition
was changed because a forecast missed. The forecasts themselves, written before any fit and not changed, are in
section 10.

Script and file names are relative to the folders listed in [FILES.md](FILES.md).

### 1. Attempt, label, group

- Attempt: one row of a `rollout_attempts` table. Only rows with `phase == "train"` and a policy step count.
- Label, from `grades`: the entry with source `task_grading` (if several, the last): **pass** if its score is 1,
  **fail** if its score is 0, **partial** otherwise; only attempts whose `outcome.status` is `graded`. Attempts with
  another status, or without a `task_grading` entry with a score, have no label and are left out. (The build,
  `../shared/build/rollout_extract.py`, defines pass at the grade's maximum and fail at its minimum; on this data the
  two rules give the same counts.)
- The label is compared with `outcome.reward` (1, 0, other) by arm. The arm is `control` or `treatment`, read from the
  run name.
- Run: the run name, the file name's part before the first `@` (checked against the `run_id` column).
- Group: the attempts of one task at one policy step of one run that share a `group_id`. Key: (run, task id, policy
  step, group id). If one (group, repetition index) has several labelled attempts (retries), the one with the highest
  retry index counts.
- Eligible group: at least 6 attempts labelled pass or fail (partial attempts do not count towards the 6 and are not
  used in the targets).
- Targets: `mixed` (an informative group) = at least one pass and at least one fail among the labelled pass/fail
  attempts; pass rate = passes / (passes + fails).

### 2. Family and subtype

- Family: the task id with its trailing hash or index removed: first a trailing `[-_:]` followed by 16 or more hex
  digits, then a trailing `[-_:]` followed by digits. Ids that start with `contrastive_solver/` or `multi_solver/` form
  the two families `contrastive_solver` and `multi_solver`; their subtype is the domain, the text after the `/` up to the
  first `_` followed by a date stamp (for example `software-engineering`). Other families have the subtype the build
  gives, if any; in the code (`part1/part1_lib.py`, `subtype_of`) only the two solver families have one.
- The two TaskTrove sets (`TaskTrove:DCAgent__exp_rpt_curriculum-easy` and `tasktrove-curriculum_easy`) stay two
  families. Forecast row P1-a5 ("both sets pooled") is graded on the pooled within-family AUC of the two (section 5).
- The five forecast families: reasoning_gym = `nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym`, polaris-53k,
  swe-rebench-v2 = `swe-rebench-v2-1-repaired`, `nemotron-terminal-pivot`, TaskTrove (the two sets).

### 3. Splits

- S1, unseen prompts: all eligible groups; 5 folds grouped by task id, assigned by a fixed hash of the task id (seed
  0), so every group of a task is in one fold. Predictions are out of fold.
- S2, time: fit on eligible groups at policy steps 1 to 10; test on eligible groups at policy steps above 20 whose task
  id is not among the fit groups' task ids (any run).

### 4. Predictors (nested; all depend on the prompt only)

All models are fitted inside each family on that family's fit groups (one row per group, the task's features). A
family whose fit set has fewer than 30 groups, or fewer than 5 mixed or 5 non-mixed groups, gets F0 for every model.

- F0: the family's mixed share among its fit groups.
- F1: F0 plus prompt length and subtype: L2-regularised logistic regression on the standardised log of the task
  prompt's length in model tokens, its square, and one-hot subtype (where the family has more than one subtype).
- F2-lin (the graded F2 model): F1's features plus the first 32 principal components of the frozen prompt embedding
  (fitted on the family's fit tasks, standardised), L2-regularised logistic regression.
- F2-clu: k-means on the embeddings of the family's fit tasks, k = min(32, max(2, round(fit tasks / 40))), seed 0; each
  cluster's smoothed mixed rate (mixed + 10 * F0) / (groups + 10) over the fit groups of its tasks; a test task takes its
  nearest centroid's rate. Reported beside F2-lin, not graded.
- Regularisation strength for F1 and F2-lin: chosen on the fit set only, by 3-fold task-grouped inner validation over C
  in {0.01, 0.1, 1}, by log loss.
- Pass rate as a second target: the same features in a ridge regression on the group's pass rate (alpha from the same
  inner validation over {1, 10, 100}); metric: Spearman correlation of predicted and observed pass rate inside the
  family. (Replaced before it was run; section 9.)
- Embedding: a small open model run on processors; the input is the task prompt text (the first user turn), truncated
  to the model's maximum length; normalised vectors. (The model was named before any fit; section 9.)

### 5. Metrics

- AUC of `mixed` inside a family: over test groups (groups of a task share its score; ties count half).
- Pooled AUC: the within-family AUC pooled over families, that is, over all (mixed, non-mixed) pairs of test groups of
  the same family; pairs of different families are never compared. The same pooled form is used for TaskTrove (P1-a5).
- Calibration: a reliability table over 10 equal-width bins of the predicted probability (count, mean prediction,
  observed mixed share) and the expected calibration error (count-weighted mean of |observed - predicted|).
- Yield: inside a family, rank the test tasks by score (ties broken by a fixed hash of the task id); the top half is the
  first floor(n/2) tasks; yield = mixed share of the eligible test groups of those tasks / mixed share of all eligible
  test groups of the family. The mean of the five forecast families' yields (TaskTrove as one entry, computed on the
  union of its two sets with ranking inside each set) is P1-c.
- By prompt-length tercile inside a family: terciles of task prompt length over all eligible tasks of the family (labels
  unused); in each tercile the mixed share, AUC and yield.
- Coverage: the share of a family's test tasks whose F2-clu cluster had at least 20 fit tasks.
- Intervals: 95% percentile intervals from 2,000 bootstrap resamples of test tasks (inside the family; for pooled
  numbers, inside each family, so the family mix stays fixed). The model is not refitted in a resample.
- Above chance: the 95% interval lies above 0.5.

### 6. Persistence on seen prompts (P1-f, P1-g)

- Inside one run, every ordered pair of eligible groups of the same task at steps s1 < s2. Gap = s2 - s1, binned 1 to
  4, 5 to 9, 10 to 19, 20 or more.
- State at s1: mixed, all-pass or all-fail.
- Reference for the pair: the family's mixed share among all eligible groups of that run at steps s2 - 2 to s2 + 2,
  the s2 group included.
- Ratio for a state and gap bin: (number of pairs mixed at s2) / (sum of the pairs' references), an observed over
  expected ratio; pooled over families by summing both parts over all families.
- AUC: predictor "pass rate at s1 strictly between 0 and 1" (equal to "mixed at s1"), target mixed at s2, over pairs,
  inside the family, pooled as in section 5.
- P1-f is graded on the pooled ratio for state mixed, gap 5 or more; P1-g on the pooled AUC, gap 5 or more.
- Intervals: 2,000 bootstrap resamples of tasks.
- Descriptive only, not graded: the same AUC with the continuous predictor p(1 - p) of the s1 pass rate.

### 7. Pre-RL screen inside one run (descriptive)

- For a task and run, the screen group is the task's eligible group at policy step 1 of that run with the earliest first
  finish time.
- Rule R(a, b): keep the task if the screen group's pass rate lies in [a, b], for (a, b) in (1/8, 7/8), (1/8, 1),
  (0, 7/8). With n labelled attempts the bounds are counts a*n and b*n rounded outward (lower bound down, upper bound up),
  with one convention: a lower bound a > 0 never falls below 1 pass and an upper bound b < 1 never rises above n - 1
  passes, so that a > 0 keeps meaning "at least one pass" and b < 1 "at least one fail" when n < 8. The number of
  screen groups with n < 8 is reported.
- For every eligible group of the same task and run at steps 6 to 50, by family and by step bin 6-10, 11-20, 21-30,
  31-40, 41-50: the mixed share among kept tasks' later groups and among dropped tasks' later groups; the share of all
  later mixed groups that the screen loses (those of dropped tasks); the shares of all later all-pass and all-fail
  groups that it removes. Intervals from 2,000 bootstrap resamples of tasks.
- Also: how many tasks have a step-1 group by family and run, and what step 1 is in this data.

### 8. Controls

- Labels shuffled inside each family (seed 0), the full S1 pipeline refitted: the pooled AUC's interval must contain
  0.5 (F1 and F2-lin).
- A synthetic check: a planted signal in a synthetic data set (a known per-task mixed probability driven by length and
  an embedding direction) must be recovered (AUC near the planted one); AUC and interval code are checked against
  scikit-learn on random data. Tests: `part1/test_part1.py`.

### 9. Added or changed after sections 1 to 8

In the order they were written. None changes a forecast row.

Before any target was computed (only run lengths and group counts per run and step had been seen):

- Retest checks, descriptive, bounding what any prompt-level predictor can reach on the realised `mixed` label of one
  group of 8. Same-step retest: inside one run, a task with two eligible groups at the same step; AUC (inside the
  family, pooled as in section 5) of "group A mixed" for "group B mixed", both orders counted. Cross-arm retest at step
  1: the same task at step 1 in the control and treatment runs of one launch (the run name with the arm and the `-in-...`
  suffix removed); at step 1 no update has happened in either arm, so both sample the same starting policy; the same
  AUC, both orders, and the agreement share. Clusters for the intervals: tasks.

Before any output of the analysis was read:

- Shares comparable with #13681 (all-fail, all-pass and mixed shares of eligible groups by step bin; first appearance of
  a task in a run, its eligible group at the lowest step, and how often an all-pass first appearance is all-pass again
  in later groups of the run; eligible groups per task per run).
- Cross-run reliability of a step-1 screen: screen group as in section 7; pairs of one task in two different runs, both
  screen groups, each unordered pair of runs once (correlations use both orders). Only runs whose provenance shows the
  same starting policy are paired. Per family, by arm combination and pooled: agreement of the three-way class
  (all-fail, mixed, all-pass); Pearson correlation of the two pass rates; and the model "the attempts of task t under one
  policy are independent with pass probability p_t", under which the stable share is the between-run covariance of the
  pass rate over its variance, compared with the binomial-model share 1 - mean(x(1 - x)/(n - 1)) / var(x) from single
  screen groups. Arms at step 1: mean pass rate and class shares by arm on tasks both arms of a launch have.
- Decay: the same agreement and correlation between the screen group of a task in run A and every eligible group of the
  task at step s >= 2 in run B, by step bin 2-5, 6-10, 11-20, 21-30, 31-40, 41-50, for B = A and B != A.
- Clusters for every interval: tasks, 2,000 resamples. P1-f and P1-g are graded only if the gap 5+ set has at least
  200 pairs over at least 100 tasks and the 95% interval of the graded quantity is narrower than the forecast's own 80%
  range (1.5 for P1-f, 0.16 for P1-g); cross-run numbers are never used to grade them.
- After reading the runs' provenance files, before any outcome was computed: every run with provenance starts from the
  same SFT checkpoint with no resume, the same seed and temperature 0.7; the cap is each run's `max_tokens` in its
  attempt rows. So all runs are paired, and every cross-run table is also split by cap (same or different).

After the first tables, those computed from the attempt tables alone, were read, before any prompt model was fitted:

- Grading: a row with a point forecast and an 80% range "held" if the measured point estimate lies inside the range,
  else "missed"; a row with a probability is "held" if its event occurred and the forecast gave it 50% or more, or did
  not occur and the forecast gave it under 50%, else "missed".
- Oracle ceiling for every AUC of `mixed`: per family, a beta-binomial Beta(a, b) fitted by maximum likelihood to the
  pass counts of the evaluated test set; 200,000 simulated groups (p from the Beta, n from the family's observed n, k
  from Binomial(n, p)); the ceiling is the AUC of `mixed` for the oracle score 1 - p^n - (1 - p)^n. Pooled ceiling:
  simulated groups in the test set's family proportions, pooled within families as in section 5.
- Pass rate as a target, replacing the ridge regression of section 4: a binomial logistic head on the same features
  (each group enters as its pass and fail counts), giving p-hat; P(mixed) = 1 - p-hat^n - (1 - p-hat)^n with n = 8, the
  planned group size (the realised count is not known before generation); Pearson and Spearman of p-hat against the
  observed pass rate per family and pooled (test-group-weighted mean of the family coefficients), on both splits.
- kNN: cosine nearest fit tasks on the normalised embedding, inside the family; score = (mixed groups of the k
  neighbours + 5 * F0) / (their groups + 5), k from {5, 10, 25, 50, 100} by 3-fold task-grouped inner validation by log
  loss; the same for the pass rate with a prior of 5 attempts at the family rate.
- Step-aware reference: F2-lin's features plus the logit of the family's mixed share (or mean pass rate) among eligible
  groups of other tasks in the same run at steps within 2 of the group's step (clipped to [0.01, 0.99]; the fit-set value
  when there are none). It uses outcomes of other tasks at the test group's own step, so no sampler could use it.
- Screening-attempt yardstick: inside every eligible test group, k = 1, 2, 3 labelled attempts drawn at random (seed 0,
  by a hash of the group); a Beta prior per family fitted on the fit set; the posterior predicts the remaining n - k
  attempts' pass rate and whether they are mixed. The prompt predictors are scored on the same remaining-attempt targets.
- P1-d compares the pooled S1 and S2 AUC of F2-lin over the eight families that have S2 test groups; P1-e uses the
  pooled S1 AUC over all families. The embedding model: `BAAI/bge-small-en-v1.5` (MIT licence, revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384 dimensions, inputs truncated to 512 of its tokens), one processor thread.
- The graded F1 and F2-lin are the derived heads (pass rate first, then P(mixed) with n = 8); the heads fitted on `mixed`
  itself are reported as "direct F1" and "direct F2-lin". Reason: on the synthetic set of section 8, a linear head fitted
  on `mixed` cannot represent its inverted U against difficulty and did not recover the planted signal, while the
  derived head did.

After a dry run of the prompt models on part of the prompts (its numbers are not used), before the final fits:

- Every S1 ranking metric (AUC, yield, terciles, the yardstick's AUC and correlations) is computed inside (family, fold)
  strata and pooled over folds and families; the bootstrap resamples tasks inside each stratum. Reason: each fold's F0
  is fitted on the other folds, so pooling out-of-fold scores of different folds turned F0 into a below-chance ranking.
  ECE stays pooled over folds. S2 is unchanged.
- The shuffled-label control permutes each group's whole label (pass and fail counts, `mixed`, pass rate) inside its
  family, so that it is a control for the derived heads too.

After the cross-run tables were read, before the final fits:

- Every cross-run table also gives a task-level version: inside each cell of the factors held fixed, each task is one
  point, the mean pass rate of its screen groups on each side of the factor that differs; Pearson over tasks. A family
  cell with fewer than 30 tasks is "too few tasks to read".
- What differs between runs is tabulated per run (`part1/tables/run_provenance.csv`: cap, task set, harness), and pairs
  are classed by which of them differ and by whether the task's prompt text (sha256 of system message + NUL + first user
  message) is the same in both runs.
- The prompt models use the prompt text of each group's own run, because some task ids carry different prompts in
  different runs. Features are computed per (task id, prompt text); splits, folds and bootstrap clusters stay by task id.
- Cross-run yield of a k-attempt screen at step 1 (k = 2, 4, 8): R_k keeps a task if its first k labelled attempts are
  neither all pass nor all fail; P_k (k = 2, 4) keeps it if the beta-binomial posterior predictive probability that a
  group of 8 is mixed is at least the family's base share (prior and base from the family's screen groups in the other
  four folds). Target: the class of the task's screen group in another run with the same cap; both orders of each pair;
  task weights (each task weight 1) and pair weights. Also: what tasks whose 8-attempt screen was all-fail or all-pass
  become in later steps of another same-cap run.
- r^2 of each predictor's p-hat against the group pass rate (within-stratum Pearson, squared) and r^2 over the family's
  stable share; yield at the screen's keep share (the top q of test tasks by predicted P(mixed), q = R_8's kept share in
  the family); and the variance split of the pass rate and of `mixed` into family, task inside family and draw.

After the final fits:

- The shuffled-label control was run with seeds 1 to 4 as well (`part1/step_b.py --shuffle --shuffle-seed=N`), to tell
  a one-permutation excursion of seed 0 from a leak. Descriptive; no definition or forecast row changed.

### 10. Registered forecasts

Written before any fit and not changed; graded by the rule of section 9 (`part1/tables/forecast_grades.csv`).

| Row | Quantity | Forecast |
|---|---|---|
| P1-a1 | AUC of mixed, reasoning_gym, S1, F2-lin | 0.72 [0.62, 0.82] |
| P1-a2 | the same, polaris-53k | 0.60 [0.54, 0.66] |
| P1-a3 | the same, swe-rebench-v2 | 0.58 [0.52, 0.65] |
| P1-a4 | the same, nemotron-terminal-pivot | 0.60 [0.53, 0.68] |
| P1-a5 | the same, TaskTrove (both sets) | 0.62 [0.54, 0.70] |
| P1-b | at least 3 of these 5 above chance | 80% |
| P1-c | mean yield of the 5 entries, S1, F2-lin | 1.20 [1.08, 1.45] |
| P1-d | pooled AUC S1 minus S2 under 0.05 (8 families with S2 tests) | 60% |
| P1-e | length and subtype reach 2/3 of the embedding model's gain over 0.5 (pooled S1) | 55% |
| P1-f | persistence ratio, mixed at s1, gap 5+, pooled | 2.0 [1.5, 3.0] |
| P1-g | persistence AUC, gap 5+, pooled | 0.70 [0.62, 0.78] |

Ranges are 80% ranges.
