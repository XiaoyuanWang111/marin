# Informative GRPO groups and how predictable they are

42 inputs (`inputs.csv` gives each view's commit id or each file's sha256). Rule `reward`. Intervals: 2,000 resamples of tasks inside sources, seed 0. Every number is read from the CSV files here.

## Definitions

- Run: one record root or exported store, phase `train` only. Attempt: the last retry of each repetition
  (`attempt_id`, `group_id`, `repetition_index`); an attempt is read and counted when it has an `outcome.reward`, which is its value.
- Group: (`attempt_id`, `group_id`) with a read attempt. Eligible: at least 6 counted attempts. Informative: their
  values are not all equal; otherwise all-pass if the value is positive, else all-fail. Pass rate: the share of
  positive values, as `curriculum.py` counts solved samples.
- Cap: `max_tokens` of the attempt's `sampling_json`. Source: the task id before its first `/`, or without one,
  before its last `-`. Subtype: the part after the `/`, before its first `_`.
- Screen group: per run and task, the eligible step-1 group whose first read attempt finished first.
- Intervals: 2.5 and 97.5 percentiles over resamples of tasks, with replacement, inside each source.

The attempt rows hold no prompt text: a task is its task id, compared across runs only at equal caps. They store the task reward before the trainer's shaping, so `informative` here can differ from the trainer's `reward/informative_group_fraction`.

## Counts (`counts.csv`)

| count                                                                    |     value |
|:-------------------------------------------------------------------------|----------:|
| runs                                                                     |        33 |
| training attempt rows                                                    | 1,532,280 |
| rows with outcome status graded                                          |   130,333 |
| rows with outcome status infra_error                                     |     1,860 |
| rows with outcome status invalid_task                                    |        31 |
| rows with outcome status submission_failure                              |     4,841 |
| rows with outcome status unavailable                                     | 1,395,215 |
| repetitions (last retries)                                               | 1,521,489 |
| attempts labelled pass                                                   |    85,042 |
| attempts labelled fail                                                   |    43,988 |
| attempts labelled partial                                                |     1,303 |
| attempts with a stored reward                                            |   135,174 |
| repetitions read on an earlier retry only                                |         0 |
| groups read                                                              |    18,577 |
| eligible groups                                                          |    16,557 |
| eligible groups with 8 counted attempts                                  |    14,486 |
| tasks with an eligible group                                             |     6,139 |
| eligible groups at step 1                                                |     5,543 |
| screen groups                                                            |     5,206 |
| screen groups with fewer than 8 counted attempts                         |       895 |
| same-cap ordered screen pairs                                            |    29,032 |
| tasks in same-cap screen pairs                                           |       922 |
| task ids read                                                            |     6,475 |
| task ids read at two or more caps                                        |       696 |
| task ids read under two or more task-set identities (input_row.identity) |     1,026 |

## Group states by source (`class_shares.csv`)

| scope     | source                                                |   groups |   tasks |   runs |   all-fail |   informative |   all-pass |   mean_pass_rate |
|:----------|:------------------------------------------------------|---------:|--------:|-------:|-----------:|--------------:|-----------:|-----------------:|
| all steps | pooled                                                |   16,557 |   6,139 |     32 |      0.222 |         0.343 |      0.435 |            0.641 |
| all steps | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |    1,655 |     393 |      9 |      0.152 |         0.195 |      0.653 |            0.775 |
| all steps | contrastive_solver                                    |    2,817 |     801 |     31 |      0.556 |         0.400 |      0.043 |            0.225 |
| all steps | goedel-iter1                                          |       22 |      17 |      6 |      1.000 |         0.000 |      0.000 |            0.000 |
| all steps | goedel-iter2                                          |       45 |      32 |      7 |      1.000 |         0.000 |      0.000 |            0.000 |
| all steps | multi_solver                                          |      894 |     257 |     30 |      0.447 |         0.367 |      0.186 |            0.390 |
| all steps | nemotron-terminal-pivot                               |    1,303 |     621 |      9 |      0.016 |         0.400 |      0.584 |            0.856 |
| all steps | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       65 |      49 |      3 |      0.154 |         0.615 |      0.231 |            0.508 |
| all steps | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    3,171 |   1,339 |     26 |      0.054 |         0.371 |      0.575 |            0.852 |
| all steps | polaris-53k                                           |    2,997 |   1,316 |     26 |      0.164 |         0.222 |      0.614 |            0.749 |
| all steps | swe-rebench-v2-1-repaired                             |    2,249 |     891 |     19 |      0.209 |         0.546 |      0.244 |            0.548 |
| all steps | tasktrove-curriculum_easy                             |    1,339 |     423 |      9 |      0.170 |         0.201 |      0.629 |            0.758 |
| step 1    | pooled                                                |    5,543 |   1,046 |     32 |      0.232 |         0.359 |      0.409 |            0.615 |
| step 1    | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |      9 |      0.160 |         0.236 |      0.605 |            0.754 |
| step 1    | contrastive_solver                                    |    1,076 |     150 |     31 |      0.526 |         0.434 |      0.040 |            0.231 |
| step 1    | goedel-iter1                                          |       16 |      11 |      5 |      1.000 |         0.000 |      0.000 |            0.000 |
| step 1    | goedel-iter2                                          |       33 |      22 |      6 |      1.000 |         0.000 |      0.000 |            0.000 |
| step 1    | multi_solver                                          |      314 |      47 |     30 |      0.369 |         0.487 |      0.143 |            0.407 |
| step 1    | nemotron-terminal-pivot                               |      431 |      96 |      9 |      0.009 |         0.387 |      0.603 |            0.860 |
| step 1    | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       32 |      19 |      3 |      0.094 |         0.594 |      0.312 |            0.612 |
| step 1    | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    1,054 |     182 |     26 |      0.056 |         0.336 |      0.608 |            0.855 |
| step 1    | polaris-53k                                           |      896 |     134 |     26 |      0.132 |         0.165 |      0.703 |            0.806 |
| step 1    | swe-rebench-v2-1-repaired                             |      904 |     193 |     19 |      0.270 |         0.570 |      0.160 |            0.462 |
| step 1    | tasktrove-curriculum_easy                             |      405 |     140 |      9 |      0.160 |         0.193 |      0.647 |            0.773 |
| steps 2+  | pooled                                                |   11,014 |   5,439 |      6 |      0.218 |         0.335 |      0.448 |            0.654 |
| steps 2+  | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |    1,273 |     381 |      2 |      0.150 |         0.182 |      0.668 |            0.782 |
| steps 2+  | contrastive_solver                                    |    1,741 |     744 |      6 |      0.575 |         0.380 |      0.045 |            0.221 |
| steps 2+  | goedel-iter1                                          |        6 |       6 |      1 |      1.000 |         0.000 |      0.000 |            0.000 |
| steps 2+  | goedel-iter2                                          |       12 |      12 |      1 |      1.000 |         0.000 |      0.000 |            0.000 |
| steps 2+  | multi_solver                                          |      580 |     240 |      6 |      0.490 |         0.302 |      0.209 |            0.380 |
| steps 2+  | nemotron-terminal-pivot                               |      872 |     526 |      3 |      0.019 |         0.406 |      0.575 |            0.854 |
| steps 2+  | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       33 |      33 |      1 |      0.212 |         0.636 |      0.152 |            0.407 |
| steps 2+  | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    2,117 |   1,193 |      6 |      0.053 |         0.388 |      0.559 |            0.851 |
| steps 2+  | polaris-53k                                           |    2,101 |   1,191 |      6 |      0.178 |         0.246 |      0.576 |            0.725 |
| steps 2+  | swe-rebench-v2-1-repaired                             |    1,345 |     728 |      3 |      0.169 |         0.531 |      0.300 |            0.605 |
| steps 2+  | tasktrove-curriculum_easy                             |      934 |     385 |      3 |      0.175 |         0.204 |      0.621 |            0.752 |

## Variance of the pass rate and of `informative` over screen groups (`variance.csv`)

Shares of the total variance: source, task inside source, and draw (run to run at one cap). Inside a source the task and draw shares add to 1.

| value       | source                                                |   groups |   tasks |   units_with_repeats |   total_variance | source_share         | task_share            | draw_share           | binomial_draw_share   |
|:------------|:------------------------------------------------------|---------:|--------:|---------------------:|-----------------:|:---------------------|:----------------------|:---------------------|:----------------------|
| pass_rate   | pooled                                                |    5,206 |   1,046 |                  934 |            0.175 | 0.360 [0.310, 0.423] | 0.587 [0.525, 0.636]  | 0.054 [0.047, 0.062] | 0.051 [0.046, 0.058]  |
| pass_rate   | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |                   52 |            0.147 | nan [nan, nan]       | 0.963 [0.927, 0.982]  | 0.037 [0.018, 0.073] | 0.038 [0.019, 0.074]  |
| pass_rate   | contrastive_solver                                    |      995 |     150 |                  160 |            0.088 | nan [nan, nan]       | 0.832 [0.770, 0.882]  | 0.168 [0.118, 0.230] | 0.141 [0.105, 0.186]  |
| pass_rate   | goedel-iter1                                          |       15 |      11 |                    3 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| pass_rate   | goedel-iter2                                          |       32 |      22 |                    7 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| pass_rate   | multi_solver                                          |      288 |      47 |                   47 |            0.146 | nan [nan, nan]       | 0.909 [0.848, 0.949]  | 0.091 [0.051, 0.152] | 0.095 [0.054, 0.163]  |
| pass_rate   | nemotron-terminal-pivot                               |      431 |      96 |                   96 |            0.054 | nan [nan, nan]       | 0.835 [0.734, 0.887]  | 0.165 [0.113, 0.266] | 0.176 [0.127, 0.277]  |
| pass_rate   | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       32 |      19 |                    7 |            0.137 | nan [nan, nan]       | 0.968 [0.927, 0.997]  | 0.032 [0.003, 0.073] | 0.125 [0.069, 0.253]  |
| pass_rate   | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    1,006 |     182 |                  174 |            0.084 | nan [nan, nan]       | 0.930 [0.898, 0.953]  | 0.070 [0.047, 0.102] | 0.075 [0.054, 0.108]  |
| pass_rate   | polaris-53k                                           |      855 |     134 |                  126 |            0.135 | nan [nan, nan]       | 0.977 [0.964, 0.985]  | 0.023 [0.015, 0.036] | 0.028 [0.019, 0.044]  |
| pass_rate   | swe-rebench-v2-1-repaired                             |      765 |     193 |                  163 |            0.146 | nan [nan, nan]       | 0.873 [0.837, 0.900]  | 0.127 [0.100, 0.163] | 0.107 [0.088, 0.135]  |
| pass_rate   | tasktrove-curriculum_easy                             |      405 |     140 |                   99 |            0.143 | nan [nan, nan]       | 0.963 [0.931, 0.984]  | 0.037 [0.016, 0.069] | 0.033 [0.020, 0.054]  |
| informative | pooled                                                |    5,206 |   1,046 |                  934 |            0.227 | 0.083 [0.064, 0.115] | 0.537 [0.496, 0.568]  | 0.380 [0.346, 0.416] | nan [nan, nan]        |
| informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |                   52 |            0.180 | nan [nan, nan]       | 0.511 [0.292, 0.664]  | 0.489 [0.336, 0.708] | nan [nan, nan]        |
| informative | contrastive_solver                                    |      995 |     150 |                  160 |            0.242 | nan [nan, nan]       | 0.725 [0.643, 0.800]  | 0.275 [0.200, 0.357] | nan [nan, nan]        |
| informative | goedel-iter1                                          |       15 |      11 |                    3 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| informative | goedel-iter2                                          |       32 |      22 |                    7 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| informative | multi_solver                                          |      288 |      47 |                   47 |            0.248 | nan [nan, nan]       | 0.799 [0.641, 0.924]  | 0.201 [0.076, 0.359] | nan [nan, nan]        |
| informative | nemotron-terminal-pivot                               |      431 |      96 |                   96 |            0.237 | nan [nan, nan]       | 0.524 [0.411, 0.626]  | 0.476 [0.374, 0.589] | nan [nan, nan]        |
| informative | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       32 |      19 |                    7 |            0.241 | nan [nan, nan]       | 0.112 [-0.821, 1.000] | 0.888 [0.000, 1.821] | nan [nan, nan]        |
| informative | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    1,006 |     182 |                  174 |            0.224 | nan [nan, nan]       | 0.617 [0.531, 0.693]  | 0.383 [0.307, 0.469] | nan [nan, nan]        |
| informative | polaris-53k                                           |      855 |     134 |                  126 |            0.139 | nan [nan, nan]       | 0.457 [0.334, 0.567]  | 0.543 [0.433, 0.666] | nan [nan, nan]        |
| informative | swe-rebench-v2-1-repaired                             |      765 |     193 |                  163 |            0.244 | nan [nan, nan]       | 0.395 [0.308, 0.486]  | 0.605 [0.514, 0.692] | nan [nan, nan]        |
| informative | tasktrove-curriculum_easy                             |      405 |     140 |                   99 |            0.156 | nan [nan, nan]       | 0.630 [0.481, 0.751]  | 0.370 [0.249, 0.519] | nan [nan, nan]        |

## Group-informative curve against the measured informative share (`curve.csv`)

| scope     | level   | bin                                                   |   groups |   tasks |   pass_rate |   curve_at_bin_rate |   informative_share |   curve_over_tasks |   mean_n |
|:----------|:--------|:------------------------------------------------------|---------:|--------:|------------:|--------------------:|--------------------:|-------------------:|---------:|
| all steps | pooled  | all                                                   |   16,557 |   6,139 |       0.644 |               0.967 |               0.343 |              0.312 |    7.839 |
| all steps | source  | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |    1,655 |     393 |       0.777 |               0.864 |               0.195 |              0.188 |    7.932 |
| all steps | source  | contrastive_solver                                    |    2,817 |     801 |       0.228 |               0.863 |               0.400 |              0.411 |    7.739 |
| all steps | source  | multi_solver                                          |      894 |     257 |       0.395 |               0.978 |               0.367 |              0.380 |    7.730 |
| all steps | source  | nemotron-terminal-pivot                               |    1,303 |     621 |       0.857 |               0.706 |               0.400 |              0.369 |    7.950 |
| all steps | source  | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    3,171 |   1,339 |       0.852 |               0.714 |               0.371 |              0.256 |    7.859 |
| all steps | source  | polaris-53k                                           |    2,997 |   1,316 |       0.747 |               0.898 |               0.222 |              0.201 |    7.859 |
| all steps | source  | swe-rebench-v2-1-repaired                             |    2,249 |     891 |       0.550 |               0.988 |               0.546 |              0.525 |    7.828 |
| all steps | source  | tasktrove-curriculum_easy                             |    1,339 |     423 |       0.759 |               0.886 |               0.201 |              0.190 |    7.904 |
| all steps | subtype | contrastive_solver / data-processing                  |      278 |      63 |       0.302 |               0.936 |               0.629 |              0.631 |    7.741 |
| all steps | subtype | contrastive_solver / data-science                     |      150 |      36 |       0.275 |               0.915 |               0.520 |              0.542 |    7.740 |
| all steps | subtype | contrastive_solver / debugging                        |      175 |      65 |       0.264 |               0.907 |               0.371 |              0.359 |    7.800 |
| all steps | subtype | contrastive_solver / file-operations                  |      185 |      52 |       0.157 |               0.727 |               0.395 |              0.414 |    7.654 |
| all steps | subtype | contrastive_solver / scientific-computing             |      254 |      72 |       0.215 |               0.842 |               0.409 |              0.400 |    7.685 |
| all steps | subtype | contrastive_solver / security                         |      123 |      31 |       0.221 |               0.856 |               0.439 |              0.465 |    7.789 |
| all steps | subtype | contrastive_solver / software-engineering             |    1,049 |     313 |       0.242 |               0.881 |               0.400 |              0.397 |    7.735 |
| all steps | subtype | contrastive_solver / system-administration            |      276 |      67 |       0.122 |               0.636 |               0.159 |              0.257 |    7.750 |
| all steps | subtype | multi_solver / software-engineering                   |      331 |     100 |       0.421 |               0.983 |               0.302 |              0.317 |    7.695 |
| step 1    | pooled  | all                                                   |    5,543 |   1,046 |       0.619 |               0.974 |               0.359 |              0.340 |    7.768 |
| step 1    | source  | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |       0.758 |               0.886 |               0.236 |              0.229 |    7.877 |
| step 1    | source  | contrastive_solver                                    |    1,076 |     150 |       0.232 |               0.867 |               0.434 |              0.452 |    7.683 |
| step 1    | source  | multi_solver                                          |      314 |      47 |       0.408 |               0.980 |               0.487 |              0.493 |    7.704 |
| step 1    | source  | nemotron-terminal-pivot                               |      431 |      96 |       0.861 |               0.697 |               0.387 |              0.377 |    7.961 |
| step 1    | source  | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    1,054 |     182 |       0.855 |               0.707 |               0.336 |              0.240 |    7.869 |
| step 1    | source  | polaris-53k                                           |      896 |     134 |       0.804 |               0.817 |               0.165 |              0.158 |    7.790 |
| step 1    | source  | swe-rebench-v2-1-repaired                             |      904 |     193 |       0.463 |               0.987 |               0.570 |              0.563 |    7.645 |
| step 1    | source  | tasktrove-curriculum_easy                             |      405 |     140 |       0.774 |               0.867 |               0.193 |              0.181 |    7.901 |
| step 1    | subtype | contrastive_solver / data-processing                  |      140 |      17 |       0.319 |               0.946 |               0.743 |              0.730 |    7.686 |
| step 1    | subtype | contrastive_solver / software-engineering             |      366 |      54 |       0.237 |               0.873 |               0.396 |              0.395 |    7.686 |
| step 1    | subtype | contrastive_solver / system-administration            |      145 |      17 |       0.215 |               0.845 |               0.262 |              0.364 |    7.738 |
| step 1    | subtype | multi_solver / software-engineering                   |      109 |      18 |       0.323 |               0.948 |               0.413 |              0.395 |    7.633 |

## Cross-run screen at step 1 (`screen.csv`, `screen_classes.csv`)

R_k keeps a task whose first k counted attempts in run A are not all equal; the target is the state of the task's screen group in another run B at the same cap. Weighting `task` gives each task weight 1 over its ordered pairs, `pair` gives each pair weight 1. Sources with at least 40 paired tasks.

| weighting   | source                                                | rule   |   pairs |   tasks |   screens_with_fewer_than_k | kept_share           | informative_share    | informative_share_if_kept   | share_of_informative_kept   | informative_share_if_dropped   |
|:------------|:------------------------------------------------------|:-------|--------:|--------:|----------------------------:|:---------------------|:---------------------|:----------------------------|:----------------------------|:-------------------------------|
| task        | pooled                                                | R_2    |  29,032 |     922 |                           0 | 0.149 [0.134, 0.164] | 0.359 [0.334, 0.383] | 0.799 [0.766, 0.830]        | 0.332 [0.304, 0.358]        | 0.282 [0.260, 0.304]           |
| task        | pooled                                                | R_4    |  29,032 |     922 |                           0 | 0.273 [0.253, 0.295] | 0.359 [0.334, 0.383] | 0.792 [0.764, 0.818]        | 0.603 [0.573, 0.633]        | 0.196 [0.179, 0.214]           |
| task        | pooled                                                | R_8    |  29,032 |     922 |                       4,778 | 0.359 [0.334, 0.383] | 0.359 [0.334, 0.383] | 0.753 [0.723, 0.779]        | 0.753 [0.723, 0.779]        | 0.139 [0.124, 0.154]           |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_2    |   2,730 |      52 |                           0 | 0.078 [0.040, 0.118] | 0.247 [0.160, 0.339] | 0.651 [0.421, 0.807]        | 0.206 [0.104, 0.299]        | 0.212 [0.141, 0.295]           |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_4    |   2,730 |      52 |                           0 | 0.148 [0.088, 0.212] | 0.247 [0.160, 0.339] | 0.667 [0.456, 0.816]        | 0.400 [0.256, 0.504]        | 0.174 [0.118, 0.240]           |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_8    |   2,730 |      52 |                         273 | 0.247 [0.160, 0.339] | 0.247 [0.160, 0.339] | 0.612 [0.409, 0.759]        | 0.612 [0.409, 0.759]        | 0.127 [0.081, 0.185]           |
| task        | contrastive_solver                                    | R_2    |   6,078 |     148 |                           0 | 0.162 [0.123, 0.204] | 0.323 [0.258, 0.390] | 0.905 [0.862, 0.940]        | 0.454 [0.389, 0.514]        | 0.211 [0.163, 0.264]           |
| task        | contrastive_solver                                    | R_4    |   6,078 |     148 |                           0 | 0.267 [0.211, 0.328] | 0.323 [0.258, 0.390] | 0.873 [0.818, 0.914]        | 0.721 [0.654, 0.778]        | 0.123 [0.090, 0.162]           |
| task        | contrastive_solver                                    | R_8    |   6,078 |     148 |                       1,550 | 0.323 [0.258, 0.390] | 0.323 [0.258, 0.390] | 0.849 [0.791, 0.895]        | 0.849 [0.791, 0.895]        | 0.072 [0.049, 0.099]           |
| task        | multi_solver                                          | R_2    |   1,630 |      47 |                           0 | 0.176 [0.100, 0.257] | 0.340 [0.211, 0.473] | 0.927 [0.827, 0.986]        | 0.479 [0.361, 0.578]        | 0.215 [0.130, 0.320]           |
| task        | multi_solver                                          | R_4    |   1,630 |      47 |                           0 | 0.282 [0.172, 0.398] | 0.340 [0.211, 0.473] | 0.916 [0.828, 0.973]        | 0.758 [0.639, 0.840]        | 0.115 [0.061, 0.187]           |
| task        | multi_solver                                          | R_8    |   1,630 |      47 |                         461 | 0.340 [0.211, 0.473] | 0.340 [0.211, 0.473] | 0.894 [0.798, 0.958]        | 0.894 [0.798, 0.958]        | 0.055 [0.020, 0.100]           |
| task        | nemotron-terminal-pivot                               | R_2    |   1,530 |      96 |                           0 | 0.151 [0.109, 0.194] | 0.394 [0.314, 0.475] | 0.721 [0.609, 0.811]        | 0.276 [0.209, 0.338]        | 0.336 [0.263, 0.413]           |
| task        | nemotron-terminal-pivot                               | R_4    |   1,530 |      96 |                           0 | 0.278 [0.214, 0.346] | 0.394 [0.314, 0.475] | 0.742 [0.647, 0.816]        | 0.524 [0.432, 0.606]        | 0.260 [0.200, 0.330]           |
| task        | nemotron-terminal-pivot                               | R_8    |   1,530 |      96 |                          31 | 0.394 [0.314, 0.475] | 0.394 [0.314, 0.475] | 0.710 [0.621, 0.780]        | 0.710 [0.621, 0.780]        | 0.189 [0.138, 0.245]           |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_2    |   5,264 |     174 |                           0 | 0.160 [0.126, 0.197] | 0.383 [0.325, 0.444] | 0.803 [0.716, 0.873]        | 0.336 [0.270, 0.399]        | 0.303 [0.252, 0.357]           |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_4    |   5,264 |     174 |                           0 | 0.283 [0.232, 0.336] | 0.383 [0.325, 0.444] | 0.801 [0.736, 0.859]        | 0.592 [0.519, 0.660]        | 0.218 [0.177, 0.262]           |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_8    |   5,264 |     174 |                         496 | 0.383 [0.325, 0.444] | 0.383 [0.325, 0.444] | 0.753 [0.686, 0.813]        | 0.753 [0.686, 0.813]        | 0.153 [0.119, 0.190]           |
| task        | polaris-53k                                           | R_2    |   7,116 |     126 |                           0 | 0.106 [0.072, 0.143] | 0.235 [0.181, 0.294] | 0.667 [0.522, 0.779]        | 0.300 [0.209, 0.385]        | 0.184 [0.139, 0.233]           |
| task        | polaris-53k                                           | R_4    |   7,116 |     126 |                           0 | 0.176 [0.129, 0.228] | 0.235 [0.181, 0.294] | 0.617 [0.478, 0.722]        | 0.462 [0.343, 0.555]        | 0.154 [0.116, 0.198]           |
| task        | polaris-53k                                           | R_8    |   7,116 |     126 |                       1,016 | 0.235 [0.181, 0.294] | 0.235 [0.181, 0.294] | 0.576 [0.448, 0.673]        | 0.576 [0.448, 0.673]        | 0.130 [0.096, 0.172]           |
| task        | swe-rebench-v2-1-repaired                             | R_2    |   3,540 |     163 |                           0 | 0.243 [0.201, 0.286] | 0.608 [0.550, 0.664] | 0.791 [0.716, 0.855]        | 0.316 [0.262, 0.371]        | 0.549 [0.482, 0.614]           |
| task        | swe-rebench-v2-1-repaired                             | R_4    |   3,540 |     163 |                           0 | 0.490 [0.432, 0.544] | 0.608 [0.550, 0.664] | 0.807 [0.751, 0.857]        | 0.651 [0.588, 0.706]        | 0.416 [0.347, 0.489]           |
| task        | swe-rebench-v2-1-repaired                             | R_8    |   3,540 |     163 |                         812 | 0.608 [0.550, 0.664] | 0.608 [0.550, 0.664] | 0.792 [0.734, 0.840]        | 0.792 [0.734, 0.840]        | 0.322 [0.250, 0.397]           |
| task        | tasktrove-curriculum_easy                             | R_2    |   1,094 |      99 |                           0 | 0.049 [0.023, 0.080] | 0.178 [0.120, 0.242] | 0.791 [0.638, 0.919]        | 0.217 [0.116, 0.317]        | 0.147 [0.098, 0.203]           |
| task        | tasktrove-curriculum_easy                             | R_4    |   1,094 |      99 |                           0 | 0.123 [0.077, 0.173] | 0.178 [0.120, 0.242] | 0.744 [0.593, 0.852]        | 0.513 [0.379, 0.626]        | 0.099 [0.065, 0.139]           |
| task        | tasktrove-curriculum_easy                             | R_8    |   1,094 |      99 |                          97 | 0.178 [0.120, 0.242] | 0.178 [0.120, 0.242] | 0.664 [0.513, 0.784]        | 0.664 [0.513, 0.784]        | 0.073 [0.044, 0.107]           |
| pair        | pooled                                                | R_2    |  29,032 |     922 |                           0 | 0.144 [0.125, 0.164] | 0.322 [0.289, 0.358] | 0.787 [0.746, 0.826]        | 0.350 [0.319, 0.382]        | 0.245 [0.218, 0.273]           |
| pair        | pooled                                                | R_4    |  29,032 |     922 |                           0 | 0.247 [0.219, 0.276] | 0.322 [0.289, 0.358] | 0.771 [0.732, 0.808]        | 0.590 [0.553, 0.627]        | 0.175 [0.155, 0.197]           |
| pair        | pooled                                                | R_8    |  29,032 |     922 |                       4,778 | 0.322 [0.289, 0.358] | 0.322 [0.289, 0.358] | 0.733 [0.695, 0.769]        | 0.733 [0.695, 0.769]        | 0.127 [0.109, 0.145]           |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_2    |   2,730 |      52 |                           0 | 0.088 [0.045, 0.138] | 0.226 [0.137, 0.326] | 0.650 [0.396, 0.804]        | 0.253 [0.132, 0.354]        | 0.185 [0.117, 0.264]           |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_4    |   2,730 |      52 |                           0 | 0.139 [0.075, 0.211] | 0.226 [0.137, 0.326] | 0.689 [0.454, 0.819]        | 0.423 [0.247, 0.533]        | 0.151 [0.099, 0.213]           |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_8    |   2,730 |      52 |                         273 | 0.226 [0.137, 0.326] | 0.226 [0.137, 0.326] | 0.626 [0.397, 0.764]        | 0.626 [0.397, 0.764]        | 0.109 [0.069, 0.156]           |
| pair        | contrastive_solver                                    | R_2    |   6,078 |     148 |                           0 | 0.247 [0.194, 0.304] | 0.480 [0.397, 0.566] | 0.856 [0.770, 0.922]        | 0.441 [0.374, 0.502]        | 0.357 [0.287, 0.432]           |
| pair        | contrastive_solver                                    | R_4    |   6,078 |     148 |                           0 | 0.400 [0.326, 0.474] | 0.480 [0.397, 0.566] | 0.837 [0.749, 0.907]        | 0.697 [0.619, 0.766]        | 0.243 [0.186, 0.299]           |
| pair        | contrastive_solver                                    | R_8    |   6,078 |     148 |                       1,550 | 0.480 [0.397, 0.566] | 0.480 [0.397, 0.566] | 0.827 [0.743, 0.894]        | 0.827 [0.743, 0.894]        | 0.160 [0.105, 0.213]           |
| pair        | multi_solver                                          | R_2    |   1,630 |      47 |                           0 | 0.269 [0.165, 0.374] | 0.504 [0.333, 0.682] | 0.904 [0.759, 0.990]        | 0.482 [0.371, 0.577]        | 0.357 [0.217, 0.526]           |
| pair        | multi_solver                                          | R_4    |   1,630 |      47 |                           0 | 0.423 [0.272, 0.578] | 0.504 [0.333, 0.682] | 0.900 [0.768, 0.978]        | 0.755 [0.634, 0.837]        | 0.214 [0.118, 0.342]           |
| pair        | multi_solver                                          | R_8    |   1,630 |      47 |                         461 | 0.504 [0.333, 0.682] | 0.504 [0.333, 0.682] | 0.886 [0.755, 0.964]        | 0.886 [0.755, 0.964]        | 0.116 [0.038, 0.219]           |
| pair        | nemotron-terminal-pivot                               | R_2    |   1,530 |      96 |                           0 | 0.146 [0.108, 0.188] | 0.380 [0.300, 0.462] | 0.705 [0.587, 0.800]        | 0.272 [0.211, 0.329]        | 0.324 [0.251, 0.403]           |
| pair        | nemotron-terminal-pivot                               | R_4    |   1,530 |      96 |                           0 | 0.263 [0.202, 0.328] | 0.380 [0.300, 0.462] | 0.737 [0.642, 0.812]        | 0.511 [0.424, 0.593]        | 0.252 [0.192, 0.324]           |
| pair        | nemotron-terminal-pivot                               | R_8    |   1,530 |      96 |                          31 | 0.380 [0.300, 0.462] | 0.380 [0.300, 0.462] | 0.706 [0.615, 0.779]        | 0.706 [0.615, 0.779]        | 0.180 [0.133, 0.237]           |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_2    |   5,264 |     174 |                           0 | 0.130 [0.095, 0.173] | 0.293 [0.229, 0.363] | 0.803 [0.708, 0.875]        | 0.358 [0.288, 0.424]        | 0.216 [0.168, 0.272]           |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_4    |   5,264 |     174 |                           0 | 0.225 [0.170, 0.288] | 0.293 [0.229, 0.363] | 0.777 [0.693, 0.843]        | 0.596 [0.509, 0.673]        | 0.152 [0.118, 0.194]           |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_8    |   5,264 |     174 |                         496 | 0.293 [0.229, 0.363] | 0.293 [0.229, 0.363] | 0.729 [0.646, 0.800]        | 0.729 [0.646, 0.800]        | 0.112 [0.084, 0.147]           |
| pair        | polaris-53k                                           | R_2    |   7,116 |     126 |                           0 | 0.043 [0.021, 0.073] | 0.113 [0.071, 0.165] | 0.593 [0.371, 0.723]        | 0.226 [0.104, 0.342]        | 0.091 [0.059, 0.132]           |
| pair        | polaris-53k                                           | R_4    |   7,116 |     126 |                           0 | 0.075 [0.043, 0.116] | 0.113 [0.071, 0.165] | 0.527 [0.336, 0.650]        | 0.349 [0.197, 0.476]        | 0.079 [0.052, 0.113]           |
| pair        | polaris-53k                                           | R_8    |   7,116 |     126 |                       1,016 | 0.113 [0.071, 0.165] | 0.113 [0.071, 0.165] | 0.449 [0.279, 0.573]        | 0.449 [0.279, 0.573]        | 0.070 [0.046, 0.099]           |
| pair        | swe-rebench-v2-1-repaired                             | R_2    |   3,540 |     163 |                           0 | 0.195 [0.149, 0.245] | 0.521 [0.441, 0.609] | 0.703 [0.618, 0.781]        | 0.263 [0.212, 0.315]        | 0.478 [0.398, 0.567]           |
| pair        | swe-rebench-v2-1-repaired                             | R_4    |   3,540 |     163 |                           0 | 0.391 [0.321, 0.471] | 0.521 [0.441, 0.609] | 0.709 [0.626, 0.778]        | 0.531 [0.450, 0.608]        | 0.401 [0.328, 0.486]           |
| pair        | swe-rebench-v2-1-repaired                             | R_8    |   3,540 |     163 |                         812 | 0.521 [0.441, 0.609] | 0.521 [0.441, 0.609] | 0.690 [0.610, 0.763]        | 0.690 [0.610, 0.763]        | 0.338 [0.270, 0.419]           |
| pair        | tasktrove-curriculum_easy                             | R_2    |   1,094 |      99 |                           0 | 0.072 [0.025, 0.131] | 0.206 [0.121, 0.296] | 0.810 [0.667, 0.901]        | 0.284 [0.126, 0.403]        | 0.159 [0.096, 0.230]           |
| pair        | tasktrove-curriculum_easy                             | R_4    |   1,094 |      99 |                           0 | 0.151 [0.082, 0.225] | 0.206 [0.121, 0.296] | 0.770 [0.629, 0.864]        | 0.564 [0.429, 0.672]        | 0.105 [0.063, 0.159]           |
| pair        | tasktrove-curriculum_easy                             | R_8    |   1,094 |      99 |                          97 | 0.206 [0.121, 0.296] | 0.206 [0.121, 0.296] | 0.729 [0.589, 0.826]        | 0.729 [0.589, 0.826]        | 0.070 [0.039, 0.109]           |

State in run B given the state of the first 8 counted attempts in run A:

| weighting   | source                                                | state_a     |   pairs |   tasks | b_all-fail           | b_informative        | b_all-pass           |
|:------------|:------------------------------------------------------|:------------|--------:|--------:|:---------------------|:---------------------|:---------------------|
| task        | pooled                                                | all-fail    |   5,868 |     292 | 0.888 [0.864, 0.910] | 0.112 [0.090, 0.136] | 0.000 [0.000, 0.000] |
| task        | pooled                                                | informative |   9,360 |     506 | 0.080 [0.065, 0.098] | 0.753 [0.723, 0.779] | 0.167 [0.145, 0.190] |
| task        | pooled                                                | all-pass    |  13,804 |     448 | 0.000 [0.000, 0.000] | 0.157 [0.137, 0.178] | 0.843 [0.822, 0.863] |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-fail    |     431 |       9 | 0.867 [0.752, 0.952] | 0.133 [0.048, 0.248] | 0.000 [0.000, 0.000] |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | informative |     617 |      29 | 0.080 [0.021, 0.172] | 0.612 [0.409, 0.759] | 0.308 [0.176, 0.495] |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-pass    |   1,682 |      38 | 0.000 [0.000, 0.000] | 0.125 [0.070, 0.197] | 0.875 [0.803, 0.930] |
| task        | contrastive_solver                                    | all-fail    |   2,926 |     115 | 0.937 [0.910, 0.960] | 0.063 [0.040, 0.090] | 0.000 [0.000, 0.000] |
| task        | contrastive_solver                                    | informative |   2,920 |      65 | 0.126 [0.082, 0.184] | 0.849 [0.791, 0.895] | 0.025 [0.008, 0.047] |
| task        | contrastive_solver                                    | all-pass    |     232 |       9 | 0.000 [0.000, 0.000] | 0.297 [0.125, 0.717] | 0.703 [0.283, 0.875] |
| task        | multi_solver                                          | all-fail    |     541 |      27 | 0.988 [0.966, 1.000] | 0.012 [0.000, 0.034] | 0.000 [0.000, 0.000] |
| task        | multi_solver                                          | informative |     822 |      20 | 0.019 [0.000, 0.050] | 0.894 [0.798, 0.958] | 0.086 [0.025, 0.180] |
| task        | multi_solver                                          | all-pass    |     267 |       8 | 0.000 [0.000, 0.000] | 0.243 [0.103, 0.463] | 0.757 [0.537, 0.897] |
| task        | nemotron-terminal-pivot                               | all-fail    |      15 |       3 | 0.118 [0.000, 0.250] | 0.882 [0.750, 1.000] | 0.000 [0.000, 0.000] |
| task        | nemotron-terminal-pivot                               | informative |     581 |      60 | 0.020 [0.000, 0.045] | 0.710 [0.621, 0.780] | 0.270 [0.199, 0.359] |
| task        | nemotron-terminal-pivot                               | all-pass    |     934 |      76 | 0.000 [0.000, 0.000] | 0.179 [0.128, 0.234] | 0.821 [0.766, 0.872] |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-fail    |     237 |      19 | 0.781 [0.608, 0.897] | 0.219 [0.103, 0.392] | 0.000 [0.000, 0.000] |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | informative |   1,540 |     104 | 0.046 [0.020, 0.077] | 0.753 [0.686, 0.813] | 0.201 [0.149, 0.258] |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-pass    |   3,487 |     116 | 0.000 [0.000, 0.000] | 0.143 [0.108, 0.181] | 0.857 [0.819, 0.892] |
| task        | polaris-53k                                           | all-fail    |     840 |      29 | 0.869 [0.776, 0.937] | 0.131 [0.063, 0.224] | 0.000 [0.000, 0.000] |
| task        | polaris-53k                                           | informative |     802 |      62 | 0.103 [0.050, 0.170] | 0.576 [0.448, 0.673] | 0.321 [0.229, 0.442] |
| task        | polaris-53k                                           | all-pass    |   5,474 |      86 | 0.000 [0.000, 0.000] | 0.130 [0.092, 0.179] | 0.870 [0.821, 0.908] |
| task        | swe-rebench-v2-1-repaired                             | all-fail    |     653 |      61 | 0.763 [0.678, 0.840] | 0.237 [0.160, 0.322] | 0.000 [0.000, 0.000] |
| task        | swe-rebench-v2-1-repaired                             | informative |   1,846 |     133 | 0.107 [0.071, 0.149] | 0.792 [0.734, 0.840] | 0.101 [0.069, 0.139] |
| task        | swe-rebench-v2-1-repaired                             | all-pass    |   1,041 |      38 | 0.000 [0.000, 0.000] | 0.524 [0.407, 0.668] | 0.476 [0.332, 0.593] |
| task        | tasktrove-curriculum_easy                             | all-fail    |     188 |      18 | 0.914 [0.817, 0.977] | 0.086 [0.023, 0.183] | 0.000 [0.000, 0.000] |
| task        | tasktrove-curriculum_easy                             | informative |     225 |      28 | 0.074 [0.019, 0.151] | 0.664 [0.513, 0.784] | 0.262 [0.147, 0.399] |
| task        | tasktrove-curriculum_easy                             | all-pass    |     681 |      73 | 0.000 [0.000, 0.000] | 0.070 [0.037, 0.110] | 0.930 [0.890, 0.963] |
| pair        | pooled                                                | all-fail    |   5,868 |     292 | 0.857 [0.818, 0.895] | 0.143 [0.105, 0.182] | 0.000 [0.000, 0.000] |
| pair        | pooled                                                | informative |   9,360 |     506 | 0.090 [0.064, 0.119] | 0.733 [0.695, 0.769] | 0.177 [0.148, 0.209] |
| pair        | pooled                                                | all-pass    |  13,804 |     448 | 0.000 [0.000, 0.000] | 0.120 [0.102, 0.141] | 0.880 [0.859, 0.898] |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-fail    |     431 |       9 | 0.882 [0.772, 0.958] | 0.118 [0.042, 0.228] | 0.000 [0.000, 0.000] |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | informative |     617 |      29 | 0.083 [0.023, 0.189] | 0.626 [0.397, 0.764] | 0.292 [0.171, 0.480] |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-pass    |   1,682 |      38 | 0.000 [0.000, 0.000] | 0.107 [0.060, 0.163] | 0.893 [0.837, 0.940] |
| pair        | contrastive_solver                                    | all-fail    |   2,926 |     115 | 0.855 [0.799, 0.915] | 0.145 [0.085, 0.201] | 0.000 [0.000, 0.000] |
| pair        | contrastive_solver                                    | informative |   2,920 |      65 | 0.145 [0.080, 0.228] | 0.827 [0.743, 0.894] | 0.028 [0.007, 0.058] |
| pair        | contrastive_solver                                    | all-pass    |     232 |       9 | 0.000 [0.000, 0.000] | 0.353 [0.153, 0.700] | 0.647 [0.300, 0.847] |
| pair        | multi_solver                                          | all-fail    |     541 |      27 | 0.980 [0.931, 1.000] | 0.020 [0.000, 0.069] | 0.000 [0.000, 0.000] |
| pair        | multi_solver                                          | informative |     822 |      20 | 0.013 [0.000, 0.038] | 0.886 [0.755, 0.964] | 0.101 [0.026, 0.233] |
| pair        | multi_solver                                          | all-pass    |     267 |       8 | 0.000 [0.000, 0.000] | 0.311 [0.147, 0.462] | 0.689 [0.538, 0.853] |
| pair        | nemotron-terminal-pivot                               | all-fail    |      15 |       3 | 0.133 [0.000, 0.250] | 0.867 [0.750, 1.000] | 0.000 [0.000, 0.000] |
| pair        | nemotron-terminal-pivot                               | informative |     581 |      60 | 0.022 [0.000, 0.051] | 0.706 [0.615, 0.779] | 0.272 [0.198, 0.363] |
| pair        | nemotron-terminal-pivot                               | all-pass    |     934 |      76 | 0.000 [0.000, 0.000] | 0.169 [0.122, 0.225] | 0.831 [0.775, 0.878] |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-fail    |     237 |      19 | 0.819 [0.583, 0.933] | 0.181 [0.067, 0.417] | 0.000 [0.000, 0.000] |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | informative |   1,540 |     104 | 0.028 [0.010, 0.051] | 0.729 [0.646, 0.800] | 0.244 [0.173, 0.325] |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-pass    |   3,487 |     116 | 0.000 [0.000, 0.000] | 0.108 [0.077, 0.142] | 0.892 [0.858, 0.923] |
| pair        | polaris-53k                                           | all-fail    |     840 |      29 | 0.855 [0.640, 0.961] | 0.145 [0.039, 0.360] | 0.000 [0.000, 0.000] |
| pair        | polaris-53k                                           | informative |     802 |      62 | 0.152 [0.044, 0.245] | 0.449 [0.279, 0.573] | 0.399 [0.247, 0.630] |
| pair        | polaris-53k                                           | all-pass    |   5,474 |      86 | 0.000 [0.000, 0.000] | 0.058 [0.038, 0.086] | 0.942 [0.914, 0.962] |
| pair        | swe-rebench-v2-1-repaired                             | all-fail    |     653 |      61 | 0.760 [0.641, 0.853] | 0.240 [0.147, 0.359] | 0.000 [0.000, 0.000] |
| pair        | swe-rebench-v2-1-repaired                             | informative |   1,846 |     133 | 0.085 [0.046, 0.143] | 0.690 [0.610, 0.763] | 0.225 [0.152, 0.301] |
| pair        | swe-rebench-v2-1-repaired                             | all-pass    |   1,041 |      38 | 0.000 [0.000, 0.000] | 0.399 [0.315, 0.509] | 0.601 [0.491, 0.685] |
| pair        | tasktrove-curriculum_easy                             | all-fail    |     188 |      18 | 0.915 [0.800, 0.980] | 0.085 [0.020, 0.200] | 0.000 [0.000, 0.000] |
| pair        | tasktrove-curriculum_easy                             | informative |     225 |      28 | 0.071 [0.016, 0.137] | 0.729 [0.589, 0.826] | 0.200 [0.105, 0.340] |
| pair        | tasktrove-curriculum_easy                             | all-pass    |     681 |      73 | 0.000 [0.000, 0.000] | 0.066 [0.033, 0.108] | 0.934 [0.892, 0.967] |

## Persistence inside a run (`persistence.csv`, `persistence_auc.csv`)

Pairs of one task's eligible groups in one run at steps s1 < s2, by gap and state at s1. Ratio: the share informative at s2 over the source's informative share in that run within 2 steps of s2.

| gap   | state1      | source                                     |   pairs |   tasks |   runs |   informative_share_s2 |   reference_share | ratio                |
|:------|:------------|:-------------------------------------------|--------:|--------:|-------:|-----------------------:|------------------:|:---------------------|
| 1-4   | informative | pooled                                     |       1 |       1 |      1 |                  0.000 |             0.154 | 0.000 [0.000, 0.000] |
| 1-4   | informative | tasktrove-curriculum_easy                  |       1 |       1 |      1 |                  0.000 |             0.154 | 0.000 [0.000, 0.000] |
| 1-4   | all-pass    | pooled                                     |       5 |       4 |      3 |                  0.200 |             0.197 | 1.016 [0.000, 4.643] |
| 1-4   | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |       3 |       2 |      2 |                  0.333 |             0.205 | 1.625 [0.000, 4.643] |
| 1-4   | all-pass    | tasktrove-curriculum_easy                  |       2 |       2 |      1 |                  0.000 |             0.185 | 0.000 [0.000, 0.000] |
| 5-9   | informative | pooled                                     |       9 |       7 |      3 |                  0.667 |             0.186 | 3.578 [1.548, 4.907] |
| 5-9   | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |       7 |       5 |      2 |                  0.571 |             0.171 | 3.333 [0.000, 5.417] |
| 5-9   | informative | tasktrove-curriculum_easy                  |       2 |       2 |      1 |                  1.000 |             0.238 | 4.194 [3.611, 5.000] |
| 5-9   | all-pass    | pooled                                     |      23 |      16 |      3 |                  0.043 |             0.169 | 0.257 [0.000, 0.783] |
| 5-9   | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      15 |       8 |      2 |                  0.067 |             0.157 | 0.425 [0.000, 1.300] |
| 5-9   | all-pass    | tasktrove-curriculum_easy                  |       8 |       8 |      1 |                  0.000 |             0.192 | 0.000 [0.000, 0.000] |
| 5-9   | all-fail    | pooled                                     |      14 |       9 |      3 |                  0.071 |             0.162 | 0.442 [0.000, 1.793] |
| 5-9   | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      12 |       7 |      2 |                  0.083 |             0.163 | 0.512 [0.000, 2.167] |
| 5-9   | all-fail    | tasktrove-curriculum_easy                  |       2 |       2 |      1 |                  0.000 |             0.154 | 0.000 [0.000, 0.000] |
| 10-19 | informative | pooled                                     |      37 |      28 |      3 |                  0.622 |             0.193 | 3.213 [2.250, 4.084] |
| 10-19 | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      25 |      16 |      2 |                  0.560 |             0.177 | 3.167 [1.709, 4.442] |
| 10-19 | informative | tasktrove-curriculum_easy                  |      12 |      12 |      1 |                  0.750 |             0.228 | 3.287 [2.074, 4.452] |
| 10-19 | all-pass    | pooled                                     |     102 |      72 |      3 |                  0.078 |             0.172 | 0.456 [0.181, 0.782] |
| 10-19 | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      67 |      37 |      2 |                  0.075 |             0.156 | 0.479 [0.110, 0.951] |
| 10-19 | all-pass    | tasktrove-curriculum_easy                  |      35 |      35 |      1 |                  0.086 |             0.203 | 0.422 [0.000, 0.905] |
| 10-19 | all-fail    | pooled                                     |      36 |      23 |      3 |                  0.028 |             0.166 | 0.168 [0.000, 0.602] |
| 10-19 | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      26 |      13 |      2 |                  0.000 |             0.165 | 0.000 [0.000, 0.000] |
| 10-19 | all-fail    | tasktrove-curriculum_easy                  |      10 |      10 |      1 |                  0.100 |             0.166 | 0.602 [0.000, 2.064] |
| 20+   | informative | pooled                                     |     110 |      90 |      3 |                  0.591 |             0.166 | 3.554 [2.954, 4.171] |
| 20+   | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      79 |      59 |      2 |                  0.595 |             0.164 | 3.627 [2.863, 4.365] |
| 20+   | informative | tasktrove-curriculum_easy                  |      31 |      31 |      1 |                  0.581 |             0.172 | 3.376 [2.339, 4.484] |
| 20+   | all-pass    | pooled                                     |     386 |     249 |      3 |                  0.065 |             0.167 | 0.388 [0.239, 0.548] |
| 20+   | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     307 |     170 |      2 |                  0.065 |             0.165 | 0.396 [0.231, 0.578] |
| 20+   | all-pass    | tasktrove-curriculum_easy                  |      79 |      79 |      1 |                  0.063 |             0.176 | 0.359 [0.073, 0.664] |
| 20+   | all-fail    | pooled                                     |      78 |      56 |      3 |                  0.077 |             0.167 | 0.461 [0.107, 0.942] |
| 20+   | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      50 |      28 |      2 |                  0.100 |             0.167 | 0.599 [0.109, 1.346] |
| 20+   | all-fail    | tasktrove-curriculum_easy                  |      28 |      28 |      1 |                  0.036 |             0.166 | 0.215 [0.000, 0.687] |
| 5+    | informative | pooled                                     |     156 |     125 |      3 |                  0.603 |             0.174 | 3.465 [2.973, 3.944] |
| 5+    | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     111 |      80 |      2 |                  0.586 |             0.167 | 3.499 [2.865, 4.102] |
| 5+    | informative | tasktrove-curriculum_easy                  |      45 |      45 |      1 |                  0.644 |             0.190 | 3.393 [2.665, 4.120] |
| 5+    | all-pass    | pooled                                     |     511 |     337 |      3 |                  0.067 |             0.168 | 0.396 [0.269, 0.535] |
| 5+    | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     389 |     215 |      2 |                  0.067 |             0.163 | 0.411 [0.259, 0.571] |
| 5+    | all-pass    | tasktrove-curriculum_easy                  |     122 |     122 |      1 |                  0.066 |             0.185 | 0.354 [0.134, 0.598] |
| 5+    | all-fail    | pooled                                     |     128 |      88 |      3 |                  0.062 |             0.166 | 0.377 [0.134, 0.707] |
| 5+    | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      88 |      48 |      2 |                  0.068 |             0.166 | 0.411 [0.100, 0.856] |
| 5+    | all-fail    | tasktrove-curriculum_easy                  |      40 |      40 |      1 |                  0.050 |             0.166 | 0.302 [0.000, 0.787] |

AUC of "informative at s1" for "informative at s2", inside sources:

| gap   | source                                     |   pairs |   tasks |   runs | auc                  |
|:------|:-------------------------------------------|--------:|--------:|-------:|:---------------------|
| 1-4   | pooled                                     |       6 |       5 |      3 | 0.500 [0.500, 0.500] |
| 1-4   | TaskTrove:DCAgent__exp_rpt_curriculum-easy |       3 |       2 |      2 | 0.500 [0.500, 0.500] |
| 1-4   | tasktrove-curriculum_easy                  |       3 |       3 |      1 | nan [nan, nan]       |
| 5-9   | pooled                                     |      46 |      29 |      3 | 0.803 [0.611, 0.973] |
| 5-9   | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      34 |      17 |      2 | 0.780 [0.485, 0.966] |
| 5-9   | tasktrove-curriculum_easy                  |      12 |      12 |      1 | 1.000 [1.000, 1.000] |
| 10-19 | pooled                                     |     175 |     116 |      3 | 0.813 [0.708, 0.897] |
| 10-19 | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     118 |      59 |      2 | 0.813 [0.679, 0.915] |
| 10-19 | tasktrove-curriculum_easy                  |      57 |      57 |      1 | 0.812 [0.675, 0.936] |
| 20+   | pooled                                     |     574 |     358 |      3 | 0.786 [0.730, 0.837] |
| 20+   | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     436 |     220 |      2 | 0.782 [0.719, 0.837] |
| 20+   | tasktrove-curriculum_easy                  |     138 |     138 |      1 | 0.818 [0.718, 0.904] |
| 5+    | pooled                                     |     795 |     503 |      3 | 0.793 [0.746, 0.836] |
| 5+    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     588 |     296 |      2 | 0.788 [0.733, 0.836] |
| 5+    | tasktrove-curriculum_easy                  |     207 |     207 |      1 | 0.824 [0.752, 0.892] |
