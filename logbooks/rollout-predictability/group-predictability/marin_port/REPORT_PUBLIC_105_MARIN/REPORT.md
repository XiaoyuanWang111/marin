# Informative GRPO groups and how predictable they are

42 inputs (`inputs.csv` gives each view's commit id or each file's sha256). Rule `task-grade`. Intervals: 2,000 resamples of tasks inside sources, seed 0. Every number is read from the CSV files here.

## Definitions

- Run: one record root or exported store, phase `train` only. Attempt: the last retry of each repetition
  (`attempt_id`, `group_id`, `repetition_index`); an attempt is read when `outcome.status` is `graded` and it has a `task_grading` grade, labelled by the last one: pass if its score is 1 (value 1), fail if 0 (value 0), else partial (read, not counted).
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
| groups read                                                              |    18,366 |
| eligible groups                                                          |    15,629 |
| eligible groups with 8 counted attempts                                  |    13,027 |
| tasks with an eligible group                                             |     5,760 |
| eligible groups at step 1                                                |     5,275 |
| screen groups                                                            |     4,944 |
| screen groups with fewer than 8 counted attempts                         |     1,041 |
| same-cap ordered screen pairs                                            |    27,952 |
| tasks in same-cap screen pairs                                           |       863 |
| task ids read                                                            |     6,396 |
| task ids read at two or more caps                                        |       686 |
| task ids read under two or more task-set identities (input_row.identity) |     1,013 |

## Group states by source (`class_shares.csv`)

| scope     | source                                                |   groups |   tasks |   runs |   all-fail |   informative |   all-pass |   mean_pass_rate |
|:----------|:------------------------------------------------------|---------:|--------:|-------:|-----------:|--------------:|-----------:|-----------------:|
| all steps | pooled                                                |   15,629 |   5,760 |     32 |      0.208 |         0.311 |      0.481 |            0.662 |
| all steps | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |    1,654 |     393 |      9 |      0.152 |         0.193 |      0.655 |            0.776 |
| all steps | contrastive_solver                                    |    2,689 |     788 |     31 |      0.535 |         0.419 |      0.046 |            0.236 |
| all steps | goedel-iter1                                          |       14 |      10 |      4 |      1.000 |         0.000 |      0.000 |            0.000 |
| all steps | goedel-iter2                                          |       33 |      21 |      7 |      1.000 |         0.000 |      0.000 |            0.000 |
| all steps | multi_solver                                          |      864 |     254 |     30 |      0.429 |         0.377 |      0.193 |            0.404 |
| all steps | nemotron-terminal-pivot                               |    1,303 |     621 |      9 |      0.016 |         0.400 |      0.584 |            0.856 |
| all steps | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       52 |      37 |      3 |      0.115 |         0.577 |      0.308 |            0.605 |
| all steps | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    2,709 |   1,146 |     26 |      0.027 |         0.218 |      0.755 |            0.912 |
| all steps | polaris-53k                                           |    2,724 |   1,176 |     26 |      0.127 |         0.167 |      0.706 |            0.814 |
| all steps | swe-rebench-v2-1-repaired                             |    2,248 |     891 |     19 |      0.209 |         0.546 |      0.245 |            0.548 |
| all steps | tasktrove-curriculum_easy                             |    1,339 |     423 |      9 |      0.170 |         0.201 |      0.629 |            0.758 |
| step 1    | pooled                                                |    5,275 |     993 |     32 |      0.220 |         0.336 |      0.444 |            0.631 |
| step 1    | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |      9 |      0.160 |         0.233 |      0.607 |            0.754 |
| step 1    | contrastive_solver                                    |    1,029 |     145 |     31 |      0.504 |         0.453 |      0.043 |            0.242 |
| step 1    | goedel-iter1                                          |       14 |      10 |      4 |      1.000 |         0.000 |      0.000 |            0.000 |
| step 1    | goedel-iter2                                          |       31 |      21 |      6 |      1.000 |         0.000 |      0.000 |            0.000 |
| step 1    | multi_solver                                          |      311 |      47 |     30 |      0.363 |         0.492 |      0.145 |            0.412 |
| step 1    | nemotron-terminal-pivot                               |      431 |      96 |      9 |      0.009 |         0.387 |      0.603 |            0.860 |
| step 1    | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       28 |      16 |      3 |      0.036 |         0.607 |      0.357 |            0.683 |
| step 1    | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |      896 |     155 |     26 |      0.021 |         0.194 |      0.785 |            0.922 |
| step 1    | polaris-53k                                           |      845 |     118 |     26 |      0.110 |         0.135 |      0.755 |            0.847 |
| step 1    | swe-rebench-v2-1-repaired                             |      903 |     193 |     19 |      0.269 |         0.569 |      0.162 |            0.463 |
| step 1    | tasktrove-curriculum_easy                             |      405 |     140 |      9 |      0.160 |         0.193 |      0.647 |            0.773 |
| steps 2+  | pooled                                                |   10,354 |   5,104 |      6 |      0.202 |         0.299 |      0.500 |            0.678 |
| steps 2+  | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |    1,272 |     381 |      2 |      0.149 |         0.182 |      0.669 |            0.782 |
| steps 2+  | contrastive_solver                                    |    1,660 |     732 |      6 |      0.554 |         0.398 |      0.048 |            0.232 |
| steps 2+  | goedel-iter2                                          |        2 |       2 |      1 |      1.000 |         0.000 |      0.000 |            0.000 |
| steps 2+  | multi_solver                                          |      553 |     237 |      6 |      0.467 |         0.313 |      0.221 |            0.399 |
| steps 2+  | nemotron-terminal-pivot                               |      872 |     526 |      3 |      0.019 |         0.406 |      0.575 |            0.854 |
| steps 2+  | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       24 |      24 |      1 |      0.208 |         0.542 |      0.250 |            0.515 |
| steps 2+  | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    1,813 |   1,022 |      6 |      0.030 |         0.229 |      0.740 |            0.907 |
| steps 2+  | polaris-53k                                           |    1,879 |   1,067 |      6 |      0.134 |         0.181 |      0.684 |            0.800 |
| steps 2+  | swe-rebench-v2-1-repaired                             |    1,345 |     728 |      3 |      0.169 |         0.530 |      0.301 |            0.606 |
| steps 2+  | tasktrove-curriculum_easy                             |      934 |     385 |      3 |      0.175 |         0.204 |      0.621 |            0.752 |

## Variance of the pass rate and of `informative` over screen groups (`variance.csv`)

Shares of the total variance: source, task inside source, and draw (run to run at one cap). Inside a source the task and draw shares add to 1.

| value       | source                                                |   groups |   tasks |   units_with_repeats |   total_variance | source_share         | task_share            | draw_share           | binomial_draw_share   |
|:------------|:------------------------------------------------------|---------:|--------:|---------------------:|-----------------:|:---------------------|:----------------------|:---------------------|:----------------------|
| pass_rate   | pooled                                                |    4,944 |     993 |                  874 |            0.172 | 0.403 [0.350, 0.470] | 0.543 [0.478, 0.595]  | 0.054 [0.046, 0.062] | 0.051 [0.045, 0.058]  |
| pass_rate   | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |                   52 |            0.147 | nan [nan, nan]       | 0.963 [0.927, 0.982]  | 0.037 [0.018, 0.073] | 0.038 [0.019, 0.073]  |
| pass_rate   | contrastive_solver                                    |      949 |     145 |                  152 |            0.090 | nan [nan, nan]       | 0.827 [0.759, 0.878]  | 0.173 [0.122, 0.241] | 0.144 [0.106, 0.194]  |
| pass_rate   | goedel-iter1                                          |       13 |      10 |                    2 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| pass_rate   | goedel-iter2                                          |       30 |      21 |                    7 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| pass_rate   | multi_solver                                          |      285 |      47 |                   47 |            0.146 | nan [nan, nan]       | 0.907 [0.846, 0.948]  | 0.093 [0.052, 0.154] | 0.096 [0.054, 0.164]  |
| pass_rate   | nemotron-terminal-pivot                               |      431 |      96 |                   96 |            0.054 | nan [nan, nan]       | 0.835 [0.734, 0.887]  | 0.165 [0.113, 0.266] | 0.176 [0.127, 0.277]  |
| pass_rate   | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       28 |      16 |                    7 |            0.115 | nan [nan, nan]       | 0.962 [0.892, 0.996]  | 0.038 [0.004, 0.108] | 0.151 [0.080, 0.382]  |
| pass_rate   | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |      852 |     155 |                  140 |            0.041 | nan [nan, nan]       | 0.908 [0.833, 0.946]  | 0.092 [0.054, 0.167] | 0.124 [0.073, 0.247]  |
| pass_rate   | polaris-53k                                           |      804 |     118 |                  109 |            0.115 | nan [nan, nan]       | 0.977 [0.960, 0.987]  | 0.023 [0.013, 0.040] | 0.025 [0.015, 0.045]  |
| pass_rate   | swe-rebench-v2-1-repaired                             |      765 |     193 |                  163 |            0.146 | nan [nan, nan]       | 0.873 [0.837, 0.900]  | 0.127 [0.100, 0.163] | 0.108 [0.088, 0.135]  |
| pass_rate   | tasktrove-curriculum_easy                             |      405 |     140 |                   99 |            0.143 | nan [nan, nan]       | 0.963 [0.931, 0.984]  | 0.037 [0.016, 0.069] | 0.033 [0.020, 0.054]  |
| informative | pooled                                                |    4,944 |     993 |                  874 |            0.219 | 0.116 [0.091, 0.156] | 0.505 [0.460, 0.538]  | 0.379 [0.343, 0.416] | nan [nan, nan]        |
| informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |                   52 |            0.179 | nan [nan, nan]       | 0.516 [0.295, 0.669]  | 0.484 [0.331, 0.705] | nan [nan, nan]        |
| informative | contrastive_solver                                    |      949 |     145 |                  152 |            0.245 | nan [nan, nan]       | 0.714 [0.629, 0.791]  | 0.286 [0.209, 0.371] | nan [nan, nan]        |
| informative | goedel-iter1                                          |       13 |      10 |                    2 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| informative | goedel-iter2                                          |       30 |      21 |                    7 |            0.000 | nan [nan, nan]       | nan [nan, nan]        | nan [nan, nan]       | nan [nan, nan]        |
| informative | multi_solver                                          |      285 |      47 |                   47 |            0.248 | nan [nan, nan]       | 0.796 [0.638, 0.923]  | 0.204 [0.077, 0.362] | nan [nan, nan]        |
| informative | nemotron-terminal-pivot                               |      431 |      96 |                   96 |            0.237 | nan [nan, nan]       | 0.524 [0.411, 0.626]  | 0.476 [0.374, 0.589] | nan [nan, nan]        |
| informative | nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir      |       28 |      16 |                    7 |            0.239 | nan [nan, nan]       | 0.102 [-0.841, 1.000] | 0.898 [0.000, 1.841] | nan [nan, nan]        |
| informative | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |      852 |     155 |                  140 |            0.158 | nan [nan, nan]       | 0.588 [0.471, 0.688]  | 0.412 [0.312, 0.529] | nan [nan, nan]        |
| informative | polaris-53k                                           |      804 |     118 |                  109 |            0.117 | nan [nan, nan]       | 0.389 [0.249, 0.510]  | 0.611 [0.490, 0.751] | nan [nan, nan]        |
| informative | swe-rebench-v2-1-repaired                             |      765 |     193 |                  163 |            0.244 | nan [nan, nan]       | 0.395 [0.308, 0.486]  | 0.605 [0.514, 0.692] | nan [nan, nan]        |
| informative | tasktrove-curriculum_easy                             |      405 |     140 |                   99 |            0.156 | nan [nan, nan]       | 0.630 [0.481, 0.751]  | 0.370 [0.249, 0.519] | nan [nan, nan]        |

## Group-informative curve against the measured informative share (`curve.csv`)

| scope     | level   | bin                                                   |   groups |   tasks |   pass_rate |   curve_at_bin_rate |   informative_share |   curve_over_tasks |   mean_n |
|:----------|:--------|:------------------------------------------------------|---------:|--------:|------------:|--------------------:|--------------------:|-------------------:|---------:|
| all steps | pooled  | all                                                   |   15,629 |   5,760 |       0.666 |               0.956 |               0.311 |              0.299 |    7.781 |
| all steps | source  | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |    1,654 |     393 |       0.778 |               0.863 |               0.193 |              0.188 |    7.929 |
| all steps | source  | contrastive_solver                                    |    2,689 |     788 |       0.241 |               0.877 |               0.419 |              0.430 |    7.671 |
| all steps | source  | multi_solver                                          |      864 |     254 |       0.411 |               0.981 |               0.377 |              0.388 |    7.675 |
| all steps | source  | nemotron-terminal-pivot                               |    1,303 |     621 |       0.857 |               0.706 |               0.400 |              0.369 |    7.950 |
| all steps | source  | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |    2,709 |   1,146 |       0.914 |               0.499 |               0.218 |              0.196 |    7.703 |
| all steps | source  | polaris-53k                                           |    2,724 |   1,176 |       0.814 |               0.796 |               0.167 |              0.149 |    7.769 |
| all steps | source  | swe-rebench-v2-1-repaired                             |    2,248 |     891 |       0.550 |               0.988 |               0.546 |              0.525 |    7.823 |
| all steps | source  | tasktrove-curriculum_easy                             |    1,339 |     423 |       0.759 |               0.886 |               0.201 |              0.190 |    7.904 |
| all steps | subtype | contrastive_solver / data-processing                  |      278 |      63 |       0.305 |               0.936 |               0.629 |              0.630 |    7.662 |
| all steps | subtype | contrastive_solver / data-science                     |      148 |      35 |       0.282 |               0.918 |               0.527 |              0.549 |    7.649 |
| all steps | subtype | contrastive_solver / debugging                        |      173 |      65 |       0.268 |               0.910 |               0.376 |              0.363 |    7.751 |
| all steps | subtype | contrastive_solver / file-operations                  |      176 |      51 |       0.166 |               0.746 |               0.415 |              0.435 |    7.591 |
| all steps | subtype | contrastive_solver / scientific-computing             |      240 |      71 |       0.230 |               0.860 |               0.433 |              0.422 |    7.596 |
| all steps | subtype | contrastive_solver / security                         |      116 |      31 |       0.234 |               0.874 |               0.466 |              0.485 |    7.802 |
| all steps | subtype | contrastive_solver / software-engineering             |      978 |     305 |       0.262 |               0.900 |               0.429 |              0.425 |    7.655 |
| all steps | subtype | contrastive_solver / system-administration            |      273 |      67 |       0.124 |               0.640 |               0.158 |              0.260 |    7.733 |
| all steps | subtype | multi_solver / software-engineering                   |      320 |      99 |       0.436 |               0.985 |               0.309 |              0.314 |    7.675 |
| step 1    | pooled  | all                                                   |    5,275 |     993 |       0.636 |               0.968 |               0.336 |              0.332 |    7.716 |
| step 1    | source  | TaskTrove:DCAgent__exp_rpt_curriculum-easy            |      382 |      52 |       0.759 |               0.886 |               0.233 |              0.227 |    7.874 |
| step 1    | source  | contrastive_solver                                    |    1,029 |     145 |       0.245 |               0.880 |               0.453 |              0.472 |    7.608 |
| step 1    | source  | multi_solver                                          |      311 |      47 |       0.416 |               0.981 |               0.492 |              0.498 |    7.637 |
| step 1    | source  | nemotron-terminal-pivot                               |      431 |      96 |       0.861 |               0.697 |               0.387 |              0.377 |    7.961 |
| step 1    | source  | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym |      896 |     155 |       0.924 |               0.454 |               0.194 |              0.179 |    7.724 |
| step 1    | source  | polaris-53k                                           |      845 |     118 |       0.846 |               0.725 |               0.135 |              0.127 |    7.746 |
| step 1    | source  | swe-rebench-v2-1-repaired                             |      903 |     193 |       0.464 |               0.987 |               0.569 |              0.563 |    7.638 |
| step 1    | source  | tasktrove-curriculum_easy                             |      405 |     140 |       0.774 |               0.867 |               0.193 |              0.181 |    7.901 |
| step 1    | subtype | contrastive_solver / data-processing                  |      140 |      17 |       0.324 |               0.946 |               0.743 |              0.727 |    7.571 |
| step 1    | subtype | contrastive_solver / software-engineering             |      332 |      49 |       0.264 |               0.901 |               0.437 |              0.435 |    7.602 |
| step 1    | subtype | contrastive_solver / system-administration            |      143 |      17 |       0.218 |               0.849 |               0.259 |              0.365 |    7.741 |
| step 1    | subtype | multi_solver / software-engineering                   |      108 |      18 |       0.329 |               0.950 |               0.417 |              0.399 |    7.574 |

## Cross-run screen at step 1 (`screen.csv`, `screen_classes.csv`)

R_k keeps a task whose first k counted attempts in run A are not all equal; the target is the state of the task's screen group in another run B at the same cap. Weighting `task` gives each task weight 1 over its ordered pairs, `pair` gives each pair weight 1. Sources with at least 40 paired tasks.

| weighting   | source                                                | rule   |   pairs |   tasks |   screens_with_fewer_than_k | kept_share           | informative_share    | informative_share_if_kept   | share_of_informative_kept   | informative_share_if_dropped   |
|:------------|:------------------------------------------------------|:-------|--------:|--------:|----------------------------:|:---------------------|:---------------------|:----------------------------|:----------------------------|:-------------------------------|
| task        | pooled                                                | R_2    |  27,952 |     863 |                           0 | 0.136 [0.121, 0.151] | 0.329 [0.304, 0.352] | 0.790 [0.753, 0.825]        | 0.327 [0.299, 0.355]        | 0.256 [0.235, 0.277]           |
| task        | pooled                                                | R_4    |  27,952 |     863 |                           0 | 0.250 [0.229, 0.271] | 0.329 [0.304, 0.352] | 0.784 [0.753, 0.811]        | 0.597 [0.564, 0.626]        | 0.177 [0.160, 0.194]           |
| task        | pooled                                                | R_8    |  27,952 |     863 |                       5,143 | 0.329 [0.304, 0.352] | 0.329 [0.304, 0.352] | 0.746 [0.714, 0.774]        | 0.746 [0.714, 0.774]        | 0.124 [0.111, 0.138]           |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_2    |   2,730 |      52 |                           0 | 0.078 [0.040, 0.118] | 0.237 [0.150, 0.330] | 0.651 [0.421, 0.807]        | 0.214 [0.109, 0.307]        | 0.202 [0.129, 0.284]           |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_4    |   2,730 |      52 |                           0 | 0.148 [0.088, 0.212] | 0.237 [0.150, 0.330] | 0.667 [0.456, 0.816]        | 0.416 [0.274, 0.514]        | 0.162 [0.107, 0.227]           |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_8    |   2,730 |      52 |                         274 | 0.237 [0.150, 0.330] | 0.237 [0.150, 0.330] | 0.637 [0.436, 0.774]        | 0.637 [0.436, 0.774]        | 0.113 [0.071, 0.162]           |
| task        | contrastive_solver                                    | R_2    |   5,838 |     141 |                           0 | 0.170 [0.128, 0.211] | 0.340 [0.270, 0.411] | 0.904 [0.862, 0.939]        | 0.451 [0.390, 0.512]        | 0.225 [0.171, 0.282]           |
| task        | contrastive_solver                                    | R_4    |   5,838 |     141 |                           0 | 0.281 [0.219, 0.344] | 0.340 [0.270, 0.411] | 0.870 [0.819, 0.912]        | 0.720 [0.656, 0.775]        | 0.133 [0.097, 0.172]           |
| task        | contrastive_solver                                    | R_8    |   5,838 |     141 |                       1,623 | 0.340 [0.270, 0.411] | 0.340 [0.270, 0.411] | 0.847 [0.794, 0.894]        | 0.847 [0.794, 0.894]        | 0.079 [0.053, 0.109]           |
| task        | multi_solver                                          | R_2    |   1,610 |      47 |                           0 | 0.173 [0.098, 0.254] | 0.340 [0.211, 0.473] | 0.926 [0.825, 0.985]        | 0.470 [0.356, 0.569]        | 0.218 [0.132, 0.324]           |
| task        | multi_solver                                          | R_4    |   1,610 |      47 |                           0 | 0.282 [0.172, 0.398] | 0.340 [0.211, 0.473] | 0.916 [0.828, 0.973]        | 0.758 [0.639, 0.840]        | 0.115 [0.061, 0.187]           |
| task        | multi_solver                                          | R_8    |   1,610 |      47 |                         507 | 0.340 [0.211, 0.473] | 0.340 [0.211, 0.473] | 0.894 [0.798, 0.958]        | 0.894 [0.798, 0.958]        | 0.055 [0.020, 0.100]           |
| task        | nemotron-terminal-pivot                               | R_2    |   1,530 |      96 |                           0 | 0.151 [0.109, 0.194] | 0.394 [0.314, 0.475] | 0.721 [0.609, 0.811]        | 0.276 [0.209, 0.338]        | 0.336 [0.263, 0.413]           |
| task        | nemotron-terminal-pivot                               | R_4    |   1,530 |      96 |                           0 | 0.278 [0.214, 0.346] | 0.394 [0.314, 0.475] | 0.742 [0.647, 0.816]        | 0.524 [0.432, 0.606]        | 0.260 [0.200, 0.330]           |
| task        | nemotron-terminal-pivot                               | R_8    |   1,530 |      96 |                          31 | 0.394 [0.314, 0.475] | 0.394 [0.314, 0.475] | 0.710 [0.621, 0.780]        | 0.710 [0.621, 0.780]        | 0.189 [0.138, 0.245]           |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_2    |   4,556 |     140 |                           0 | 0.094 [0.063, 0.129] | 0.218 [0.164, 0.279] | 0.760 [0.631, 0.857]        | 0.329 [0.238, 0.411]        | 0.161 [0.120, 0.208]           |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_4    |   4,556 |     140 |                           0 | 0.161 [0.115, 0.214] | 0.218 [0.164, 0.279] | 0.735 [0.624, 0.816]        | 0.543 [0.426, 0.637]        | 0.119 [0.087, 0.158]           |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_8    |   4,556 |     140 |                         698 | 0.218 [0.164, 0.279] | 0.218 [0.164, 0.279] | 0.685 [0.579, 0.772]        | 0.685 [0.579, 0.772]        | 0.088 [0.063, 0.116]           |
| task        | polaris-53k                                           | R_2    |   7,010 |     109 |                           0 | 0.072 [0.045, 0.103] | 0.171 [0.123, 0.224] | 0.518 [0.320, 0.683]        | 0.218 [0.123, 0.305]        | 0.144 [0.105, 0.189]           |
| task        | polaris-53k                                           | R_4    |   7,010 |     109 |                           0 | 0.113 [0.075, 0.156] | 0.171 [0.123, 0.224] | 0.474 [0.311, 0.614]        | 0.314 [0.198, 0.410]        | 0.132 [0.097, 0.174]           |
| task        | polaris-53k                                           | R_8    |   7,010 |     109 |                       1,054 | 0.171 [0.123, 0.224] | 0.171 [0.123, 0.224] | 0.469 [0.307, 0.604]        | 0.469 [0.307, 0.604]        | 0.110 [0.078, 0.147]           |
| task        | swe-rebench-v2-1-repaired                             | R_2    |   3,540 |     163 |                           0 | 0.245 [0.202, 0.287] | 0.610 [0.551, 0.666] | 0.792 [0.719, 0.856]        | 0.318 [0.264, 0.373]        | 0.551 [0.484, 0.616]           |
| task        | swe-rebench-v2-1-repaired                             | R_4    |   3,540 |     163 |                           0 | 0.492 [0.433, 0.547] | 0.610 [0.551, 0.666] | 0.808 [0.753, 0.858]        | 0.652 [0.589, 0.707]        | 0.418 [0.349, 0.492]           |
| task        | swe-rebench-v2-1-repaired                             | R_8    |   3,540 |     163 |                         823 | 0.610 [0.551, 0.666] | 0.610 [0.551, 0.666] | 0.793 [0.736, 0.840]        | 0.793 [0.736, 0.840]        | 0.324 [0.251, 0.399]           |
| task        | tasktrove-curriculum_easy                             | R_2    |   1,094 |      99 |                           0 | 0.049 [0.023, 0.080] | 0.178 [0.120, 0.242] | 0.791 [0.638, 0.919]        | 0.217 [0.116, 0.317]        | 0.147 [0.098, 0.203]           |
| task        | tasktrove-curriculum_easy                             | R_4    |   1,094 |      99 |                           0 | 0.123 [0.077, 0.173] | 0.178 [0.120, 0.242] | 0.744 [0.593, 0.852]        | 0.513 [0.379, 0.626]        | 0.099 [0.065, 0.139]           |
| task        | tasktrove-curriculum_easy                             | R_8    |   1,094 |      99 |                          97 | 0.178 [0.120, 0.242] | 0.178 [0.120, 0.242] | 0.664 [0.513, 0.784]        | 0.664 [0.513, 0.784]        | 0.073 [0.044, 0.107]           |
| pair        | pooled                                                | R_2    |  27,952 |     863 |                           0 | 0.134 [0.115, 0.154] | 0.305 [0.270, 0.339] | 0.778 [0.730, 0.818]        | 0.342 [0.306, 0.374]        | 0.231 [0.205, 0.261]           |
| pair        | pooled                                                | R_4    |  27,952 |     863 |                           0 | 0.233 [0.204, 0.262] | 0.305 [0.270, 0.339] | 0.761 [0.718, 0.799]        | 0.581 [0.538, 0.621]        | 0.166 [0.145, 0.188]           |
| pair        | pooled                                                | R_8    |  27,952 |     863 |                       5,143 | 0.305 [0.270, 0.339] | 0.305 [0.270, 0.339] | 0.725 [0.683, 0.763]        | 0.725 [0.683, 0.763]        | 0.121 [0.103, 0.139]           |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_2    |   2,730 |      52 |                           0 | 0.088 [0.045, 0.138] | 0.226 [0.137, 0.325] | 0.650 [0.396, 0.804]        | 0.253 [0.133, 0.354]        | 0.185 [0.117, 0.263]           |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_4    |   2,730 |      52 |                           0 | 0.139 [0.075, 0.211] | 0.226 [0.137, 0.325] | 0.689 [0.454, 0.819]        | 0.424 [0.248, 0.534]        | 0.151 [0.098, 0.213]           |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | R_8    |   2,730 |      52 |                         274 | 0.226 [0.137, 0.325] | 0.226 [0.137, 0.325] | 0.627 [0.398, 0.765]        | 0.627 [0.398, 0.765]        | 0.109 [0.069, 0.156]           |
| pair        | contrastive_solver                                    | R_2    |   5,838 |     141 |                           0 | 0.257 [0.202, 0.311] | 0.500 [0.415, 0.585] | 0.855 [0.772, 0.920]        | 0.439 [0.374, 0.500]        | 0.377 [0.304, 0.453]           |
| pair        | contrastive_solver                                    | R_4    |   5,838 |     141 |                           0 | 0.416 [0.340, 0.494] | 0.500 [0.415, 0.585] | 0.837 [0.749, 0.905]        | 0.697 [0.619, 0.763]        | 0.260 [0.198, 0.319]           |
| pair        | contrastive_solver                                    | R_8    |   5,838 |     141 |                       1,623 | 0.500 [0.415, 0.585] | 0.500 [0.415, 0.585] | 0.827 [0.744, 0.892]        | 0.827 [0.744, 0.892]        | 0.173 [0.115, 0.227]           |
| pair        | multi_solver                                          | R_2    |   1,610 |      47 |                           0 | 0.268 [0.166, 0.372] | 0.511 [0.337, 0.689] | 0.903 [0.757, 0.990]        | 0.474 [0.362, 0.569]        | 0.367 [0.223, 0.539]           |
| pair        | multi_solver                                          | R_4    |   1,610 |      47 |                           0 | 0.429 [0.276, 0.584] | 0.511 [0.337, 0.689] | 0.900 [0.768, 0.978]        | 0.755 [0.634, 0.837]        | 0.218 [0.120, 0.351]           |
| pair        | multi_solver                                          | R_8    |   1,610 |      47 |                         507 | 0.511 [0.337, 0.689] | 0.511 [0.337, 0.689] | 0.886 [0.755, 0.964]        | 0.886 [0.755, 0.964]        | 0.119 [0.039, 0.224]           |
| pair        | nemotron-terminal-pivot                               | R_2    |   1,530 |      96 |                           0 | 0.146 [0.108, 0.188] | 0.380 [0.300, 0.462] | 0.705 [0.587, 0.800]        | 0.272 [0.211, 0.329]        | 0.324 [0.251, 0.403]           |
| pair        | nemotron-terminal-pivot                               | R_4    |   1,530 |      96 |                           0 | 0.263 [0.202, 0.328] | 0.380 [0.300, 0.462] | 0.737 [0.642, 0.812]        | 0.511 [0.424, 0.593]        | 0.252 [0.192, 0.324]           |
| pair        | nemotron-terminal-pivot                               | R_8    |   1,530 |      96 |                          31 | 0.380 [0.300, 0.462] | 0.380 [0.300, 0.462] | 0.706 [0.615, 0.779]        | 0.706 [0.615, 0.779]        | 0.180 [0.133, 0.237]           |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_2    |   4,556 |     140 |                           0 | 0.066 [0.041, 0.099] | 0.167 [0.114, 0.230] | 0.728 [0.577, 0.840]        | 0.289 [0.195, 0.374]        | 0.127 [0.088, 0.175]           |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_4    |   4,556 |     140 |                           0 | 0.126 [0.081, 0.179] | 0.167 [0.114, 0.230] | 0.679 [0.549, 0.778]        | 0.513 [0.382, 0.608]        | 0.093 [0.065, 0.128]           |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | R_8    |   4,556 |     140 |                         698 | 0.167 [0.114, 0.230] | 0.167 [0.114, 0.230] | 0.630 [0.498, 0.732]        | 0.630 [0.498, 0.732]        | 0.074 [0.051, 0.103]           |
| pair        | polaris-53k                                           | R_2    |   7,010 |     109 |                           0 | 0.039 [0.017, 0.069] | 0.104 [0.061, 0.162] | 0.556 [0.263, 0.704]        | 0.205 [0.068, 0.329]        | 0.086 [0.054, 0.130]           |
| pair        | polaris-53k                                           | R_4    |   7,010 |     109 |                           0 | 0.067 [0.035, 0.111] | 0.104 [0.061, 0.162] | 0.491 [0.252, 0.632]        | 0.316 [0.137, 0.451]        | 0.077 [0.049, 0.114]           |
| pair        | polaris-53k                                           | R_8    |   7,010 |     109 |                       1,054 | 0.104 [0.061, 0.162] | 0.104 [0.061, 0.162] | 0.418 [0.215, 0.558]        | 0.418 [0.215, 0.558]        | 0.068 [0.044, 0.100]           |
| pair        | swe-rebench-v2-1-repaired                             | R_2    |   3,540 |     163 |                           0 | 0.195 [0.150, 0.245] | 0.522 [0.441, 0.610] | 0.704 [0.618, 0.781]        | 0.264 [0.213, 0.316]        | 0.478 [0.398, 0.568]           |
| pair        | swe-rebench-v2-1-repaired                             | R_4    |   3,540 |     163 |                           0 | 0.391 [0.322, 0.471] | 0.522 [0.441, 0.610] | 0.710 [0.626, 0.779]        | 0.532 [0.451, 0.609]        | 0.401 [0.329, 0.487]           |
| pair        | swe-rebench-v2-1-repaired                             | R_8    |   3,540 |     163 |                         823 | 0.522 [0.441, 0.610] | 0.522 [0.441, 0.610] | 0.690 [0.611, 0.763]        | 0.690 [0.611, 0.763]        | 0.338 [0.270, 0.421]           |
| pair        | tasktrove-curriculum_easy                             | R_2    |   1,094 |      99 |                           0 | 0.072 [0.025, 0.131] | 0.206 [0.121, 0.296] | 0.810 [0.667, 0.901]        | 0.284 [0.126, 0.403]        | 0.159 [0.096, 0.230]           |
| pair        | tasktrove-curriculum_easy                             | R_4    |   1,094 |      99 |                           0 | 0.151 [0.082, 0.225] | 0.206 [0.121, 0.296] | 0.770 [0.629, 0.864]        | 0.564 [0.429, 0.672]        | 0.105 [0.063, 0.159]           |
| pair        | tasktrove-curriculum_easy                             | R_8    |   1,094 |      99 |                          97 | 0.206 [0.121, 0.296] | 0.206 [0.121, 0.296] | 0.729 [0.589, 0.826]        | 0.729 [0.589, 0.826]        | 0.070 [0.039, 0.109]           |

State in run B given the state of the first 8 counted attempts in run A:

| weighting   | source                                                | state_a     |   pairs |   tasks | b_all-fail           | b_informative        | b_all-pass           |
|:------------|:------------------------------------------------------|:------------|--------:|--------:|:---------------------|:---------------------|:---------------------|
| task        | pooled                                                | all-fail    |   5,421 |     258 | 0.893 [0.868, 0.915] | 0.107 [0.085, 0.132] | 0.000 [0.000, 0.000] |
| task        | pooled                                                | informative |   8,513 |     444 | 0.079 [0.063, 0.099] | 0.746 [0.714, 0.774] | 0.174 [0.150, 0.201] |
| task        | pooled                                                | all-pass    |  14,018 |     453 | 0.000 [0.000, 0.000] | 0.134 [0.117, 0.152] | 0.866 [0.848, 0.883] |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-fail    |     431 |       9 | 0.867 [0.752, 0.952] | 0.133 [0.048, 0.248] | 0.000 [0.000, 0.000] |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | informative |     616 |      28 | 0.083 [0.022, 0.180] | 0.637 [0.436, 0.774] | 0.280 [0.156, 0.459] |
| task        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-pass    |   1,683 |      38 | 0.000 [0.000, 0.000] | 0.108 [0.060, 0.167] | 0.892 [0.833, 0.940] |
| task        | contrastive_solver                                    | all-fail    |   2,686 |     108 | 0.931 [0.902, 0.955] | 0.069 [0.045, 0.098] | 0.000 [0.000, 0.000] |
| task        | contrastive_solver                                    | informative |   2,920 |      65 | 0.128 [0.085, 0.178] | 0.847 [0.794, 0.894] | 0.025 [0.009, 0.047] |
| task        | contrastive_solver                                    | all-pass    |     232 |       9 | 0.000 [0.000, 0.000] | 0.297 [0.125, 0.745] | 0.703 [0.255, 0.875] |
| task        | multi_solver                                          | all-fail    |     521 |      27 | 0.988 [0.966, 1.000] | 0.012 [0.000, 0.034] | 0.000 [0.000, 0.000] |
| task        | multi_solver                                          | informative |     822 |      20 | 0.019 [0.000, 0.050] | 0.894 [0.798, 0.958] | 0.086 [0.025, 0.180] |
| task        | multi_solver                                          | all-pass    |     267 |       8 | 0.000 [0.000, 0.000] | 0.243 [0.103, 0.463] | 0.757 [0.537, 0.897] |
| task        | nemotron-terminal-pivot                               | all-fail    |      15 |       3 | 0.118 [0.000, 0.250] | 0.882 [0.750, 1.000] | 0.000 [0.000, 0.000] |
| task        | nemotron-terminal-pivot                               | informative |     581 |      60 | 0.020 [0.000, 0.045] | 0.710 [0.621, 0.780] | 0.270 [0.199, 0.359] |
| task        | nemotron-terminal-pivot                               | all-pass    |     934 |      76 | 0.000 [0.000, 0.000] | 0.179 [0.128, 0.234] | 0.821 [0.766, 0.872] |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-fail    |     110 |       5 | 0.746 [0.269, 1.000] | 0.254 [0.000, 0.731] | 0.000 [0.000, 0.000] |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | informative |     762 |      57 | 0.028 [0.000, 0.065] | 0.685 [0.579, 0.772] | 0.286 [0.202, 0.394] |
| task        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-pass    |   3,684 |     120 | 0.000 [0.000, 0.000] | 0.082 [0.058, 0.110] | 0.918 [0.890, 0.942] |
| task        | polaris-53k                                           | all-fail    |     788 |      17 | 0.929 [0.840, 0.986] | 0.071 [0.014, 0.160] | 0.000 [0.000, 0.000] |
| task        | polaris-53k                                           | informative |     732 |      48 | 0.056 [0.009, 0.114] | 0.469 [0.307, 0.604] | 0.475 [0.340, 0.640] |
| task        | polaris-53k                                           | all-pass    |   5,490 |      87 | 0.000 [0.000, 0.000] | 0.117 [0.082, 0.160] | 0.883 [0.840, 0.918] |
| task        | swe-rebench-v2-1-repaired                             | all-fail    |     651 |      61 | 0.762 [0.675, 0.840] | 0.238 [0.160, 0.325] | 0.000 [0.000, 0.000] |
| task        | swe-rebench-v2-1-repaired                             | informative |   1,848 |     133 | 0.107 [0.070, 0.148] | 0.793 [0.736, 0.840] | 0.100 [0.068, 0.139] |
| task        | swe-rebench-v2-1-repaired                             | all-pass    |   1,041 |      38 | 0.000 [0.000, 0.000] | 0.524 [0.407, 0.668] | 0.476 [0.332, 0.593] |
| task        | tasktrove-curriculum_easy                             | all-fail    |     188 |      18 | 0.914 [0.817, 0.977] | 0.086 [0.023, 0.183] | 0.000 [0.000, 0.000] |
| task        | tasktrove-curriculum_easy                             | informative |     225 |      28 | 0.074 [0.019, 0.151] | 0.664 [0.513, 0.784] | 0.262 [0.147, 0.399] |
| task        | tasktrove-curriculum_easy                             | all-pass    |     681 |      73 | 0.000 [0.000, 0.000] | 0.070 [0.037, 0.110] | 0.930 [0.890, 0.963] |
| pair        | pooled                                                | all-fail    |   5,421 |     258 | 0.852 [0.808, 0.893] | 0.148 [0.107, 0.192] | 0.000 [0.000, 0.000] |
| pair        | pooled                                                | informative |   8,513 |     444 | 0.094 [0.066, 0.126] | 0.725 [0.683, 0.763] | 0.181 [0.148, 0.218] |
| pair        | pooled                                                | all-pass    |  14,018 |     453 | 0.000 [0.000, 0.000] | 0.110 [0.090, 0.131] | 0.890 [0.869, 0.910] |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-fail    |     431 |       9 | 0.882 [0.772, 0.958] | 0.118 [0.042, 0.228] | 0.000 [0.000, 0.000] |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | informative |     616 |      28 | 0.083 [0.023, 0.189] | 0.627 [0.398, 0.765] | 0.291 [0.169, 0.479] |
| pair        | TaskTrove:DCAgent__exp_rpt_curriculum-easy            | all-pass    |   1,683 |      38 | 0.000 [0.000, 0.000] | 0.106 [0.059, 0.163] | 0.894 [0.837, 0.941] |
| pair        | contrastive_solver                                    | all-fail    |   2,686 |     108 | 0.842 [0.784, 0.903] | 0.158 [0.097, 0.216] | 0.000 [0.000, 0.000] |
| pair        | contrastive_solver                                    | informative |   2,920 |      65 | 0.145 [0.082, 0.224] | 0.827 [0.744, 0.892] | 0.028 [0.007, 0.058] |
| pair        | contrastive_solver                                    | all-pass    |     232 |       9 | 0.000 [0.000, 0.000] | 0.353 [0.145, 0.720] | 0.647 [0.280, 0.855] |
| pair        | multi_solver                                          | all-fail    |     521 |      27 | 0.979 [0.927, 1.000] | 0.021 [0.000, 0.073] | 0.000 [0.000, 0.000] |
| pair        | multi_solver                                          | informative |     822 |      20 | 0.013 [0.000, 0.038] | 0.886 [0.755, 0.964] | 0.101 [0.026, 0.233] |
| pair        | multi_solver                                          | all-pass    |     267 |       8 | 0.000 [0.000, 0.000] | 0.311 [0.147, 0.462] | 0.689 [0.538, 0.853] |
| pair        | nemotron-terminal-pivot                               | all-fail    |      15 |       3 | 0.133 [0.000, 0.250] | 0.867 [0.750, 1.000] | 0.000 [0.000, 0.000] |
| pair        | nemotron-terminal-pivot                               | informative |     581 |      60 | 0.022 [0.000, 0.051] | 0.706 [0.615, 0.779] | 0.272 [0.198, 0.363] |
| pair        | nemotron-terminal-pivot                               | all-pass    |     934 |      76 | 0.000 [0.000, 0.000] | 0.169 [0.122, 0.225] | 0.831 [0.775, 0.878] |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-fail    |     110 |       5 | 0.818 [0.167, 1.000] | 0.182 [0.000, 0.833] | 0.000 [0.000, 0.000] |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | informative |     762 |      57 | 0.026 [0.000, 0.064] | 0.630 [0.498, 0.732] | 0.344 [0.237, 0.481] |
| pair        | nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym | all-pass    |   3,684 |     120 | 0.000 [0.000, 0.000] | 0.071 [0.048, 0.100] | 0.929 [0.900, 0.952] |
| pair        | polaris-53k                                           | all-fail    |     788 |      17 | 0.860 [0.642, 0.979] | 0.140 [0.021, 0.358] | 0.000 [0.000, 0.000] |
| pair        | polaris-53k                                           | informative |     732 |      48 | 0.150 [0.026, 0.257] | 0.418 [0.215, 0.558] | 0.432 [0.256, 0.723] |
| pair        | polaris-53k                                           | all-pass    |   5,490 |      87 | 0.000 [0.000, 0.000] | 0.058 [0.036, 0.087] | 0.942 [0.913, 0.964] |
| pair        | swe-rebench-v2-1-repaired                             | all-fail    |     651 |      61 | 0.759 [0.638, 0.852] | 0.241 [0.148, 0.362] | 0.000 [0.000, 0.000] |
| pair        | swe-rebench-v2-1-repaired                             | informative |   1,848 |     133 | 0.085 [0.046, 0.143] | 0.690 [0.611, 0.763] | 0.225 [0.152, 0.301] |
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
| 5-9   | informative | pooled                                     |       9 |       7 |      3 |                  0.667 |             0.187 | 3.563 [1.541, 4.891] |
| 5-9   | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |       7 |       5 |      2 |                  0.571 |             0.172 | 3.313 [0.000, 5.393] |
| 5-9   | informative | tasktrove-curriculum_easy                  |       2 |       2 |      1 |                  1.000 |             0.238 | 4.194 [3.611, 5.000] |
| 5-9   | all-pass    | pooled                                     |      23 |      16 |      3 |                  0.043 |             0.169 | 0.257 [0.000, 0.782] |
| 5-9   | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      15 |       8 |      2 |                  0.067 |             0.157 | 0.424 [0.000, 1.298] |
| 5-9   | all-pass    | tasktrove-curriculum_easy                  |       8 |       8 |      1 |                  0.000 |             0.192 | 0.000 [0.000, 0.000] |
| 5-9   | all-fail    | pooled                                     |      14 |       9 |      3 |                  0.071 |             0.162 | 0.440 [0.000, 1.784] |
| 5-9   | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      12 |       7 |      2 |                  0.083 |             0.164 | 0.509 [0.000, 2.158] |
| 5-9   | all-fail    | tasktrove-curriculum_easy                  |       2 |       2 |      1 |                  0.000 |             0.154 | 0.000 [0.000, 0.000] |
| 10-19 | informative | pooled                                     |      37 |      28 |      3 |                  0.622 |             0.193 | 3.221 [2.263, 4.086] |
| 10-19 | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      25 |      16 |      2 |                  0.560 |             0.176 | 3.181 [1.722, 4.450] |
| 10-19 | informative | tasktrove-curriculum_easy                  |      12 |      12 |      1 |                  0.750 |             0.228 | 3.287 [2.074, 4.452] |
| 10-19 | all-pass    | pooled                                     |     102 |      72 |      3 |                  0.078 |             0.172 | 0.457 [0.181, 0.782] |
| 10-19 | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      67 |      37 |      2 |                  0.075 |             0.155 | 0.480 [0.111, 0.953] |
| 10-19 | all-pass    | tasktrove-curriculum_easy                  |      35 |      35 |      1 |                  0.086 |             0.203 | 0.422 [0.000, 0.905] |
| 10-19 | all-fail    | pooled                                     |      36 |      23 |      3 |                  0.028 |             0.165 | 0.169 [0.000, 0.607] |
| 10-19 | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      26 |      13 |      2 |                  0.000 |             0.164 | 0.000 [0.000, 0.000] |
| 10-19 | all-fail    | tasktrove-curriculum_easy                  |      10 |      10 |      1 |                  0.100 |             0.166 | 0.602 [0.000, 2.064] |
| 20+   | informative | pooled                                     |     110 |      90 |      3 |                  0.582 |             0.165 | 3.519 [2.903, 4.146] |
| 20+   | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      79 |      59 |      2 |                  0.582 |             0.163 | 3.578 [2.817, 4.315] |
| 20+   | informative | tasktrove-curriculum_easy                  |      31 |      31 |      1 |                  0.581 |             0.172 | 3.376 [2.339, 4.484] |
| 20+   | all-pass    | pooled                                     |     386 |     249 |      3 |                  0.065 |             0.165 | 0.392 [0.241, 0.554] |
| 20+   | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     307 |     170 |      2 |                  0.065 |             0.163 | 0.401 [0.234, 0.586] |
| 20+   | all-pass    | tasktrove-curriculum_easy                  |      79 |      79 |      1 |                  0.063 |             0.176 | 0.359 [0.073, 0.664] |
| 20+   | all-fail    | pooled                                     |      77 |      56 |      3 |                  0.078 |             0.166 | 0.469 [0.108, 0.957] |
| 20+   | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      49 |      28 |      2 |                  0.102 |             0.166 | 0.614 [0.111, 1.381] |
| 20+   | all-fail    | tasktrove-curriculum_easy                  |      28 |      28 |      1 |                  0.036 |             0.166 | 0.215 [0.000, 0.687] |
| 5+    | informative | pooled                                     |     156 |     125 |      3 |                  0.596 |             0.173 | 3.443 [2.954, 3.931] |
| 5+    | informative | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     111 |      80 |      2 |                  0.577 |             0.166 | 3.466 [2.831, 4.068] |
| 5+    | informative | tasktrove-curriculum_easy                  |      45 |      45 |      1 |                  0.644 |             0.190 | 3.393 [2.665, 4.120] |
| 5+    | all-pass    | pooled                                     |     511 |     337 |      3 |                  0.067 |             0.167 | 0.399 [0.271, 0.539] |
| 5+    | all-pass    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     389 |     215 |      2 |                  0.067 |             0.161 | 0.415 [0.262, 0.576] |
| 5+    | all-pass    | tasktrove-curriculum_easy                  |     122 |     122 |      1 |                  0.066 |             0.185 | 0.354 [0.134, 0.598] |
| 5+    | all-fail    | pooled                                     |     127 |      88 |      3 |                  0.063 |             0.165 | 0.381 [0.137, 0.713] |
| 5+    | all-fail    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |      87 |      48 |      2 |                  0.069 |             0.165 | 0.418 [0.100, 0.872] |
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
| 20+   | pooled                                     |     573 |     358 |      3 | 0.782 [0.726, 0.834] |
| 20+   | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     435 |     220 |      2 | 0.779 [0.716, 0.834] |
| 20+   | tasktrove-curriculum_easy                  |     138 |     138 |      1 | 0.818 [0.718, 0.904] |
| 5+    | pooled                                     |     794 |     503 |      3 | 0.790 [0.743, 0.834] |
| 5+    | TaskTrove:DCAgent__exp_rpt_curriculum-easy |     587 |     296 |      2 | 0.785 [0.731, 0.834] |
| 5+    | tasktrove-curriculum_easy                  |     207 |     207 |      1 | 0.824 [0.752, 0.892] |
