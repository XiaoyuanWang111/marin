# Can a text value model tell which of two equally long prefixes will pass?

A test of step 3 of [marin-community/marin#13777](https://github.com/marin-community/marin/issues/13777) on public
Mochi RL rollouts. Definitions: [DEFINITIONS.md](DEFINITIONS.md). Files and the layout of the paths below:
[FILES.md](FILES.md). Not independently reviewed.

## Summary

Three cheap text value models fitted on other tasks tell which of two equally long prefixes of a pass/fail pair will
pass mainly when the failing attempt does not complete (it stops on a turn, time or token limit, or an error): 0.733
[0.719, 0.748] at half the shorter attempt and 0.817 [0.805, 0.829] at 0.9 of it, agentic families pooled (pairwise
accuracy on held-out tasks, 95% task-bootstrap intervals). When the failing attempt completed normally, the best model
is at chance on polaris-53k (0.511 [0.486, 0.537] and 0.525 [0.497, 0.555]), near chance on the agentic families (0.521
[0.510, 0.532] and 0.511 [0.499, 0.523]) and above chance on reasoning_gym (0.620 [0.596, 0.644] and 0.630 [0.605,
0.656]); among completed attempts it explains 0.1%, 0.0% and 3.7% of within-group reward variance at half length.
Pooled over both kinds of pair the agentic accuracy at half length is 0.627 [0.616, 0.638], so a pooled "beats chance"
test is passed mostly on pairs whose failing attempt does not complete. No model that reads a language model's hidden
states was run: these are floors for cheap text models.

## The question

Step 3 of #13777 ("Hypothesis or Goal"):

> Train a value model on saved rollouts. On held-out prompts, test whether it can predict which attempt will succeed
> from two equally long prefixes of answers to the same question. Hide final answers. If it beats chance, compare
> [PPO with a critic and length-adaptive advantages](https://github.com/merak0514/JustRL-II/blob/75814318f243af7e39af337c1173fc3927c9635b/docs/method.md)
> against the best critic-free setup on Snowball at a fixed cap.

Big Mochi's rollouts are not public, so this runs the test on the public rollouts of another Mochi experiment.

## Data

[`open-athena/mochi-rl-105-loop-judge-rollouts-redacted`](https://huggingface.co/datasets/open-athena/mochi-rl-105-loop-judge-rollouts-redacted)
at revision `2a7d690c8284d96e26424026a074e5279154951b`: 42 attempt shards (1,191,701,739 bytes,
`../shared/census/dl_attempts.txt`) and 595 conversation files (53,096,348,870 bytes, `../shared/build/ledger.jsonl`).
32 runs, in control and treatment arms, have graded attempts. Every run with provenance files in the dataset starts
from the same SFT checkpoint (the one run without them is the twin of a run that names it); all sample at temperature
0.7 with a cap of 126,976 tokens (22 runs) or 24,576 (10); 26 runs are graded at one policy step only and six at 9 to
50 steps (`../shared/build/labels_output.txt`). So: one starting checkpoint, at most 50 updates, a copy the publisher
redacted, and none of Big Mochi's own training records.

An attempt passes at task grade 1 and fails at 0; `outcome.reward` equals the task grade on all 130,333 graded
attempts (`../shared/build/labels_output.txt`). 4,463 graded attempts of one control run have no conversation row in
the published files (`../shared/build/checks_output.txt`), leaving 125,870 records. Without goedel (1,445, no pass)
and 1,262 partial reasoning_gym grades, 123,163 pass or fail attempts remain on 6,259 tasks in 17,778 groups (one
task, policy step and run), 5,087 of them mixed (on 2,517 tasks). Every (pass, fail) pair inside a group is used:
49,073 pairs, 9,841 single-answer on 780 tasks and 39,232 agentic on 1,737 (`public/counts.csv`). A pair's stratum is
set by its failing attempt: completed if it stopped normally (stop reason `stop`), not completed otherwise. Only 30 of
4,154 failing polaris-53k attempts and 3 of 2,171 in reasoning_gym did not stop normally, so the not-completed stratum
is almost all agentic (150 single-answer pairs).

4,841 attempts are scored `submission_failure` with reward 0 and no task grade, so they have no label and are in no
pair. All 1,885 of polaris-53k's and 1,722 of reasoning_gym's stop on the length limit (median 24,576 tokens; 34 more
in reasoning_gym stop normally). Counted as failures, they would raise the not-completed pairs of polaris-53k from 84
to 2,569 (on 173 tasks) and of reasoning_gym from 8 to 2,788 (`../shared/build/checks_output.txt`). Whether the RL
trainer used them as failures was not checked.

## Method

**Prefixes.** Model tokens are an attempt's reasoning, visible text and tool calls. A pair is cut at
L = floor(f x min(n_pass, n_fail)) model tokens, f in {0.1, 0.25, 0.5, 0.75, 0.9}; a tool result is in the prefix if
it arrived before the L-th model token, the prompt never. A pair is used at f if L >= 64 (48,058 pairs at f = 0.5;
`tables/hiding.csv`). To hide final answers in single-answer families, L is lowered for both attempts to the last
`\boxed{` of the final visible text (or that text's start) when earlier; this lowered L on 141 pairs and dropped none.

**Models**, each with an L2-regularised logistic head. K1: 51 surface statistics (41 of the model's text, such as
n-gram repetition, compression and doubt words like "wait"; 10 of the tool results, such as error shares and writes),
with no total length. K2: hashed word unigrams and bigrams tagged by source, plus character 4-grams of the last 2,000
characters. K3: a frozen [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embedding of
the last 256 word pieces; it covers 171 of the 1,737 agentic tasks, so it competes only on single-answer pairs.

**Fitting.** Per domain (single-answer, agentic), each model is fitted pointwise (each attempt's label, with group
covariates that cancel inside a pair) and pairwise (a pair's feature difference). Three inner folds by task choose
the regularisation, the form and the best of K1 to K3; five outer folds by task id hold out the test tasks. The choice
is K2, pairwise, in all ten outer fits and in the time split (`tables/best_choice.json`, `tables/selection.csv`).

**Metrics.** Pairwise accuracy: the share of pairs whose passing attempt gets the higher value (ties half); 95%
intervals from 2,000 bootstrap resamples of tasks; "above chance" if the interval lies above 0.5. Within-group variance
explained: the squared correlation (0 if negative) of value and label after removing each group's mean.

**Registered first.** Definitions and eleven forecasts preceded every fit; six of nine points fell inside their 80%
ranges and five of eight events occurred (`tables/forecast_grades.csv`). Most misses expected completed pairs to be
more readable than they are.

## Results

### Accuracy by stratum (best model, outer folds, `tables/main.csv`)

| pairs | failing attempt | f = 0.5 | f = 0.9 | pairs at 0.5 | tasks at 0.5 |
|---|---|---|---|---:|---:|
| single-answer pooled | completed | 0.571 [0.552, 0.591] | 0.584 [0.563, 0.605] | 9,653 | 755 |
| single-answer pooled | not completed | 0.513 [0.404, 0.620] | 0.500 [0.362, 0.627] | 150 | 34 |
| polaris-53k | completed | 0.511 [0.486, 0.537] | 0.525 [0.497, 0.555] | 3,969 | 324 |
| reasoning_gym | completed | 0.620 [0.596, 0.644] | 0.630 [0.605, 0.656] | 5,410 | 407 |
| agentic pooled | completed | 0.521 [0.510, 0.532] | 0.511 [0.499, 0.523] | 19,230 | 1,249 |
| agentic pooled | not completed | 0.733 [0.719, 0.748] | 0.817 [0.805, 0.829] | 19,025 | 1,137 |
| agentic pooled | either | 0.627 [0.616, 0.638] | 0.661 [0.649, 0.672] | 38,255 | 1,720 |

### Completed stratum by family (best model, outer folds, `tables/main.csv`; pairs from `public/counts.csv`)

| family | pairs, completed / not | f = 0.1 | f = 0.25 | f = 0.5 | f = 0.75 | f = 0.9 |
|---|---:|---|---|---|---|---|
| polaris-53k | 3,969 / 84 | 0.501 [0.476, 0.529] | 0.505 [0.480, 0.532] | 0.511 [0.486, 0.537] | 0.501 [0.474, 0.528] | 0.525 [0.497, 0.555] |
| reasoning_gym | 5,448 / 8 | 0.580 [0.556, 0.605] | 0.609 [0.585, 0.633] | 0.620 [0.596, 0.644] | 0.632 [0.608, 0.657] | 0.630 [0.605, 0.656] |
| math_tir | 274 / 58 | 0.538 [0.450, 0.619] | 0.453 [0.378, 0.526] | 0.489 [0.410, 0.571] | 0.496 [0.399, 0.597] | 0.536 [0.440, 0.636] |
| contrastive_solver | 6,465 / 5,709 | 0.516 [0.495, 0.535] | 0.511 [0.491, 0.532] | 0.507 [0.489, 0.527] | 0.510 [0.489, 0.530] | 0.486 [0.467, 0.505] |
| multi_solver | 965 / 2,471 | 0.468 [0.417, 0.522] | 0.507 [0.459, 0.552] | 0.526 [0.480, 0.568] | 0.516 [0.469, 0.566] | 0.496 [0.457, 0.536] |
| nemotron-terminal-pivot | 5,398 / 91 | 0.478 [0.397, 0.557] | 0.516 [0.488, 0.544] | 0.560 [0.536, 0.584] | 0.562 [0.536, 0.585] | 0.566 [0.539, 0.590] |
| swe-rebench-v2-1-repaired | 2,684 / 9,747 | 0.505 [0.477, 0.530] | 0.476 [0.447, 0.504] | 0.499 [0.473, 0.526] | 0.485 [0.457, 0.512] | 0.493 [0.464, 0.520] |
| tasktrove-curriculum_easy | 2,050 / 796 | 0.524 [0.491, 0.556] | 0.488 [0.451, 0.521] | 0.507 [0.466, 0.549] | 0.527 [0.491, 0.565] | 0.499 [0.464, 0.532] |
| tasktrove-dcagent-curriculum-easy | 2,384 / 472 | 0.510 [0.481, 0.537] | 0.512 [0.484, 0.542] | 0.518 [0.491, 0.546] | 0.513 [0.481, 0.545] | 0.496 [0.462, 0.528] |

Among the agentic families only nemotron-terminal-pivot is above chance, from f = 0.5 on (0.560 to 0.566).

### Not-completed stratum by family (best model, outer folds, `tables/main.csv`)

| family | pairs at 0.5 | f = 0.1 | f = 0.5 | f = 0.9 |
|---|---:|---|---|---|
| swe-rebench-v2-1-repaired | 9,728 | 0.639 [0.620, 0.658] | 0.773 [0.755, 0.790] | 0.858 [0.845, 0.870] |
| contrastive_solver | 5,564 | 0.623 [0.596, 0.650] | 0.701 [0.675, 0.727] | 0.778 [0.756, 0.801] |
| multi_solver | 2,381 | 0.607 [0.572, 0.637] | 0.691 [0.634, 0.741] | 0.772 [0.725, 0.815] |
| tasktrove-curriculum_easy | 796 | 0.543 [0.483, 0.601] | 0.657 [0.590, 0.715] | 0.812 [0.767, 0.854] |
| tasktrove-dcagent-curriculum-easy | 472 | 0.560 [0.499, 0.621] | 0.672 [0.604, 0.734] | 0.737 [0.674, 0.799] |

The other families have under 100 such pairs. The agentic K1's largest weights are on word 4-gram repetition (-1.05)
and the number of tool results (-0.47), and K2's largest positive ones include "] now", "let", "me check" and "verify"
(`tables/coef_k1_agentic.csv`, `tables/coef_k2_agentic.csv`). Our reading: the value favours prefixes that keep
reasoning between commands without repeating themselves, which tells an attempt that loops until a limit from a pass.

### Variance, time split, length and hidden answers

Within-group reward variance explained at f = 0.5 and 0.9 (`tables/variance.csv`), on passes and completed failures:
polaris-53k 0.1% [0.0, 0.4] and 0.1% [0.0, 0.6], reasoning_gym 3.7% [2.5, 5.2] and 4.7% [3.2, 6.4], agentic 0.0% [0.0,
0.1] at both; on agentic passes and failures that did not complete, 14.3% [12.5, 16.2] and 20.5% [18.5, 22.4].

Fitted on policy steps 1 to 10 and tested after step 20 on unseen tasks, completed rows stay within 0.02 of the outer
folds (polaris-53k 0.506 [0.468, 0.545] and 0.537 [0.495, 0.581], reasoning_gym 0.601 [0.563, 0.639] and 0.628 [0.589,
0.668]); agentic not completed falls to 0.657 [0.633, 0.682] and 0.771 [0.751, 0.792], with other test pairs and fewer
training pairs (28,392 against 38,574 to 39,368, `tables/selection.csv`) as causes not told apart.

The models do not read total length. The passing polaris-53k attempt is the shorter in 0.458 [0.421, 0.496] of
completed pairs (`tables/rules.csv`). On agentic not-completed pairs "the shorter attempt passes" scores 0.518 at f =
0.5, while the model scores 0.744 [0.721, 0.766] and 0.813 [0.795, 0.831] on the 3,630 pairs whose lengths differ by
under 20%; at f = 0.5 and 0.9 this matching moves completed accuracy by at most 0.015 in polaris-53k, reasoning_gym and
the pooled rows. Inside one group and label, value and log length correlate at 0.011 [-0.038, 0.063] (polaris-53k),
-0.049 [-0.088, -0.012] (reasoning_gym) and 0.023 [0.003, 0.041] (agentic) (`tables/a4_length.csv`). An answer-like
phrase (`\boxed{`, "answer is", "final answer", "answer:") is in either prefix in 26.5% of polaris-53k pairs at
f = 0.5 and 81.5% at 0.9; on the other pairs accuracy is 0.508 [0.480, 0.535] and 0.514 [0.464, 0.565] for
polaris-53k and 0.623 [0.596, 0.649] and 0.644 [0.615, 0.671] for reasoning_gym (`tables/a5_stated.csv`).

### JustRL II's own-length protocol

[JustRL II](https://panhaoxuan.notion.site/justrl-ii-scaling-small-llms-to-128k-reasoning-with-a-critic) (section 5.2)
reads its critic, a full copy of its 2B policy trained online, at fractions of each rollout's own length on one
60-prompt snapshot of training rollouts: within-group AUC rises from 0.57 over the first fifth to 0.67 over the last,
and in the last fifth the attempt it values highest passes 78.3% of the time and the lowest 38.3%, against 61.7% at
random. With every attempt of a mixed test group cut at g of its own length (`tables/a1_own.csv`), the agentic text
model's pairwise accuracy rises from 0.613 [0.601, 0.624] at g = 0.2 to 0.709 [0.696, 0.722] at g = 1.0, and its highest-valued
attempt passes 0.607 to 0.713 of the time against pass rates of 0.539 to 0.551; polaris-53k stays at 0.487 to 0.528.

## Controls

**Shuffled labels** (permuted inside each group, the whole pipeline rerun; `tables/shuffled.csv`): 57 of 72 intervals
contain 0.5, and 21 of the 24 selected-form rows. K2 is at 0.492 to 0.507 everywhere, but its agentic row at f = 0.9
(pairwise, also its selected form) is 0.492 [0.485, 0.500] with upper end 0.4997: it misses 0.5, which the control
requires of every interval. K3 contains 0.5 everywhere. The other 13 misses are K1 and K1-text rows (0.482 to 0.527),
largest on single-answer pairs in the pairwise form: K1 0.526 [0.510, 0.540] at f = 0.5 and 0.527 [0.512, 0.541] at
0.9. Exploratory checks after this table found no leak (their outputs are not in these tables); the cause of this
deviation of about 0.026 is unknown. No "best" row uses K1.

**Planted signal** (`synthetic_k1k2.csv`, `synthetic_k3.csv`; real cut, features and fitting): synthetic passes carry
a marker word and extra doubt words from model token 400 on. Before it, 15 of 16 K1 and K2 intervals and all 8 K3
intervals contain 0.5 (the miss: K1 pointwise at L = 100, 0.531 [0.504, 0.559]); from L = 450, K1 and K2 are at 0.966
to 1.000 and K3 at 0.946 and above. **Causality:** unit tests (`test_p2lib.py`) check that no feature changes when the
text after the cut changes, and that empty prefixes give identical features. **Shared prompt texts** (exploratory,
after the results; `public/prompt_twins.csv`): without test tasks whose prompt text also belongs to a task in another
fold, reasoning_gym is 0.606 [0.576, 0.635] and 0.611 [0.580, 0.642] (1,624 and 1,630 pairs on 125 tasks left out).

## Label noise

The records carry no answer key. One reader compared the final answers of 40 failing completed attempts from mixed
groups per family, drawn with a fixed seed before any fit (`tables/grader_noise_sample.csv`), with the passing answers
of the same group (`tables/grader_noise_marks.csv`). polaris-53k: 18 wrong, 20 right answers lost to format or key
(50%, Wilson 95% [35%, 65%]), 2 cannot tell; reasoning_gym: 33 wrong, 1 lost (2.5%, [0.4%, 13%]), 6 grids not checked
in full. The polaris-53k losses are multi-part answers where the passing attempts give one part, values inside a
sentence or `\text{}`, option letters, and equal values written another way (45 degrees against pi/4). Earlier
readings agree: in the Polaris recheck that #13777 cites, of 40 losing responses "21 lost credit because of the prompt,
format or key" (that sample also holds cap hits), and
[#13681's report](https://gist.github.com/karansag/5ca3384ef59f09353d327236d4868ddb) found "Of 2,932 zero-reward
answers that finished normally in steps 0–66, we judged 1,710 (58%) to be correct".

What this bounds (a reading): if a share q of completed-failure pairs hold a failing attempt that is in fact right, a
perfect reader of correctness scores about 0.5 on those pairs, so about 1 - q/2 overall. At q = 0.5 (a share of
sampled attempts, used as a rough share of pairs) the polaris-53k ceiling is about 0.75; solving 0.511 = (1 - q) a +
q/2 gives a of about 0.52 on cleanly graded pairs. So label noise alone does not explain why polaris-53k is at
chance.

## What this shows and what it does not

- Floors for cheap text models with linear heads. A model reading a language model's hidden states (K4 in
  DEFINITIONS.md) was not run, so nothing here bounds what a learned critic can do on completed pairs.
- One starting checkpoint, short runs, a redacted public copy and none of Big Mochi's records; its numbers may differ.
  Cap hits scored as submission failures are outside the pairs.
- One reader's label-noise marks; models compared by separate intervals, with no paired test; no independent review.

## What it may suggest for step 3

Two readings, offered only as suggestions; the maintainers know Big Mochi's data far better than these records show.

First, it may help to report the step 3 test separately for pairs whose failing attempt completed normally. Here a
text model clears "beats chance" on pooled agentic pairs (0.627 [0.616, 0.638]) mostly through failing attempts that
hit a limit or an error, which the outcome reward already marks at the end; on completed pairs it is at 0.521 and
0.511. This would apply the issue's own "Separate completion from accuracy" ("Track cap hits and accuracy on questions
the baseline reliably finished in independent attempts.") to the critic test. It may matter more on math data: of the
40 losing Polaris responses in the recheck that #13777 cites, "Eighteen hit the token cap". Here such attempts are
submission failures outside the pairs, so the 30 of 4,154 graded polaris-53k failures that did not complete say
nothing about how often polaris-53k attempts hit the cap.

Second, own-length numbers may not show that a critic reads correctness. A cut at a fraction of each attempt's own
length lets a model read how far along the attempt is: these text models reach an agentic pairwise accuracy of 0.613 to
0.709 that way, close to JustRL II's 0.57 to 0.67 in shape and size, while being near chance on equal-length completed pairs.

## Reproduce

Python with numpy, pandas, pyarrow, scipy, scikit-learn (1.10; other versions were not recorded), tokenizers,
onnxruntime and pytest, plus curl; `WORK/venv` is the Python that `run_part2.sh` calls. The tokenizer is
[marin-community/marin-tokenizer-tools](https://huggingface.co/marin-community/marin-tokenizer-tools) at
`3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`; K3 reads `onnx/model_qint8_avx512_vnni.onnx` and `tokenizer.json` of
all-MiniLM-L6-v2 at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The commands run from this folder; `../shared/` holds
the build scripts and the census files. Wall-clock times of one run each; FILES.md gives their start and end times.

```bash
BASE=https://huggingface.co/datasets/open-athena/mochi-rl-105-loop-judge-rollouts-redacted/resolve/2a7d690c8284d96e26424026a074e5279154951b
TOK=WORK/tok/marin-tokenizer-tools-3f6879a/tokenizer.json
MD=WORK/part2/models/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
mkdir -p ATT DL WORK/build
# 42 attempt shards; check each against ../shared/census/hf_file_list_2a7d690c.json (size, sha256)   not timed
while read -r size f; do curl -sL --fail "$BASE/$f" -o "ATT/$(echo "$f" | tr / @)"; done < ../shared/census/dl_attempts.txt
python -I ../shared/build/rollout_labels.py ATT WORK/build/attempts.parquet > WORK/build/labels_output.txt   # 1 min 13 s
python -I ../shared/build/rollout_build.py stream ../shared/census/hf_file_list_2a7d690c.json \
    WORK/build/attempts.parquet "$TOK" WORK/build --dl-dir DL --workers 3   # 55 min 22 s; fetches, checks, deletes 595 files
python -I ../shared/build/rollout_finalize.py WORK/build WORK/build/outputs_sha256.txt       # 8 s (on a linked copy)
python -I ../shared/build/rollout_answers.py WORK/build "$TOK"                                     # 18 min 56 s
python -I ../shared/build/rollout_checks.py WORK/build > WORK/build/checks_output.txt             # under 2 min
bash run_part2.sh WORK plan                                                                        # under 6 min
bash run_part2.sh WORK features                                                                    # 27 min 8 s
bash run_part2.sh WORK lanes        # 83 min 41 s; fits, K3, tables in WORK/part2/full/tables
bash run_part2.sh WORK stepc        # not timed; weights and by-eye fragments (kept out of public files)
python -I public/count_records.py WORK/part2/full counts.csv                                       # not timed
python -I public/check_prompt_twins.py . WORK/part2/full prompt_twins.csv                          # not timed
python -I p2_synthetic.py "$TOK" synthetic_k1k2.csv                                                # not timed
python -I p2_synthetic.py "$TOK" synthetic_k3.csv "$MD"                                            # about 8 min
PYTHONPATH=. python -m pytest -q -c /dev/null test_p2lib.py                                       # 11 passed, 4.13 s
(cd ../shared/build && python -m pytest -q -c /dev/null test_rollout_extract.py)                  # 28 passed
```

`-c /dev/null` keeps out the pytest settings of Marin's root `pyproject.toml`. The original run of `run_part2.sh` had
one more step, which read label lists of another analysis that are not public. That step and its outputs are left out
of this copy; no table here and no number in this report comes from it.
