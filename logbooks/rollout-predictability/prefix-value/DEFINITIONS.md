# Definitions of the prefix value-model measurement

These definitions belong to [the report](PREFIX_VALUE_REPORT.md). Sections 0.1 to 0.6 were written before any model
was fitted and before any pair-level number was computed. Sections 0.7 and 0.8 were added before any fit. Section 0.9
was written after an end-to-end run on a development copy of 5% of the records, whose numbers are not reported and
decided nothing, and before any fit on the full record set. Section 0.11 was written before any table on the full
record set existed. Nothing below was changed after results were seen.

The only data looked at before the definitions were written: the build's label counts
(`../shared/build/labels_output.txt`), the build's scripts, the schema and length distribution of one raw conversation
file, and the formats of tool calls and tool results in that file (to write the tool-result features of K1).

Script and file names are relative to the folders listed in [FILES.md](FILES.md).

### 0.1 Records, labels, groups, families

- Record: one row of the build's `rollouts/*.parquet`, one per graded rollout. Fields as written by
  `../shared/build/rollout_build.py`: `segments` as (role, kind, text, n_tokens, turn, source, orig_chars),
  `n_model_tokens`, `answer_token`, `visible_start_token`, `answer_marker`, `label`, `stop_reason`, `group_id`,
  `task_id`, `family`, `policy_step`, `run`.
- Label (`../shared/build/rollout_extract.py`, `task_grade`): `pass` when the attempt's task grade equals its maximum
  (1), `fail` at its minimum (0), `partial` strictly between, `none` without a task grade. In these records the
  recorded `outcome.reward` equals the task grade on every graded attempt (`../shared/build/labels_output.txt`).
  Attempts with label `partial` or `none` are excluded everywhere: they are neither in pairs nor in training targets.
- Group: one `group_id` (one task, one policy step, one run). Pairs: inside one group, every (pass, fail) pair.
- Stratum, set by the failing attempt of the pair: completed (`stop_reason == "stop"`) or not completed (any other
  stop reason).
- Families: the build's `family` (`../shared/build/rollout_extract.py`, `family_of`). Single-answer: `polaris-53k`,
  `reasoning_gym`, `math_tir`. Agentic: every other family with at least one mixed group (`swe-rebench-v2-1-repaired`,
  `contrastive_solver`, `multi_solver`, `nemotron-terminal-pivot`, `tasktrove-dcagent-curriculum-easy`,
  `tasktrove-curriculum_easy`). `goedel` has no pass and no pair and is excluded.
- Domain: models are trained separately for the single-answer domain and the agentic domain, with the families of a
  domain pooled and family as a covariate.

### 0.2 Prefixes

- Model-token stream: the segments with role `assistant` and kind `reasoning`, `text` or `tool_call`
  (`is_model_segment`), in order; n = `n_model_tokens` = the sum of their `n_tokens`, delimiter tokens included as
  the build counts them.
- Prefix at L: segments are taken in order. A model segment whose stream span is [c, c + n) is included whole if
  c + n <= L, cut after its first k = L - c tokens if c < L < c + n, and left out if c >= L. A non-model segment
  (a tool result or other observation) is included if and only if the model has written fewer than L tokens before
  it, so a tool result that arrives exactly when the model has written its L-th token is left out. The prompt is never
  part of the prefix.
- Cutting a segment at k tokens: the segment text is re-tokenized with the build's tokenizer (no special tokens);
  lead = 1 for `reasoning` and `tool_call` segments (their count includes the opening delimiter, whose text is
  stripped), else 0; with m re-tokenized tokens, k' = clip(k - lead, 0, m) when |n - lead - m| <= 2, otherwise
  k' = clip(round((k - lead) x m / (n - lead)), 0, m); the cut is at the end offset of token k'.
- Prefix text P: each included segment as a header line `[<kind>]` followed by its (cut) text, joined by newlines.
  Model text M: the (cut) texts of the included model segments joined by newlines. Environment text E: the included
  non-model segment texts. Tool results are as the build stored them: the first 1,500 and the last 500 characters
  (`cut_text`).
- Equal length: L = floor(f x min(n_pass, n_fail)), f in {0.1, 0.25, 0.5, 0.75, 0.9}.
- Final answers hidden (single-answer families): a = the build's `answer_token`, the number of model tokens before the
  last `\boxed{` of the final visible text, or before the start of the final visible text when it has no box; -1 when
  not found. If a >= 0 and a < L for either attempt, L is lowered to the smaller such a for both. A pair is used at f
  only if the final L >= 64. Reported: how often L was lowered and how often a pair was dropped by the rule.
- f = 0 check: at L = 0 both prefixes are empty, every feature is equal, and accuracy must be exactly 0.5.

### 0.3 Value models

All heads are L2-regularised logistic regressions (scikit-learn `LogisticRegression`, solver `lbfgs` for dense and
`liblinear` for sparse inputs), C in {0.03, 0.3, 3}.

- K1, surface statistics of the prefix (no total-length feature; every count is of the prefix only):
  - text group (the model's own text M): repetition rate 1 - distinct/total of word n-grams of M for n = 1, 2, 3, 4;
    the same for n = 2 and 4 inside the last 512 words of M; zlib (level 6) compressed size over raw size of the last
    8,192 and the last 2,048 characters of M; share of the L prefix tokens that are reasoning, visible text and tool
    calls; complete lines of M per 1,000 characters, share of empty lines, share of non-empty lines that repeat an
    earlier line exactly, mean line length; characters of M per prefix token; shares of digits, non-ASCII
    characters, backslashes, upper-case letters and ASCII punctuation among the characters of M; mean word length;
    rates per 1,000 words of M of each of the restart or doubt items `wait`, `hmm`, `actually`, `alternatively`,
    `but`, `however`, `maybe`, `perhaps`, `mistake`, `wrong`, `again`, `verify`, `recheck`, `let me`,
    `double check` (also `double-check`), `hold on`, `not sure`, and of all of them together; the same total rate
    inside the last 512 words of M.
  - tool-result group (the environment's feedback inside the prefix; all zero for single-answer tasks):
    log(1 + number of tool results); characters of E per prefix token; share of tool results that are errors and
    whether the last tool result in the prefix is an error, where a tool result is an error if it shows a non-zero
    `"exit_code"` or contains (case-insensitive) `traceback`, `error`, `exception`, `no such file`,
    `command not found` or `failed`; log(1 + number of commands) and log(1 + number of distinct commands), where a
    command is a tool-call segment's text or one `"keystrokes"` value inside a visible-text segment (whitespace
    collapsed); log(1 + number of file writes), where a write is a command that contains an output redirection
    (`>` or `>>` other than `2>&1` and `>/dev/null`), `tee `, `sed -i`, a here-document (`<<`), `patch`,
    `apply_patch`, `str_replace`, `create_file`, `write_file` or `edit_file`; whether a command was run after the
    last write so far (0 when there is no write); whether any file path named in the task prompt appears in a command
    so far, and the share of those paths that do (a path is a match of `(?:/[\w.\-]+){2,}` or of a file name with
    one of the extensions py, js, ts, go, rs, java, c, cc, cpp, h, json, yaml, yml, toml, md, txt, csv, tsv, sh, sql,
    rb, php, html, css, ipynb; 0 when the prompt names none). The prompt is used only to list these paths.
  - K1 is the text group plus the tool-result group. K1-text (the text group alone) is reported beside it as an
    ablation and is not a candidate for "best".
  - Features are standardised on the training rows and clipped to [-5, 5].
- K2, hashed n-grams with a linear head: block A, word unigrams and bigrams of P (words are maximal runs of ASCII
  letters, digits, `_` or non-ASCII characters, lower-cased; every other non-space character is a one-character
  token), each tagged by its source (model or environment); block B, case-sensitive character 4-grams of the last
  2,000 characters of P. Each block is hashed (64-bit polynomial hash) into 2^20 buckets, counts become
  log(1 + count), and each block is L2-normalised. Buckets are kept only if they occur in at least 0.5% of a fixed
  random sample of 4,000 graded rollouts' full texts (seed 0; no label is used); if that leaves more than 1,500
  nonzeros per vector on average on that sample, the threshold is raised to the first of 1%, 2%, 5% that does not.
  A word or word n-gram enters a prefix only when its last word is closed inside the prefix (the character after it
  is in the prefix), so no feature depends on text after L. [Note added with the results: on the full record set no
  threshold met the target, and the code used the last one, 5%.]
- K3, a frozen text embedding with a linear head: `sentence-transformers/all-MiniLM-L6-v2` at revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (licence Apache-2.0), run through the ONNX int8 file
  `onnx/model_qint8_avx512_vnni.onnx` of the same revision with onnxruntime, mean pooling over tokens and
  L2-normalisation (the model's own sentence-transformers configuration). Input: the last 254 word pieces of P plus
  the two special tokens (256 positions, the model's training length; 512 positions were considered and not used,
  because the model was trained at 256 and runs faster there). Coverage, fixed from the measured speed
  before the main run, in this order of priority: (1) every single-answer pair cut at all five f, every
  single-answer group cut, and the pointwise cuts of single-answer mixed groups plus a 20% random sample (seed 6) of
  the other single-answer rollouts; (2) the shuffled-label control at f = 0.5; (3) the own-length cuts of A1; (4) the
  shuffled-label control at f = 0.9; (5) a 10% random sample (seed 7) of the agentic tasks that have pairs, with all
  their cuts.
- Training forms, for each K:
  - pointwise: every graded pass or fail rollout of the training tasks (mixed group or not) at one cut: f drawn
    uniformly from the five values and a partner drawn uniformly from the other graded attempts of its group (from the
    opposite label when the group is mixed), L = floor(f x min(n_self, n_partner)), final answers hidden with both,
    used if L >= 64; target = label; covariates: family one-hot, the group's smoothed log-odds of passing
    logit((passes + 0.5) / (attempts + 1)) and log L, which are equal for two attempts of one group cut at one L and so
    cancel inside every pair and every group.
  - pairwise: every training pair at one f drawn uniformly from its usable f values, x_a - x_b in random order, target
    1 if a passes, no intercept.
  - Selection: inside the training tasks, 3 inner folds by task; for each K, each form and each C, fit on two inner
    folds and score pairwise accuracy on the held-out inner fold's training pairs (each at its drawn f), mean over the
    three. Each form keeps its best C (the "pointwise" and "pairwise" rows); the form with the higher inner accuracy
    is K's "selected" row. The outer test tasks are touched once, by the refitted models.
  - Best of K1 to K3 (the quantity the forecasts grade): per outer fold and domain, the K whose selected row has the
    highest inner accuracy, among K1, K2 and, where it covers every pair of the domain, K3. The maximum over models
    on the test pairs was also to be shown, marked "optimistic, chosen on test". [Note added with the results: no
    table has this row.]

### 0.4 Splits

- Outer: 5 folds grouped by task id (sorted task ids shuffled with seed 0, assigned round-robin).
- Time: fit on graded rollouts and pairs at policy steps 1 to 10; test on pairs at steps above 20 whose task id has no
  graded row at steps 1 to 10. Inner folds for selection inside the fit set.

### 0.5 Metrics (by family, stratum and f, and pooled for single-answer and for agentic families)

- Pairwise accuracy: 1 if the passing attempt's value is higher, 0.5 on a tie. 95% interval: percentiles of 2,000
  bootstrap resamples of tasks (seed 0). "Above chance": the interval lies above 0.5.
- The same on length-matched pairs: |n_pass - n_fail| < 0.2 x max(n_pass, n_fail).
- Rules that use total length, which no value model sees: accuracy of "the shorter attempt passes" and of "the longer
  attempt passes" (ties 0.5); share of pairs whose passing attempt is the shorter (ties half).
- Within-group reward variance explained: test groups are the groups of the test tasks that, after keeping the
  stratum's attempts (all: every pass and fail; completed: passes and completed failures; not completed: passes and
  failures that did not complete), have at least one pass and one fail. Each kept attempt is cut at
  L_g = floor(f x the shortest kept attempt), lowered to the smallest answer start below it among kept attempts, and
  the group is dropped at f if L_g < 64. Value minus its group mean and label minus its group mean are pooled over all
  test groups; the share is max(0, r)^2 with r = sum(v l) / sqrt(sum(v^2) sum(l^2)) of the residuals, with a
  2,000-resample task bootstrap interval.

### 0.6 Controls

- Shuffled labels: labels permuted inside each group (seed 1), pairs and strata rebuilt, the whole pipeline rerun;
  every model's pooled accuracy interval must contain 0.5.
- Planted signal: synthetic records whose passing attempts contain a marker word and extra doubt words only from a
  known token position p0 on, with lengths drawn the same way for both labels; accuracy must be near 0.5 for L < p0
  and above it for L > p0.
- Causality: features computed at L are unchanged when the text after L is changed (unit tests, every K).

### 0.7 First addition (written before any fit)

- Grader-noise sample: 40 failing completed attempts per family for `polaris-53k` and `reasoning_gym`, drawn from
  failures with stop reason `stop` in mixed groups (numpy `default_rng(20261225)`, choice without replacement over the
  sorted rollout ids), saved before any model is fitted, and classified by one reader as wrong answer, right answer
  lost to format or key, no final answer given, or cannot tell. The reference is the passing attempts of the same
  group, because the task key is not in the records.
- Side table on answers: final answer = the content of the last balanced `\boxed{...}` in the final visible text;
  else the content of the last `<answer>...</answer>`; else the last non-empty line of the final visible text with a
  leading `final answer:` or `answer:` removed, if it is at most 200 characters; else extraction fails. Normalised by
  removing all whitespace, lower-casing, removing a remaining `\boxed{...}` wrapper and stripping trailing `.,;:!?`.
  Reported per single-answer family: how often extraction fails, the share of completed pass and fail pairs whose two
  normalised answers are equal (grader noise by construction), and pairwise accuracy at each f on pairs whose two
  answers were both extracted and differ. The main rows stay on all pairs.
- Label-noise rates are stated beside the completed-failure accuracies as a bound and are not used to correct
  anything.
- K1's tool-result group above is part of this addition; K1 is reported with and without it.

### 0.8 Second addition (written before any fit)

Descriptive metrics, so that the numbers can sit beside JustRL II's and other published ones. The forecast rows of
0.9 are unchanged. Every item uses the models fitted for the main rows (each K's selected form; K3 only where it has
embeddings) and the same outer folds.

- A1, JustRL II's protocol: every pass or fail attempt of the mixed test groups is cut at its own length,
  L = floor(g x n_own), g in {0.2, 0.4, 0.6, 0.8, 1.0}, lowered to its own final-answer start when that is smaller,
  kept if L >= 64. Reported per g: within-group AUC (ties half) averaged over groups with at least one pass and one
  fail that have values; best-of-group (the share of those groups where the attempt with the highest value passed,
  ties shared) and worst-of-group (the same for the lowest value); the random baseline, the mean pass rate of those
  groups; 2,000-resample task bootstrap intervals. Own-length fractions let a model read how far along each attempt
  is (the longer attempt is read at a later token), which the equal-length rows do not.
- A2, pooled AUC: every graded pass or fail rollout of the test tasks at its pointwise cut (one f per rollout, drawn
  as in 0.3), grouped by that f; the AUC of the value (features only, without the covariates) against the label over
  all of them, beside the within-pair accuracy at the same f, and two references that need no model: the
  leave-one-out pass rate of the rollout's group (the family's training base rate for a rollout alone in its group)
  and the family's base rate on the training tasks.
- A3, explained variance two ways: (a) the within-group share of 0.5; (b) JustRL II's form on the mixed test groups at
  the group cuts of 0.5 (stratum all): ref = the leave-one-out mean label of the group; d = value minus the
  leave-one-out mean value of the group; value estimate v = clip(ref + b d, 0, 1) with b the least-squares slope of
  (label - ref) on d over the training tasks' mixed groups at the same f; reported 1 - sum(label - v)^2 /
  sum(label - ref)^2 (above 0 means the model adds to the leave-one-out baseline that RLOO-N uses), and, relative to
  the pooled label variance, 1 - sum(label - v)^2 / sum(label - mean)^2 beside the same for ref alone.
- A4, length diagnostic: mixed test groups at the group cut of f = 0.5 (stratum all); inside cells of one group and
  one label with at least two attempts, value and log total length are demeaned; their pooled correlation with a task
  bootstrap interval.
- A5, answers stated early (single-answer families): a prefix is flagged if its model text contains `\boxed{` or,
  case-insensitive, `answer is`, `final answer` or `answer:`. Per family and f: the share of pairs with either prefix
  flagged, and pairwise accuracy on the pairs with neither flagged.
- Compute order if time is short: A1 to A3 first. K3 enters A1 to A5 only for the single-answer families.

### 0.9 Forecasts and how they are graded

Forecasts were registered before any fit, at 80% ranges for the point estimate; "above chance" means the 95%
bootstrap interval lies above 0.5. Rows P2-a to P2-h came first; P2-i to P2-k were added before any fit and before any
conversation text was analysed. All rows are about the best of K1 to K3, held-out tasks, pairwise accuracy.

| Id | Quantity | Forecast |
|---|---|---|
| P2-a | polaris-53k, failure completed, f = 0.5 | 0.54 [0.50, 0.59]; above chance 45% |
| P2-b | polaris-53k, failure completed, f = 0.9 | 0.58 [0.52, 0.65]; above chance 70% |
| P2-c | reasoning_gym, failure completed, f = 0.5 and f = 0.9 | 0.57 [0.51, 0.64] and 0.63 [0.55, 0.72]; above chance at 0.5: 65% |
| P2-d | agentic families pooled, failure completed, f = 0.5 | 0.60 [0.54, 0.67]; above chance 85% |
| P2-e | all families, failure not completed, f = 0.5 | 0.72 [0.62, 0.82]; K1 alone within 0.04 of the best: 60% |
| P2-f | accuracy does not fall as f grows, in every family with 1,000 or more completed pairs (steps down under 0.02 are ignored) | 80% |
| P2-g | K4, if run: gain over the best of K1 to K3 on polaris-53k, failure completed, f = 0.9 | +0.03 to +0.10; more than +0.02: 65% |
| P2-h | polaris-53k, f = 0.5: the value explains under 5% of within-group reward variance | 70% |
| P2-i | polaris-53k, failure completed: the passing attempt is the shorter of the two (in model tokens) | 0.60 [0.52, 0.68] of pairs |
| P2-j | polaris-53k, failure completed, f = 0.9: restricting to pairs whose total lengths differ by under 20% lowers the best critic's accuracy by less than 0.03 | 60% |
| P2-k | share of within-group reward variance the best of K1 to K3 explains at f = 0.9, failure completed: polaris-53k and agentic families pooled | 3% [0%, 8%] and 8% [2%, 18%] |

How the rows are read, where a row leaves a choice open (`p2_report.py` applies this reading):

- "Best of K1 to K3" is the nested best of 0.3 (model `best`, form `selected`), outer task folds.
- A point with an interval (P2-a to P2-e, P2-i, P2-k) holds when the measured point lies inside the 80% range. A
  probability row (the "above chance" parts, P2-e's second part, P2-f, P2-h, P2-j) names an event; it holds when the
  event occurred, and its probability is kept beside it for scoring.
- P2-e: family set "POOLED all", stratum not completed, f = 0.5; "K1 alone within 0.04 of the best" means best minus
  K1 (form selected) is under 0.04.
- P2-f: the families with at least 1,000 completed pairs (counted before any drop at a given f); for each, the best
  model's accuracy at f = 0.1, 0.25, 0.5, 0.75, 0.9 in the completed stratum; the row holds when no step from one f to
  the next falls by 0.02 or more, in every such family.
- P2-h: stratum all (the row names no stratum), within-group share of 0.5 at f = 0.5, under 0.05.
- P2-i: all completed polaris-53k pairs (no f involved), ties count half, with a task bootstrap interval.
- P2-j: best model, polaris-53k, completed, f = 0.9: accuracy on all pairs minus accuracy on length-matched pairs is
  under 0.03.
- P2-k: stratum completed, f = 0.9, within-group share of 0.5, polaris-53k and POOLED agentic.
- P2-g concerns K4, a small language model with a scalar head per token, which was not run: "not run".

### 0.10 (omitted)

A descriptive comparison with label lists that are not public. No definition or forecast above depends on it, and the
report uses none of its numbers.

### 0.11 Pair reading by eye (choices fixed before any table on the full record set)

- Families: polaris-53k, reasoning_gym and, as the agentic family, the one with the most completed pairs
  (contrastive_solver, 6,465 completed pairs).
- Model: the nested best (model `best`, outer folds); f = 0.5; completed stratum only, since that is the stratum the
  question is about (single-answer families have almost no other pairs).
- "Confidently right" and "confidently wrong": the 15 test pairs with the largest and the 15 with the most negative
  value difference (passing minus failing, divided by the standard deviation of the values in the family), read with
  `p2_eye.py pairs`, which prints the K1 numbers of both prefixes and the last 300 characters before each cut. The
  weights of K1 and K2 (`p2_coef.py`, averaged over the five outer folds) are read beside them.
