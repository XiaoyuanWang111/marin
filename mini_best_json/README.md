# `checkpoint-scores/best.json` over a long run

Three short scripts about the in-run checkpoint Mini of
[#13194](https://github.com/marin-community/marin/pull/13194), checked against main at `4b7573f`.

## `best.json` stops updating

`_best_score` ranks candidates on the trials graded by every eligible receipt under the settings key. A receipt is
eligible with as few as 80% of a benchmark's trials graded, so each excused outage removes its trial from every
later comparison. Once one benchmark has no shared trial, `_best_score` returns `None` and `_write_best` leaves
`best.json` at the last step chosen before that.

```bash
uv run --frozen python mini_best_json/reproduce_best_json_stops.py
```

writes six complete receipts with rising scores through the real `_write_best`. In each of the first five a
different tb2 row's three trials are missing (12 of 15 graded); the sixth has every trial.

```
scored step  5 (pooled 0.05): best.json step 5, tb2 shared 12
scored step 10 (pooled 0.10): best.json step 10, tb2 shared 9
scored step 15 (pooled 0.15): best.json step 15, tb2 shared 6
scored step 20 (pooled 0.20): best.json step 20, tb2 shared 3
scored step 25 (pooled 0.25): best.json step 20, tb2 shared 3
scored step 30 (pooled 0.30): best.json step 20, tb2 shared 3
```

Five receipts is the fewest that can do this: tb2 and ot-tblite may each lack 3 of 15 trials, the 12-trial
evaluations 2, and the 8- and 6-trial ones 1.

`python mini_best_json/best_json_stop_probability.py` gives the chance that `best.json` has stopped after K scored
checkpoints when every trial is missing independently with probability q and only eligible receipts count. The
result is exact under that model. The outage rate of a real run is not public.

| q per trial | K = 20 | K = 50 | K = 100 | K = 200 | Median K at the stop |
|---|---:|---:|---:|---:|---:|
| 0.5% | 0.0000 | 0.0001 | 0.0040 | 0.1379 | 274 |
| 1% | 0.0000 | 0.0032 | 0.1249 | 0.9677 | 139 |
| 2% | 0.0005 | 0.1008 | 0.9582 | 1.0000 | 72 |
| 5% | 0.0461 | 0.9961 | 1.0000 | 1.0000 | 32 |

## What the pooled score resolves

The checkpoint Mini has 184 trials in 16 benchmarks, and the pooled score weights the benchmarks equally, so one
trial moves it by 0.4 to 1.0 points. `python mini_best_json/checkpoint_mini_noise.py` gives the noise of that score
on unchanged weights and three ways of reading K receipts. Points throughout; "detectable" is the total change
found with 80% power at a two-sided 5% level.

| Within-item share | SD of one score | SD of a difference | K | Highest score minus its expected value | Detectable, last minus first | Detectable, slope |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3.51 | 4.97 | 50 | 7.90 | 13.91 | 4.72 |
| 1 | 3.51 | 4.97 | 200 | 9.65 | 13.91 | 2.40 |
| 1/2 | 2.48 | 3.51 | 50 | 5.59 | 9.84 | 3.34 |
| 1/2 | 2.48 | 3.51 | 200 | 6.82 | 9.84 | 1.70 |
| 1/4 | 1.76 | 2.48 | 50 | 3.95 | 6.96 | 2.36 |
| 1/4 | 1.76 | 2.48 | 200 | 4.82 | 6.96 | 1.20 |

Assumptions:

- The noise between two scorings of the same weights is the within-item part of the binomial variance. Its share
  is not public for the Mini. The three Eval Lite evaluations of one SFT policy in logbook 142 give about one half
  at temperature 0.7.
- Pass rates are Mochi SFT step 400407's where a public run exists and Snowball's from logbook 128 elsewhere; the
  script lists them. With 0.5 everywhere the binomial SD is 3.78 instead of 3.51.
- The highest score is treated as the maximum of K normal draws, and the slope as least squares over equally
  spaced receipts with independent noise.
- Drift in judges or task machines, and a real change in the policy, are outside these numbers.
