# Eval Lite noise in the age comparison of logbook 142

`eval_lite_noise.py` recomputes, from the published panel files of
[logbook 142](https://github.com/marin-community/marin-logbooks/tree/codex/142-mochi-refill/logbooks/142-mochi-refill)
(`evidence/age/three-panel.json` and `three-calls.json`, read at `6f18bc18`):

- the three step-0 Eval Lite scores of the same SFT weights, their mean and standard deviation, and the binomial
  standard deviation of one evaluation at the pooled step-0 family pass rates;
- each arm's level at equal tokens with the panel's own interpolation weights, its gain from its own step 0 and its
  gain from the pooled step 0;
- how the step-0 pairs split the tasks they disagree on, with a two-sided sign test;
- the standard errors of the gain and level contrasts from the panel's 95% intervals (width / 3.92), and the
  difference detectable at 80% power and a two-sided 5% level (2.8 x SE) at 1, 8 and 16 answers per task, assuming
  the variance of the level contrast is the within-task draw;
- the headroom of the equal-family score and the share of it in families above 90% at step 0;
- the wall time of the three step-0 evaluations.

```bash
git clone --branch codex/142-mochi-refill https://github.com/marin-community/marin-logbooks
python eval_lite_noise/eval_lite_noise.py marin-logbooks/logbooks/142-mochi-refill/evidence/age
```

Output at `6f18bc18`:

```text
step-0 scores [69.67, 77.78, 73.3], mean 73.58, SD 4.07
arm | step 0 | level at equal tokens | gain from own step 0 | gain from pooled step 0
age 8 | 69.67 | 75.66 | +6.00 | +2.08
age 16 | 77.78 | 77.97 | +0.18 | +4.39
age 8, centered | 73.30 | 79.02 | +5.72 | +5.44
competitive_coding: 94.4% at step 0 on 18 tasks
scientific_reasoning: 94.3% at step 0 on 35 tasks
binomial SD of one evaluation at the pooled step-0 family rates: 4.14
headroom 26.42 points, of which 2.25 in families above 90%
step 0, plain16_vs_center8: 8 against 4, 88 ties, sign test p = 0.388
step 0, plain8_vs_center8: 5 against 8, 87 ties, sign test p = 0.581
step 0, plain8_vs_plain16: 3 against 10, 87 ties, sign test p = 0.092
age 16 - age 8: gain -5.82 (SE 5.52), level +2.30 (SE 3.42); detectable at 1 per task 9.6, detectable at 8 per task 3.4, detectable at 16 per task 2.4
centered - plain, age 8: gain -0.28 (SE 5.85), level +3.36 (SE 4.54); detectable at 1 per task 12.7, detectable at 8 per task 4.5, detectable at 16 per task 3.2
step-0 evaluation seconds [355.9, 357.0, 348.5]
```
