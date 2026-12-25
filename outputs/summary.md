# Polaris and UltraData-RL Math keys on shared problems (written by compare_keys.py)

## Shared rows

- Pairs of a Polaris row and an UltraData-RL Math row with the same problem: 6,988
- Polaris rows with at least one match: 6,565
- Of these, rows whose Polaris key `math_answer_task` rejects: 9 (source rows [2414, 3593, 12455, 19288, 20589, 23960, 24796, 25199, 27380])
- Rows graded: 6,556
- Forward grading status of the pairs: {'graded': 6979, 'rejected:invalid_reference': 9}

## Agreement

- Rows where UltraData-RL's key, as the reply, scores 1 against Polaris's key for at least one match: 6,085
- Rows that disagree: 471 of 6,556 (7.2%)
- Rows where Polaris's key, as the reply, scores 1 against none of the UltraData-RL keys (reverse direction): 471
- Rows that disagree in both directions: 471

## Public lists, on the disagreeing rows

- In main's `POLARIS_DROPS` (`big_mochi_polaris_drops.py` at e1110e2393): 1 (source rows [29621])
- In the drops of #13543 (84e211abd3): 17 (source rows [1743, 1794, 3408, 5263, 17062, 18219, 19236, 20142, 20180, 20378, 22718, 27229, 28306, 29621, 30469, 32107, 33909])
- In the exclusion sets of #12979's converter (92557840b2): 2 (source rows [4342, 9819])
- In #13543's drops and not in main's: 16
- On at least one list checked: 19; on none: 452

## The 30 sampled rows

- `random.Random(1225).sample(rows, 30)` over the 471 disagreeing source rows, sorted, gives the rows of `sample_30.csv`, and its keys equal the computed keys.
- Verdicts: {'polaris_wrong': 22, 'statement_defective': 7, 'ultradata_wrong': 1}
- Polaris keys that answer another version of the problem than its text: 4 (source rows [16590, 20195, 24380, 27453])

## Mochi's public rollouts

- Graded Polaris train attempts in the 42 shards: 22,983; on graded shared rows: 2,789
- Shared rows seen in the runs: 179. Mean pass rate where the keys agree: 0.910 (167 rows); where they disagree: 0.068 (12 rows)
- Disagreeing rows seen: 12; never solved: 8; most common answer scores 1 against UltraData-RL's key: 12
- Disagreeing rows with rewarded attempts: 4, 12 rewarded attempts in all

| Source row | Polaris key | UltraData-RL key | Attempts | Solved | Most common answer (count) | Scores 1 against UltraData-RL's key | Key recorded in the runs | Rewarded answers |
|---:|---|---|---:|---:|---|---|---|---|
| 1160 | `2 + \frac{2 \sqrt{6}}{3}` | `4+\frac{2\sqrt{6}}{3}` | 4 | 0 | `4 + \frac{2\sqrt{6}}{3}` (3) | True | `2 + \frac{2 \sqrt{6}}{3}` |  |
| 2726 | `504` | `\frac{1048}{3}` | 18 | 6 | `\frac{1048}{3}` (8) | True | `504` | `504` |
| 4342 | `606` | `303` | 8 | 0 | `303` (8) | True | `606` |  |
| 9332 | `(0, 1)` | `(-2,23);(0,1)` | 8 | 0 | `(-2, 23); (0, 1)` (7) | True | `(0, 1)` |  |
| 9819 | `10` | `9` | 16 | 0 | `9` (16) | True | `10` |  |
| 10162 | `25` | `20` | 6 | 1 | `20` (5) | True | `25` | `25` |
| 18626 | `233` | `227` | 16 | 0 | `227` (16) | True | `233` |  |
| 18846 | `-3` | `-3,\frac{3}{2}` | 16 | 0 | `-3 \text{ and } \frac{3}{2}` (8) | True | `-3` |  |
| 21054 | `\frac{4}{3}` | `\pm\frac{4}{3}` | 16 | 2 | `\pm \frac{4}{3}` (14) | True | `\frac{4}{3}` | `\frac{4}{3}` |
| 24652 | `5/4` | `\dfrac{4}{5}` | 15 | 0 | `\frac{4}{5}` (12) | True | `5/4` |  |
| 28800 | `57600` | `50625` | 16 | 3 | `50625` (13) | True | `57600` | `57600` |
| 50743 | `2000` | `1000\sqrt{5}` | 3 | 0 | `1000\sqrt{5}` (3) | True | `2000` |  |
