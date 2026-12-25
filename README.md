# Polaris and UltraData-RL Math keys on the problems they share

`compare_keys.py` compares the answer keys of Polaris-53K with those of UltraData-RL-2609's Math split on the
problems the two sources share, with the graders of the Marin checkout it runs in, and writes
`outputs/disagreements.csv` and `outputs/summary.md`. `sample_checks.py` holds the script checks behind the verdicts
on 30 rows drawn at random from the disagreements (`outputs/sample_30.csv`), and behind the readings of the four
disagreeing rows whose attempts in the public rollouts were rewarded for Polaris's key (rows 2726, 10162, 21054 and
28800).

## What it measures

UltraData-RL's [card](https://huggingface.co/datasets/openbmb/UltraData-RL-2609/blob/e6ecfa733708a4c54b5a98c3ca0fd16fc6923790/README.md)
(sha256 `c9e13e938e28adeb3e5529f5c78b2f81d060044eb6d645964dc2dcdae910e556`) says its Math answers "are re-solved by
several independent models and relabeled by consensus", and its Math sources include DeepScaleR, from which Polaris
is also filtered. Where the two sources hold the same problem, UltraData-RL's key is therefore a second label, made
independently of Polaris's.

- **Shared rows.** A Polaris row is shared when its `problem` equals the `query` of an UltraData-RL Math row once the
  query's fixed answer instruction (`"\nPlease reason step by step, and put your final answer within \boxed{}."`,
  present on every row) is removed, with whitespace collapsed on both sides. Nothing else is normalized.
- **Grading.** Each key is graded as the reply `\boxed{key}` against the other key as reference: a task built with
  the checkout's `math_answer_task` (`BOXED_ANSWER_FORMAT`, the reference as the answer), graded with `grade_task`.
  The forward direction grades UltraData-RL's key against Polaris's; the reverse direction swaps them. A Polaris row
  whose key `math_answer_task` rejects is counted apart.
- **Agreement.** A Polaris row agrees when UltraData-RL's key scores 1 against Polaris's key for at least one of the
  row's UltraData-RL matches. Every other graded row disagrees and goes to `outputs/disagreements.csv`.
- **Public lists.** For each disagreeing row, whether main's reviewed Polaris drops, the drops of the closed pull
  request #13543, or the exclusion sets of the converter in pull request #12979 hold it. The drop modules are read
  with Python's `ast` module, not imported: an entry is a `PolarisDrop(...)` or `ReviewedDrop(...)` call whose second
  argument is `"polaris-data-53K.jsonl:N"`, and the script checks that each entry's task id is the contracts-v7 id it
  computes for row N. #12979's sets are `WRONG_REFERENCE_ROWS` and `MULTIPART_PROMPT_ROWS`.
- **Run evidence.** Mochi's public rollouts record every attempt with its task id, phase, outcome and grades. A graded
  Polaris train attempt is a row whose `task_id` starts with `polaris-53k-`, whose `phase` is `train` and whose
  `outcome.status` is `graded`, and that has a `task_grading` grade with status `graded`; its score, extracted answer
  and recorded key come from the last such grade. Attempts are mapped to source rows by task id, computed for both
  importer revisions the runs used (`2026.12.02.1` and `2026.12.04.1`), so no prompt matching is needed. For each
  shared row seen in the runs the script counts attempts and solves (score 1), and finds the most common extracted
  answer, graded against UltraData-RL's key the same way as the keys.

The task id of a source row is the one taskcompendium's `row_task_id` gives it: `polaris-53k-` plus
`canonical_sha256` of its `Source` (dataset `POLARIS-Project/Polaris-Dataset-53K`, revision
`296f8e34132e63f4a1d70e0dcc8bddebb43f03e4`, row `polaris-data-53K.jsonl:N` with N the 0-based line number, and the
importer revision). `v7_task_id` uses importer revision `2026.12.04.1`, the contracts-v7 release's, whose ids the
drop lists use.

## The 30 sampled rows

The sample is `random.Random(1225).sample(rows, 30)`, where `rows` is the sorted list of the 471 disagreeing source
rows; `compare_keys.py` draws it again and stops unless it equals the rows of `outputs/sample_30.csv` and their keys
equal the computed keys. Each of the 30 problems was solved with neither key in view. Each answer was then checked by
a script (`sample_checks.py`: brute force, exact enumeration, simulation or sympy), and only then compared with both
keys. Each row has one verdict:

| `verdict` | Meaning | Rows |
|---|---|---:|
| `polaris_wrong` | The text as stated has one answer, UltraData-RL's key, and Polaris's key differs from it | 22 |
| `statement_defective` | The statement admits two readings, has a false premise, contradicts itself or needs a missing figure, and each key answers one reading | 7 |
| `ultradata_wrong` | The text as stated has one answer, Polaris's key, and UltraData-RL's key differs from it | 1 |

No verdict is "both keys acceptable": none of the 30 differences is an equivalent form that the grader misses.
`polaris_key_other_version` is `True` for the four Polaris keys that answer another version of the problem than its
text (rows 16590, 20195, 24380 and 27453). Each verdict is one reading of the problem; `note` gives the reason, and
the function named after the row in `sample_checks.py` computes the answers it relies on. Where a statement has two
readings, the function computes both and returns them separated by `; `.

## Revision and environment

- Marin `main` at `e1110e2393a78599ffe205385ac3ddbd198328c6`. Every file in `outputs/` comes from that revision.
- Python 3.12 and the versions pinned in that revision's `uv.lock`, among them pyarrow 23.0.1, sympy 1.13.3, numpy
  2.3.5, mpmath 1.3.0, math-verify 0.9.0 and latex2sympy2-extended 1.11.0 at the commit the lock pins. A default
  `uv sync` installs every package the two scripts import.
- The outputs were produced from the root of a clean worktree at that revision, in an environment synced from its
  `uv.lock`, with `python -I`.

## Inputs

`compare_keys.py` checks each input's sha256 against the constants at its top and refuses any other file.

| Argument | File | URL or source | Bytes | sha256 |
|---|---|---|---:|---|
| `--polaris` | `polaris-data-53K.jsonl` | `https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K/resolve/296f8e34132e63f4a1d70e0dcc8bddebb43f03e4/polaris-data-53K.jsonl` | 28,033,677 | `116d5a2b54fab25dc0fc1850ada2c8c8c4f2f1611a7f8835f86a1ccc46337fbf` |
| `--ultradata`, in this order | `Math_part-1-of-4.jsonl` | `https://huggingface.co/datasets/openbmb/UltraData-RL-2609/resolve/e6ecfa733708a4c54b5a98c3ca0fd16fc6923790/data/Math/Math_part-1-of-4.jsonl` | 4,803,619 | `7253d74d827b0c357fef12646a4c247b6894e95adafd56cdae67b713d4220150` |
| | `Math_part-2-of-4.jsonl` | same folder | 4,182,093 | `33a2aaca39443504dff81e234421308ebbb3135627a1dfa5501e3487f4b69f7f` |
| | `Math_part-3-of-4.jsonl` | same folder | 4,387,044 | `778ecc93e229f2a1c3197561c977e87f86afe630383bf1b3779adf05c07e5d70` |
| | `Math_part-4-of-4.jsonl` | same folder | 1,233,160 | `1838dd71bf537ff8a5d0ed87aa11b43d4ef07220a21b5a759a0d74b57f0e289e` |
| none: read from the checkout | `experiments/post_training/task_curation/scripts/big_mochi_polaris_drops.py` | the checkout at `e1110e2393` | 6,803 | `cd6f4dff19789f360bf89aebf2e86ece6f02c7135613844f5179961870466604` |
| `--drops-13543` (optional) | the same path at `84e211abd3`, the head of #13543 | `git show`, below | 48,467 | `01d82597504ebab6a3d76fa294eecce06f9c61e9984e601f70f19b78a76e1ee6` |
| `--converter-12979` (optional) | `experiments/post_training/task_curation/datasets/polaris/tasks.py` at `92557840b2`, from #12979 | `git show`, below | 12,641 | `184fcaba6253343a56e32e10f4d3defa058791ee4a8e1b85b39a0cf062f9335c` |
| `--attempts` (optional) | the 42 `rollout_attempts/*.parquet` shards of `open-athena/mochi-rl-105-loop-judge-rollouts-redacted` | revision `2a7d690c8284d96e26424026a074e5279154951b` | 1,191,701,739 in all | each below |

The folder given to `--attempts` must hold exactly the 42 shards (any file layout, any names) and no other parquet
file; the script identifies each shard by its sha256 and reads them in the order of their Hub paths.

<details>
<summary>The 42 attempt shards: Hub path, bytes and sha256</summary>

| Hub path | Bytes | sha256 |
|---|---:|---|
| `mochi-combined-105-115-control-11950f1e28-in-ed211320/2026.12.09.4/rollout_attempts/shard-0000.parquet` | 69,080,757 | `8d007b9a3b79bf90781d2b2b2833d19b80f7214accf3699ff4add0a3e288c8d0` |
| `mochi-combined-105-115-control-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0000.parquet` | 73,759,095 | `b12d7bc197085bf595b2fcbc94a505abc7525bdf761b9589042d01bdc716182d` |
| `mochi-combined-105-115-control-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0001.parquet` | 73,821,722 | `7da526246abe382e36d08529fca92aa2e66ed1145fd106e95001c4267436e83e` |
| `mochi-combined-105-115-control-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0002.parquet` | 73,612,127 | `a57c9dd8c8f45b3fefa04f5549f2d9328a2bb9db0cdd2da079993a47dc572c91` |
| `mochi-combined-105-115-control-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0003.parquet` | 73,741,234 | `9ff3210e3cf55c9d3747e530c6e51123de9dfde311f9acc3598edce7c0c7cac1` |
| `mochi-combined-105-115-control-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0004.parquet` | 12,650,844 | `5210ab5377f8f7e2657c8384ed6b11334c307e5039c91fee8f5ffdc9e1a603f6` |
| `mochi-combined-105-115-control-727726a3c2-in-7a524bcb/2026.11.25/rollout_attempts/shard-0000.parquet` | 72,300,136 | `9b8c19696be98caba111775dd84c08f187f9cfd89b6fb9dc70d59961e1b05b31` |
| `mochi-combined-105-115-control-727726a3c2-in-7a524bcb/2026.11.25/rollout_attempts/shard-0001.parquet` | 14,044,336 | `4a8bc641dcc166f25789f5137f23b7d7157da2dd3b64ff2abe4d8f8ddb58905f` |
| `mochi-combined-105-115-control-83bab529fd-in-2369bb88/2026.11.25/rollout_attempts/shard-0000.parquet` | 2,707,448 | `d9f3dc5a726d5d186e2c12277e8445bd15da54944b3746d9f425f6d999453cde` |
| `mochi-combined-105-115-treatment-11950f1e28-in-ed211320/2026.12.09.4/rollout_attempts/shard-0000.parquet` | 31,045 | `838a68ec7cf37810d89e6c0a993ac2cde1df0a0babb40b07f662ed3a0f67af6b` |
| `mochi-combined-105-115-treatment-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0000.parquet` | 74,539,771 | `63a59735a1797c04c06ac87657ef5428483b06816a8bde9247aad3e91b099a44` |
| `mochi-combined-105-115-treatment-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0001.parquet` | 73,882,107 | `77e9bed90aa3b502ed69f4d0c4351a8562f1f14c06ed28f58b557d0d4cece507` |
| `mochi-combined-105-115-treatment-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0002.parquet` | 73,416,038 | `65bc99de900e24ceb53d9d7a62bfdce36b1eec2dc02855d688f0e4c944c2e299` |
| `mochi-combined-105-115-treatment-2dc74edf23-in-ed211320/2026.12.09.4/rollout_attempts/shard-0003.parquet` | 31,986,079 | `b8a49dfed136bae26650f90aac977147b86c7918816cdb0b3bd1c1d7fe07bbc9` |
| `mochi-combined-105-115-treatment-727726a3c2-in-ac22e985/2026.11.25/rollout_attempts/shard-0000.parquet` | 72,589,242 | `1c7deb13f4fe7108f47c59cf581425398f95439402e37bd826836f7c1ef89af9` |
| `mochi-combined-105-115-treatment-727726a3c2-in-ac22e985/2026.11.25/rollout_attempts/shard-0001.parquet` | 13,300,391 | `ac1397b2f55356d43f512f2121258e25cc43696d48baee94615d1b8e669e9802` |
| `mochi-combined-105-115-treatment-83bab529fd-in-e45ee758/2026.11.25/rollout_attempts/shard-0000.parquet` | 2,625,399 | `44a32723f9cee51577f0565a27753b7fcfe6378b9c03100c2277f31811ac6a04` |
| `mochi-combined-105-115-treatment-e653e81786-in-9d2f0fa5/2026.12.11.3/rollout_attempts/shard-0000.parquet` | 6,536,481 | `c06c6801f3f42be8e3ea798de1981ec18bc02ca90d276e0b8795758fcfc9748a` |
| `mochi-loop-judge-control-3fd5cf3c23-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 2,694,126 | `6ee3f1f3d0ae8e64725097eee676e49e8a085312fbfeeff543f39d33221014a5` |
| `mochi-loop-judge-control-48dc8573c3-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 81,918 | `0aa7409cc1c9499a003d87e551ebe88787714be8be7c2e9450388730ccc91f79` |
| `mochi-loop-judge-control-656b0b52c7-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 3,767,627 | `daaa0a98eeb7fbd1b6a712e60f2c94c8579a5342f19e21fb12f86d0db1b93f6e` |
| `mochi-loop-judge-control-71cc237625-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 2,108,812 | `0e00f0cde82bf80520f5d361c43ff81eaa0545cafe3d74a4b481b05458fc4949` |
| `mochi-loop-judge-control-805ebafc4e-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 32,572,173 | `50844a919ff563f7435620f2b6c24808e77e9ff427d7efe1d38869558f98d1c2` |
| `mochi-loop-judge-control-a130deb5c6-in-4225cbff/2026.11.25/rollout_attempts/shard-0000.parquet` | 26,744,577 | `66e81c928c5c1cd40a521f7d3eddb2de29dcac72fee0b61d121f4e54399f1359` |
| `mochi-loop-judge-control-a7c6509b9a-in-f0e2e612/2026.11.25/rollout_attempts/shard-0000.parquet` | 103,154,337 | `27ec9d77f351a43fc4f228b6e69fda6e9495cf170011d7c1963d239c6bcff5ea` |
| `mochi-loop-judge-control-a80ee8779f-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 1,814,787 | `7cfd87535c8bfce97704f69eff3a0db623d3bfb61b6bf523c524aa2bf302cf74` |
| `mochi-loop-judge-control-b17a77d436-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 3,814,050 | `d58f9de6c42003a22e7b5bf185d0cc92e7320fc53ff4067c377b8cad57f6c40c` |
| `mochi-loop-judge-control-b7a207393b-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 1,912,981 | `0eb2c2a8d82e89b0d83fabcd04cbfd06fb1b82565275e77fc81b770118f25555` |
| `mochi-loop-judge-control-b8b7b2190b-in-8a40ab89/2026.11.25/rollout_attempts/shard-0000.parquet` | 10,801,287 | `1f2f183b1cc77412d729275c1740ad756f06f65b6ae6f43792b018e354792c2f` |
| `mochi-loop-judge-control-c3a8497cee-in-4225cbff/2026.11.25/rollout_attempts/shard-0000.parquet` | 11,198,973 | `79e33199b06da8bff1cb6f6c6f654980c84144307c211771672a7b2ce3561ddb` |
| `mochi-loop-judge-treatment-3fd5cf3c23-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 2,664,136 | `6d1e2a036b92e4ae76066cc76972b6e1ecf0e4d473be5e95c7400591b27c1c0a` |
| `mochi-loop-judge-treatment-48dc8573c3-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 73,043 | `2ef35a13467dc8dd3964cd5b47930ede2ff2156927f737312d7b5ce3d9abb5fa` |
| `mochi-loop-judge-treatment-656b0b52c7-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 3,676,947 | `196cbf81ee4287fcd90f96418bd71bc29a206bf55ea18a8d00853c5ebdec36bb` |
| `mochi-loop-judge-treatment-6db8a250d3-in-f0e2e612/2026.11.25/rollout_attempts/shard-0000.parquet` | 53,690,183 | `ca0521cb1d1c4aefdd9c05063fd21130a032de424e82f86468939b74fe818a59` |
| `mochi-loop-judge-treatment-805ebafc4e-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 32,104,444 | `ced2ac90acb3bd8739f5623cd5c0e2793a2eaa94e0c5e0a0bf95a64adb6ada01` |
| `mochi-loop-judge-treatment-a130deb5c6-in-4225cbff/2026.11.25/rollout_attempts/shard-0000.parquet` | 26,698,827 | `d0e1889c69ca2688e80532e9afed3a8f7f98e5be642c1e53defd5bf0b2498260` |
| `mochi-loop-judge-treatment-a7c6509b9a-in-f0e2e612/2026.11.25/rollout_attempts/shard-0000.parquet` | 29,487,535 | `31b3950a23b0a75bce509fd2ba89219d4869ce7249354737b57b94b4be6ddb9a` |
| `mochi-loop-judge-treatment-a80ee8779f-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 388,257 | `e52030417c287375a6b2f7a4112405a657dbeafbac467e0ac1cdbec03e34d7ac` |
| `mochi-loop-judge-treatment-b7a207393b-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 1,965,939 | `5079dc8aec542c3c46cbfbf0d4127a6a2797a4fc5d9420b97d60bae02ce14173` |
| `mochi-loop-judge-treatment-b8b7b2190b-in-8a40ab89/2026.11.25/rollout_attempts/shard-0000.parquet` | 10,966,352 | `cd5c48daec2a1f8285e03c7af7e8d40c977cc66ced5a1decb958d58438c95975` |
| `mochi-loop-judge-treatment-b9cbdc6034-in-a45fbd4e/2026.11.25/rollout_attempts/shard-0000.parquet` | 4,153,437 | `b04067c708b083f6c27c382da4592ec6d23b48f2b11ef406707eea2f79a54168` |
| `mochi-loop-judge-treatment-c3a8497cee-in-4225cbff/2026.11.25/rollout_attempts/shard-0000.parquet` | 10,542,739 | `e25b5b80cfd81c4267385862a026077572c28a10f895141428fae8c977204426` |

</details>

## Commands

From the root of a Marin checkout at `e1110e2393`, after `uv sync`, with `G` set to the folder holding this README:

```bash
mkdir -p data
curl -sSL -o data/polaris-data-53K.jsonl \
  https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K/resolve/296f8e34132e63f4a1d70e0dcc8bddebb43f03e4/polaris-data-53K.jsonl
for i in 1 2 3 4; do
  curl -sSL -o data/Math_part-$i-of-4.jsonl \
    https://huggingface.co/datasets/openbmb/UltraData-RL-2609/resolve/e6ecfa733708a4c54b5a98c3ca0fd16fc6923790/data/Math/Math_part-$i-of-4.jsonl
done
git fetch https://github.com/marin-community/marin.git pull/13543/head pull/12979/head
git show 84e211abd3:experiments/post_training/task_curation/scripts/big_mochi_polaris_drops.py > data/drops_13543.py
git show 92557840b2:experiments/post_training/task_curation/datasets/polaris/tasks.py > data/polaris_tasks_12979.py
uv run --no-sync hf download open-athena/mochi-rl-105-loop-judge-rollouts-redacted --repo-type dataset \
  --revision 2a7d690c8284d96e26424026a074e5279154951b --include "*/rollout_attempts/*.parquet" --local-dir data/attempts

uv run --no-sync python $G/compare_keys.py --polaris data/polaris-data-53K.jsonl \
  --ultradata data/Math_part-{1,2,3,4}-of-4.jsonl \
  --drops-13543 data/drops_13543.py --converter-12979 data/polaris_tasks_12979.py \
  --attempts data/attempts --out outputs
uv run --no-sync python $G/sample_checks.py
```

`--drops-13543`, `--converter-12979` and `--attempts` are optional; without them the script leaves out their columns
and says so in `summary.md`. Grading runs in a pool of `--workers` processes (default 2).

Times of the run that wrote `outputs/`, on a shared 4-core machine at lowered priority: 33 s wall and 59 s CPU with
every input, of which hashing and reading the 1.2 GB of attempt shards is about 20 s; 11 s wall and 20 s CPU without
`--attempts`. `sample_checks.py` takes under 2 s. Neither run printed a math-verify timeout. math-verify bounds its
calls with a wall-clock alarm, so a much slower or busier machine could still grade a few slow expressions
differently.

## Outputs

`outputs/summary.md` has every count: pairs and shared rows, the rows whose Polaris key is rejected, agreement in
each direction, the public lists, the sample's verdicts, and the run evidence with a table of the disagreeing rows
seen in the runs.

`outputs/disagreements.csv` has one row per disagreeing Polaris row, sorted by source row:

| Column | Meaning |
|---|---|
| `source_row` | 0-based line number in `polaris-data-53K.jsonl` |
| `v7_task_id` | the contracts-v7 task id of the row |
| `shipped_difficulty` | Polaris's `difficulty` field, `k/8` |
| `polaris_key` | Polaris's `answer` |
| `ultradata_keys`, `ultradata_uuids` | the distinct `ground_truth` values (joined by ` \|\| `) and every `uuid` (joined by a space) of the matching UltraData-RL rows |
| `in_main_drops`, `in_13543_drops`, `in_12979_sets` | whether the public list holds the row (the last two only with their inputs) |
| `run_attempts`, `run_solved` | graded Polaris train attempts on the row, and those with score 1 (empty when the row is not in the runs) |
| `run_modal_answer`, `run_modal_count` | the most common extracted answer and its count; an attempt with no extracted answer counts as `None`, and a tie goes to the answer seen first |
| `run_modal_equals_ultradata` | whether the most common answer, as a boxed reply, scores 1 against an UltraData-RL key |
| `run_keys`, `run_rewarded_answers` | the keys the runs recorded for the row, and the distinct extracted answers of its attempts with score 1 |
| `sample_verdict` | the row's verdict if it is one of the 30 sampled rows |

`outputs/sample_30.csv` has, for each sampled row, `source_row`, `polaris_key`, `ultradata_key`, `verdict`,
`polaris_key_other_version` and `note`.

## Limits

- Every key is compared with math grading, whatever the problem asks for.
- The shared rows are not a random part of Polaris. UltraData-RL removed multiple-choice, true/false, proof,
  multi-part and image-dependent items, and items its starting model always solved, so nothing here measures
  Polaris's other rows.
- Only the 30 sampled rows and the four rollout rows above were checked one by one. The run evidence covers the 12
  disagreeing rows that appear in the public rollouts. The other disagreeing rows are candidates, with the sample's
  verdicts as the measure of how often each key is wrong.
- The public lists are the three above. The base drop list that main's script extends and the drops already applied
  to the contracts-v7 release were not available to check, so some of the rows on none of the three lists may
  already be excluded or corrected.
