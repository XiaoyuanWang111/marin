# Run record: `predictability_report.py` on the public loop-judge rollouts

The CSV files and `REPORT.md` in this folder are the unedited output of this run.

## Command

Run from a folder outside the data, with a new, empty download folder (`CACHE_DIR`) and a new, empty Hugging Face
home (`HF_HOME`), so nothing came from an earlier download; no Hub token was set (anonymous download):

```bash
env -u HF_TOKEN HF_HOME=NEW_EMPTY_DIR HF_HUB_DISABLE_TELEMETRY=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 nice -n 5 \
  python -I -B predictability_report.py \
    --hf-dataset open-athena/mochi-rl-105-loop-judge-rollouts-redacted \
    --revision 2a7d690c8284d96e26424026a074e5279154951b \
    --cache CACHE_DIR --out REPORT_PUBLIC_105
```

Default settings: 2,000 resamples, seed 0. Pinned to one processor.

## Time and memory

| Item | Value |
|---|---|
| Start (`date -u`) | 2026-12-25T08:54:49Z |
| End (`date -u`) | 2026-12-25T08:55:41Z |
| Wall time | 51.8 s |
| Download and sha256 check of the 42 tables | 08:54:50 (first Hub request) to 08:55:27 UTC (last file checked; log), about 37 s |
| Reading the 42 tables (1,532,280 rows) | to 08:55:38 UTC, about 11 s |
| Tables, 2,000 resamples, report | to 08:55:41 UTC, about 3 s |
| Peak resident memory of the run | 1,784 MiB (`ru_maxrss` of the child process) |

Software: Python 3.13.18, numpy 2.5.5, pandas 3.1.2, pyarrow 27.0.0, huggingface_hub 2.8.0 (with hf_xet 1.8.2).

## Input check

The script listed the revision's files on the Hub, downloaded the 42 `*/rollout_attempts/*.parquet` tables
(1,191,701,739 bytes) and checked each file's size and sha256 against the Hub's LFS record before reading it.
`inputs.csv` lists them. All 42 sizes and sha256 values also equal those of the file list saved earlier,
`../../../shared/census/hf_file_list_2a7d690c.json` (checked after the run).

## Repeat runs

The same command ran twice before this one from other new, empty folders (08:46:54 to 08:47:45 UTC, 50.6 s,
1,816 MiB; 08:52:50 to 08:53:41 UTC, 50.4 s, 1,795 MiB), with the script differing only in its logging setup and
in one sentence of the report text. All nine CSV files of the three runs are byte-identical; `REPORT.md` differs
only in that sentence. A run with `--attempts` on an earlier download of the same files, laid out in the same
folder structure, also gave byte-identical `counts.csv`, `class_shares.csv`, `curve.csv` and `inputs.csv` (with
`--quick`, so its interval tables differ by design).
