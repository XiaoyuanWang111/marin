# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Chance that checkpoint-scores/best.json has stopped updating after K scored checkpoints.

Model: every trial of every receipt is missing independently with probability q (an excused outage), and a receipt
counts only if each benchmark keeps at least 80% of its trials. best.json stops once some benchmark has no trial
that every receipt graded.

    python best_json_stop_probability.py
"""

from math import ceil, comb, prod

# Trials per benchmark in the checkpoint Mini: ten chat evaluations and ds-1000 with 12, tb2 and ot-tblite with
# 5 rows x 3 trials, swebench-multilingual and swebench-science with 8, swebench-pro-hard with 6.
TRIALS = (12,) * 11 + (15, 15, 8, 8, 6)
MIN_TRIAL_COVERAGE = 0.8
OUTAGE_RATES = (0.005, 0.01, 0.02, 0.05)
CHECKPOINTS = (20, 50, 100, 200)


def eligible_weight(trials: int, outage_rate: float, fixed_present: int) -> float:
    """Probability mass of eligible receipts in which `fixed_present` given trials are all graded."""
    allowed = trials - ceil(MIN_TRIAL_COVERAGE * trials)
    free = trials - fixed_present
    return sum(
        comb(free, missing) * outage_rate**missing * (1 - outage_rate) ** (trials - missing)
        for missing in range(min(allowed, free) + 1)
    )


def no_shared_trial(trials: int, outage_rate: float, checkpoints: int) -> float:
    """Probability that no trial of one benchmark is graded in all `checkpoints` eligible receipts."""
    total = eligible_weight(trials, outage_rate, 0)
    return sum(
        (-1) ** fixed * comb(trials, fixed) * (eligible_weight(trials, outage_rate, fixed) / total) ** checkpoints
        for fixed in range(trials + 1)
    )


def stopped(outage_rate: float, checkpoints: int) -> float:
    return 1 - prod(1 - no_shared_trial(trials, outage_rate, checkpoints) for trials in TRIALS)


def main() -> None:
    print("q per trial | " + " | ".join(f"K = {k}" for k in CHECKPOINTS) + " | median K at the stop")
    for rate in OUTAGE_RATES:
        median = next(k for k in range(1, 5000) if stopped(rate, k) >= 0.5)
        cells = " | ".join(f"{stopped(rate, k):.4f}" for k in CHECKPOINTS)
        print(f"{rate:.1%} | {cells} | {median}")


if __name__ == "__main__":
    main()
