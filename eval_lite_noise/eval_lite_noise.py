# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute the Eval Lite noise figures from logbook 142's published panel files.

Usage: python eval_lite_noise.py EVIDENCE_AGE_DIR
where EVIDENCE_AGE_DIR is logbooks/142-mochi-refill/evidence/age of marin-community/marin-logbooks.
"""

import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

ARMS = ("age 8", "age 16", "age 8, centered")
STEPS = ("0", "16", "32")
# 95% interval width to standard error, and the factor for 80% power at a two-sided 5% level.
INTERVAL_TO_SE = 2 * 1.96
DETECTABLE = 1.96 + 0.84
# A family counts as near its ceiling when its step-0 pass rate is above this.
NEAR_CEILING = 0.9


def family_mean(families: dict) -> float:
    return mean(family["mean"] for family in families.values())


def standard_error(interval: list[float]) -> float:
    return (interval[1] - interval[0]) / INTERVAL_TO_SE


def sign_test(first: int, second: int) -> float:
    n = first + second
    tail = sum(math.comb(n, k) for k in range(min(first, second) + 1))
    return min(1.0, 2 * tail / 2**n)


def main(evidence: Path) -> None:
    panel = json.loads((evidence / "three-panel.json").read_text())
    calls = json.loads((evidence / "three-calls.json").read_text())

    start = [family_mean(arm["score_points"]["0"]["families"]) for arm in panel["arms"]]
    # The panel's level at equal tokens: its own weights over the three evaluations of each arm.
    level = [
        sum(
            weight * family_mean(arm["score_points"][step]["families"])
            for weight, step in zip(arm["interpolation"][1], STEPS, strict=True)
        )
        for arm in panel["arms"]
    ]
    pooled = mean(start)
    print(f"step-0 scores {[round(score, 2) for score in start]}, mean {pooled:.2f}, SD {stdev(start):.2f}")
    print("arm | step 0 | level at equal tokens | gain from own step 0 | gain from pooled step 0")
    for name, own, final in zip(ARMS, start, level, strict=True):
        print(f"{name} | {own:.2f} | {final:.2f} | {final - own:+.2f} | {final - pooled:+.2f}")

    families = panel["arms"][0]["score_points"]["0"]["families"]
    weight = 1 / len(families)
    variance = headroom = ceiling_headroom = 0.0
    for name, family in families.items():
        rate = mean(arm["score_points"]["0"]["families"][name]["mean"] for arm in panel["arms"]) / 100
        variance += weight**2 * rate * (1 - rate) / family["total"]
        headroom += 100 * weight * (1 - rate)
        if rate > NEAR_CEILING:
            ceiling_headroom += 100 * weight * (1 - rate)
            print(f"{name}: {100 * rate:.1f}% at step 0 on {family['total']} tasks")
    print(f"binomial SD of one evaluation at the pooled step-0 family rates: {100 * math.sqrt(variance):.2f}")
    print(f"headroom {headroom:.2f} points, of which {ceiling_headroom:.2f} in families above {NEAR_CEILING:.0%}")

    for pair, row in calls["pairs"].items():
        counts = row["counts"]
        first, second = counts["higher_in_first"], counts["higher_in_second"]
        p_value = sign_test(first, second)
        print(f"step 0, {pair}: {first} against {second}, {counts['tie']} ties, sign test p = {p_value:.3f}")

    for key, label in (("high_minus_low", "age 16 - age 8"), ("centered_minus_plain_low", "centered - plain, age 8")):
        gain = panel[key]["final_equal_tokens"]
        gap = panel[f"score_gap_{key}"]["final_equal_tokens"]
        se_gain, se_level = standard_error(gain["ci95"]), standard_error(gap["ci95"])
        detectable = {answers: DETECTABLE * se_level / math.sqrt(answers) for answers in (1, 8, 16)}
        print(
            f"{label}: gain {gain['mean']:+.2f} (SE {se_gain:.2f}), level {gap['mean']:+.2f} (SE {se_level:.2f}); "
            + ", ".join(f"detectable at {answers} per task {value:.1f}" for answers, value in detectable.items())
        )

    seconds = [arm["timers"]["0"]["startup/eval_before_train"] for arm in panel["arms"]]
    print(f"step-0 evaluation seconds {[round(value, 1) for value in seconds]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
