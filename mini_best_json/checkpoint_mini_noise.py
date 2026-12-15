# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What the checkpoint Mini's pooled score can resolve on unchanged weights.

The pooled score is the unweighted mean of 16 benchmark means over 184 trials. Its noise between two scorings of
the same weights is the within-item part of the binomial variance; the share is not public, so the output gives it
at 1, 1/2 and 1/4. Three readings of K receipts are compared: the highest score (what best.json reports), the last
receipt minus the first, and the least-squares slope over all receipts.

    python checkpoint_mini_noise.py
"""

from math import erf, exp, pi, sqrt

# (trials, pass rate). Mochi SFT step 400407 where a public run exists: genomeqa and longbench-v2 from the
# temperature 1.0 runs in #13183, ifbench from the mini README, 0.35 for the six agent evaluations from the 32 and
# 36 passes on 98 matched agent slots in #13183. The other chat rates are Snowball's from logbook 128.
BENCHMARKS = {
    "gpqa-diamond": (12, 0.600),
    "supergpqa-2500": (12, 0.267),
    "ifbench": (12, 0.42),
    "longbench-v2": (12, 0.46),
    "genomeqa": (12, 0.50),
    "livecodebench-sample": (12, 0.700),
    "simpleqa-verified": (12, 0.067),
    "facts-grounding-v2": (12, 0.467),
    "multichallenge": (12, 0.133),
    "physics-verified": (12, 0.467),
    "tb2": (15, 0.35),
    "ot-tblite": (15, 0.35),
    "ds-1000": (12, 0.35),
    "swebench-multilingual": (8, 0.35),
    "swebench-pro-hard": (6, 0.35),
    "swebench-science": (8, 0.35),
}
WITHIN_ITEM_SHARES = (1.0, 0.5, 0.25)
CHECKPOINTS = (20, 50, 100, 200)
DETECTABLE = 1.96 + 0.84  # two-sided 5% level, 80% power
GRID = [index / 1000 - 10 for index in range(20001)]


def binomial_sd(rates: list[tuple[int, float]]) -> float:
    """Standard deviation in points of the pooled score when every trial is an independent draw."""
    return 100 * sqrt(sum(rate * (1 - rate) / trials for trials, rate in rates)) / len(rates)


def expected_maximum(count: int) -> float:
    """Expected maximum of `count` standard normal draws."""
    density = [exp(-x * x / 2) / sqrt(2 * pi) for x in GRID]
    below = [(1 + erf(x / sqrt(2))) / 2 for x in GRID]
    return sum(x * count * d * b ** (count - 1) for x, d, b in zip(GRID, density, below, strict=True)) / 1000


def slope_sd(count: int) -> float:
    """Standard deviation of the fitted total change over `count` equally spaced receipts, per unit score noise."""
    positions = [index / (count - 1) for index in range(count)]
    center = sum(positions) / count
    return 1 / sqrt(sum((position - center) ** 2 for position in positions))


def main() -> None:
    public = binomial_sd(list(BENCHMARKS.values()))
    ceiling = binomial_sd([(trials, 0.5) for trials, _ in BENCHMARKS.values()])
    print(f"trials {sum(trials for trials, _ in BENCHMARKS.values())}, benchmarks {len(BENCHMARKS)}")
    print(f"binomial SD of one pooled score: {public:.2f} points at the listed rates, {ceiling:.2f} at 0.5 everywhere")
    for share in WITHIN_ITEM_SHARES:
        noise = public * sqrt(share)
        print(f"\nwithin-item share {share}: one score SD {noise:.2f}, difference of two {noise * sqrt(2):.2f}")
        print("  K | highest minus its expected score | detectable: last minus first | detectable: slope")
        for count in CHECKPOINTS:
            excess = noise * expected_maximum(count)
            pair = DETECTABLE * noise * sqrt(2)
            slope = DETECTABLE * noise * slope_sd(count)
            print(f"  {count:3d} | {excess:5.2f} | {pair:5.2f} | {slope:5.2f}")


if __name__ == "__main__":
    main()
