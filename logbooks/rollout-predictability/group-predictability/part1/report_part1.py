"""Render the prompt-model tables from the CSVs in TABLES_DIR (numbers copied, not retyped).

Usage: python -I report_part1.py TABLES_DIR OUT_MD
"""

import os
import sys

import pandas as pd

FAMS = ["nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym", "polaris-53k", "swe-rebench-v2-1-repaired",
        "nemotron-terminal-pivot", "TaskTrove:DCAgent__exp_rpt_curriculum-easy", "tasktrove-curriculum_easy",
        "TaskTrove (both sets)", "contrastive_solver", "multi_solver", "nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir",
        "goedel-iter1", "goedel-iter2", "pooled, five forecast families", "pooled"]
SHORT = {"nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym": "reasoning_gym",
         "nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir": "math_tir",
         "TaskTrove:DCAgent__exp_rpt_curriculum-easy": "TaskTrove DCAgent"}
AUC_MODELS = [("mixed_F0", "F0"), ("derived_F1", "F1"), ("derived_F2-lin", "F2-lin (graded)"),
              ("mixed_F1", "direct F1"), ("mixed_F2-lin", "direct F2-lin"), ("mixed_F2-clu", "F2-clu"),
              ("mixed_kNN", "kNN"), ("derived_step-aware", "step-aware")]


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def ordered(df: pd.DataFrame, col: str = "family") -> pd.DataFrame:
    df = df[df[col].isin(FAMS)].copy()
    df["_o"] = df[col].map({f: i for i, f in enumerate(FAMS)})
    df = df.sort_values("_o").drop(columns="_o")
    df[col] = df[col].map(lambda f: SHORT.get(f, f))
    return df


def auc_tables(t: pd.DataFrame) -> list[str]:
    out = []
    for split in ("S1", "S2"):
        x = t[t.split == split]
        base = x[x.model == "mixed_F0"][["family", "groups", "tasks", "base", "oracle_auc"]]
        wide = base.copy()
        for col, name in AUC_MODELS:
            m = x[x.model == col].set_index("family").auc
            wide[name] = wide.family.map(m)
        wide = ordered(wide)
        wide["groups"] = wide.groups.astype(int)
        wide["tasks"] = wide.tasks.astype(int)
        out += [f"AUC of `mixed` inside the family, {split} (measured; `tables/prompt_models.csv`):", "", md(wide), ""]
    return out


def yield_ece(t: pd.DataFrame) -> list[str]:
    out = []
    for split in ("S1", "S2"):
        x = t[t.split == split]
        rows = x[x.model == "mixed_F0"][["family"]].copy()
        for col, name in [("derived_F2-lin", "yield F2-lin"), ("derived_F1", "yield F1"), ("mixed_kNN", "yield kNN"),
                          ("mixed_F2-lin", "yield direct F2-lin")]:
            rows[name] = rows.family.map(x[x.model == col].set_index("family").yield_)
        for col, name in [("derived_F2-lin", "ECE F2-lin"), ("mixed_F2-lin", "ECE direct F2-lin"),
                          ("mixed_F0", "ECE F0")]:
            rows[name] = rows.family.map(x[x.model == col].set_index("family").ece)
        rows = ordered(rows).fillna("")
        p1c = x[x.family == "mean yield of the five entries (P1-c)"].set_index("model").yield_
        out += [f"Yield (top half of test prompts) and ECE, {split} (measured):", "", md(rows), "",
                f"Mean yield of the five entries (P1-c), {split}: F2-lin {p1c.get('derived_F2-lin', 'n/a')}, F1 "
                f"{p1c.get('derived_F1', 'n/a')}, kNN {p1c.get('mixed_kNN', 'n/a')}, direct F2-lin "
                f"{p1c.get('mixed_F2-lin', 'n/a')}.", ""]
    return out


def main() -> None:
    tables, out_md = sys.argv[1:3]
    rd = lambda n: pd.read_csv(os.path.join(tables, n))  # noqa: E731
    t = rd("prompt_models.csv")
    lines = auc_tables(t) + yield_ece(t)
    rel = rd("reliability_pooled.csv")
    rel = rel[rel.model.isin(["derived_F2-lin", "mixed_F2-lin"])]
    lines += ["Reliability, pooled over families (measured; `tables/reliability_pooled.csv`):", "", md(rel), ""]
    for split in ("S1", "S2"):
        c = rd(f"coverage_{split}.csv")
        lines += [f"F2-clu coverage {split} (share of test prompt units whose cluster had at least 20 fit units; "
                  "measured):", "", md(ordered(c)), ""]
        ter = rd(f"length_terciles_{split}.csv")
        ter = ter[ter.family == "pooled"]
        lines += [f"Length terciles, {split}, pooled (measured; per family in `tables/length_terciles_{split}.csv`):",
                  "", md(ter.drop(columns=["family", "yield_"])), ""]
        r2 = rd(f"pass_rate_r2_{split}.csv")
        lines += [f"r^2 of p-hat against the group pass rate inside strata, {split}, pooled (measured):", "",
                  md(r2[r2.family == "pooled"].drop(columns=["family", "stable_share", "split"])), ""]
        f2 = r2[r2.predictor.isin(["F2-lin", "kNN", "3 screening attempts (target: the other attempts)"])
                & (r2.subset == "all test groups")]
        f2 = ordered(f2)[["predictor", "family", "groups", "r2", "stable_share", "r2_over_stable_share"]]
        lines += [f"Per family, {split}, all test groups (measured):", "", md(f2), ""]
        y = rd(f"yield_at_screen_share_{split}.csv")
        show = y[y.family.isin(["pooled", "nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym", "polaris-53k",
                                "swe-rebench-v2-1-repaired", "nemotron-terminal-pivot",
                                "TaskTrove:DCAgent__exp_rpt_curriculum-easy", "tasktrove-curriculum_easy"])
                 & y.predictor.isin(["mixed_F0", "derived_F1", "derived_F2-lin", "mixed_F2-lin", "mixed_kNN",
                                     "mixed_F2-clu", "derived_step-aware", "screen R_2", "screen R_4", "screen R_8",
                                     "screen P_2", "screen P_4"])]
        lines += [f"Yield at the 8-attempt screen's keep share, {split} (measured):", "",
                  md(ordered(show).drop(columns=["q"]).fillna("")), ""]
        yc = rd(f"yardstick_compare_{split}.csv")
        lines += [f"Yardstick against prompt predictors on the same remaining-attempt targets, {split}, pooled "
                  "(measured):", "", md(yc[yc.family == "pooled"].drop(columns=["family", "split"])), ""]
        pc = rd(f"pass_rate_correlations_{split}.csv")
        lines += [f"Pass-rate Pearson and Spearman inside strata, {split}, pooled (measured):", "",
                  md(pc[pc.family.str.startswith("pooled")].drop(columns=["split"])), ""]
    sh = rd("prompt_models_shuffled.csv")
    sh = sh[sh.family.str.startswith("pooled") & sh.model.isin(["derived_F1", "derived_F2-lin", "mixed_F2-lin",
                                                                  "mixed_kNN", "mixed_F2-clu", "derived_step-aware"])]
    lines += ["Shuffled-label control, S1 (measured; `tables/prompt_models_shuffled.csv`):", "",
              md(sh[["model", "family", "groups", "auc", "ece"]]), ""]
    g = rd("forecast_grades.csv")
    lines += ["Forecast grades (measured; `tables/forecast_grades.csv`):", "", md(g), ""]
    pid = rd("prompt_identity_by_family.csv")
    lines += ["Prompt identity across runs (measured):", "", md(pid), ""]
    cr = rd("cross_run_by_factor.csv")
    cr = cr[cr.set.isin(["same prompt text", "different prompt text", "different caps, same prompt text"])
            & cr.family.isin(["pooled", "contrastive_solver", "multi_solver", "swe-rebench-v2-1-repaired"])]
    lines += ["Cross-run reliability by prompt identity (measured):", "",
              md(cr.drop(columns=["binomial_model_stable_share"])), ""]
    with open(out_md, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
