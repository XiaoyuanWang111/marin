---
title: "How predictable are Mochi's RL outcomes before and while it answers?"
source_repository: "marin-community/marin"
task_issue: ""
related_issues: ["https://github.com/marin-community/marin/issues/13495", "https://github.com/marin-community/marin/issues/13777"]
research_branch: "rollout-predictability"
marin_base_revision: "e1110e2393a78599ffe205385ac3ddbd198328c6"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# How predictable are Mochi's RL outcomes before and while it answers?

The task issues are [marin-community/marin#13495](https://github.com/marin-community/marin/issues/13495) and [marin-community/marin#13777](https://github.com/marin-community/marin/issues/13777); there is no marin-logbooks issue, so `task_issue` is empty. This branch lives on a fork because its author cannot push to marin-logbooks.

## Question and decision criteria

Both issues ask how much of an RL response's outcome can be read before the response is generated, or from part of it, and each names a decision that depends on the answer. Big Mochi's rollouts are not public, so this archive runs both checks offline on the public rollouts of another Mochi experiment.

[#13495](https://github.com/marin-community/marin/issues/13495) ("[mochi] Test within-family Thompson sampling and token-based batching"), first box:

> **Check predictability offline.** Audit topic and difficulty coverage in `big-mochi@2026.12.14.14583276`. Compare family-only predictions with task subtype, prompt length and frozen prompt embedding clusters. Fit on early updates and test on later, unseen prompts. Report coverage, calibration and yield by family and length. Keep uniform sampling where bins fail to generalize.

It decides whether a sampler that picks prompts inside each task family is worth a live run. The issue's conclusion reads: "Open. Proceed to a live sampler comparison only if earlier rollouts predict useful variation within families."

[#13777](https://github.com/marin-community/marin/issues/13777) ("[RL] Test UltraData and JustRL II's critic for Big Mochi 2"), step 3:

> Train a value model on saved rollouts. On held-out prompts, test whether it can predict which attempt will succeed from two equally long prefixes of answers to the same question. Hide final answers. If it beats chance, compare [PPO with a critic and length-adaptive advantages](https://github.com/merak0514/JustRL-II/blob/75814318f243af7e39af337c1173fc3927c9635b/docs/method.md) against the best critic-free setup on Snowball at a fixed cap.

It decides whether the comparison of PPO with a learned critic against the critic-free learner is run.

Evidence needed to choose. For #13495: how well prompt attributes rank, inside each family, the groups of 8 responses to one prompt whose rewards vary (at least one pass and one fail), on prompts and updates the fit has not seen, against the family's own share of such groups and against an earlier group of the same prompt. For #13777: how often a value model trained on other prompts scores the passing one of two equally long prefixes higher, with a 95% interval, against chance (0.5).

Constraints: offline only, on public data, with no model that reads the policy's hidden states.

## Baseline

- Date:
- Published source revision:
- Configuration, command, and external inputs:
- Environment and hardware when relevant:
- Result and evidence:
- Limitations:

## Entries

### YYYY-MM-DD HH:MM UTC - <short label>

- Question or hypothesis and reason for trying it:
- Published source revision:
- Command or material configuration:
- External inputs and artifact references:
- Environment and hardware when relevant:
- Result, including failure or restart:
- Evidence:
- Interpretation and limitations:
- Decision and next action:

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs:
- Reproduction instructions:
- Remaining uncertainty:
