---
title: "Measuring transfer to unfamiliar applications and workflows"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/206"
related_issues: []
research_branch: "codex/206-festival"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Measuring transfer to unfamiliar applications and workflows

## Question and decision criteria

Can a short Snowball RL run improve tool use on unfamiliar applications and workflow rules? Compare exact completion on identical cases before and after training. Report paired gains and regressions separately for each condition. The three unrelated applications are a small diagnostic.

## Baseline design

Use the Datakit SFT Snowball checkpoint pinned in [snowball_rl.py](../../experiments/post_training/snowball_rl.py), greedy decoding, 4,096 new tokens per turn, a 24,576-token context and at most 16 turns. Use eight batch H100s for one measurement. The proposed training pilot uses one ten-update train-medium-tools run at batch priority with a final export.

## Entries

### 2026-12-29 14:00 UTC — Freeze the task population

Counting by wording would allow cosmetic variations to dominate. Group equivalent calculations and deduplicate unordered sets of writes across splits. The 6,572 festival cases still share a common setting and a frequent pattern of updating a group and ordering two services. Add 12 separate circulation, project dependency and playlist cases to probe this limitation.

The [CPU validator](../../experiments/post_training/festival/validate.py) ran 46,064 control episodes. All 6,584 references passed. No negative control passed. Public-message replay also passed on all cases. These scripted references know the application rules. They cannot estimate learned policy performance.

The [reproduction instructions](../../experiments/post_training/README.md) require the private DeepSeek wording artifact. Its SHA-256 is `11546e2a4a67ef439de2019efa2d0eb31cc06390261da39ab3c453ee3e932386`. The release archive SHA-256 is `d14739ce5ec3d21a134dec49be5c64d629a93d144edabf2c17ea3b28b7abcec2`. Keep private state and labels on the grader side.

Train on 2,651 cases. Freeze a panel with seed 17 and 40 cases each for application transfer, paired and capacity-dependent workflows, and the two corresponding intersections. Include all 12 unrelated cases. A concurrent replay with isolated conversations passed all 212 references. The scorer rejected missing, duplicated and changed cases.

## Open question

Measure baseline completion before training. The matched comparison will distinguish improvements from regressions. Broad transfer remains uncertain even if all five festival cohorts improve.
