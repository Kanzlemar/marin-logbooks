---
title: "Can single-skill transfer predict a better post-training order?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/204"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/172"
  - "https://github.com/marin-community/marin-logbooks/issues/158"
  - "https://github.com/marin-community/marin-logbooks/issues/170"
research_branch: "codex/204-instrument-curriculum"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: complete
---

# Can single-skill transfer predict a better post-training order?

The order predicted from six single-skill interventions failed to meet the target in either study. The strongest pair advantage disappeared on independent prompts.

## Design

From one frozen Llama 3.2 1B Instruct checkpoint, train a small output head on each skill separately. Use the resulting changes in development accuracy to predict an order. Compare that order with its reverse and uniform mixing on identical examples. Require 50% exact completion on unseen compositions at half the uniform rollout budget and at most two percentage points of loss on each retention test.

## Archive history

The experiments ran locally on December 28, 2026 Pacific time, before publication. This retrospective archive preserves the consolidated [source](../../experiments/post_training/instrument_curriculum) and [reproduction script](reproduce.sh). The original runs used uncommitted changes on the Marin base recorded above.
