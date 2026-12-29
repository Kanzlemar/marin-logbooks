---
title: "What changed on GPQA after the Mochi SFT2 head edits?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/208"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/198", "https://github.com/marin-community/marin-logbooks/issues/203"]
research_branch: "codex/208-gpqa-loop-audit"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# What changed on GPQA after the Mochi SFT2 head edits?

## Question and decision criteria

Can the answers that changed from wrong to right explain the apparent increase in rambling?
[The pilot](https://github.com/marin-community/marin-logbooks/issues/208#issuecomment-8188968714) samples just five passes per arm on GPQA Diamond. Its estimate of strict repetition plus rambling changes direction when weighting by trial count. The first comparison is unedited SFT2 (0) versus the six-head edit (D). The three-head edit (C) is a secondary comparison.

Use equal benchmark weights as the primary four-benchmark summary and report weights by attempt alongside it. For GPQA, compare the same 80 questions with three attempts each. Distinguish exact token repeats, judged loops, answer correctness and output length. Compare the change among attempts that both models answer correctly with the change among recoveries. This is descriptive because the intervention can change who passes.

## Baseline and inputs

- [Full score and detector totals](https://github.com/marin-community/marin-logbooks/blob/168835b56f29fa4a8f1e51f12d88d8c8399a5d79/logbooks/198-mochi-loop-interp/step4_final_scores.json) from #198, including paired counts against the original model. [Scoring code](https://github.com/marin-community/marin-logbooks/blob/168835b56f29fa4a8f1e51f12d88d8c8399a5d79/logbooks/198-mochi-loop-interp/scripts/step4_score_loops.py#L250-L296).
- [Stratified sample](https://github.com/marin-community/marin-logbooks/blob/88f5896fd710b859cdc958f47b81db8001259c60/logbooks/203-mochi-loop-v2/r9_judge_arm0_armD_core4.json) from #203 with [sampling, judge and estimator](https://github.com/marin-community/marin-logbooks/blob/88f5896fd710b859cdc958f47b81db8001259c60/logbooks/203-mochi-loop-v2/scripts/r9_judge.py). The research branch uses the same Marin base as this pilot.
- [Concurrent work](https://github.com/marin-community/marin-logbooks/issues/203) includes an audit of passing GPQA answers. Reuse released measurements where possible. Do not combine scores from different judges, rubrics or visibility of grading metadata into a single estimate.

## Entries

### 2026-12-29 14:41 UTC · Define the comparison

First recover the exact paired margins and calculate the smallest GPQA change that would reverse each summary, holding the other benchmark pilot estimates fixed. Then compare against any available full verdicts. An attempt counts once, paired by question and trial number across models. Resample questions with all attempts together when trial records are available. Keep individual questions, responses, grades and judge rationales in their original stores. No new Mochi inference is required.
