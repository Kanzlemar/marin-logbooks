---
title: "Does decisive-token loss on agent traces predict agentic eval scores?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/193"
related_issues:
  - "https://github.com/marin-community/marin/issues/5401"
  - "https://github.com/marin-community/marin/issues/4389"
  - "https://github.com/marin-community/marin-logbooks/issues/121"
  - "https://github.com/marin-community/marin-logbooks/issues/155"
research_branch: "codex/193-agentic-macro-bpb"
marin_base_revision: "39d199dee5c95ce1a1ca558f998199ce68385d6c"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Does decisive-token loss on agent traces predict agentic eval scores?

## Question and decision criteria

- Goal and why it matters: Paloma macro BPB is Marin's broad pretraining signal, but post-training text is mostly
  multi-turn agent traces, tool calls, code edits and long reasoning. Build a Paloma-style, equal-weight macro metric
  over six agentic domains and test whether it ranks Snowball and Mochi checkpoints the way the December eval policy
  (`marin-2026-12-10`) agentic scores do.
- Baseline and alternatives: (a) whole-trace BPB on assistant tokens, conditioned on real observations, is the
  baseline (the marin#5401 metric family). Alternatives: (b) BPB on decisive tokens only (actions, tool calls, final
  answers); (c) action-choice loss, `-log2 softmax(ll)[gold]` over the reference action and 3 to 7 plausible wrong
  actions, as in Data Belay's choice loss; (d) the failure-minus-success loss gap of marin#4389.
- Evidence needed to choose: a variant whose cross-recipe Spearman interval (bootstrap over checkpoints) sits clearly
  above the whole-trace baseline and above about 0.6. A clear negative result also ends the program.
- Constraints and unresolved questions: no new agentic evals; score only checkpoints with complete December records;
  run in-region with the checkpoints at INTERACTIVE priority; trace sets stay private; few checkpoints (on the order
  of ten) make rank intervals wide.

## Baseline

- Date: 2026-12-28
- Prior evidence: marin#5401 (success-trace BPB SNR about 5 at 300M, success and failure BPB nearly equal);
  marin#4389 (loss and loss gap at most about 0.3 rank correlation with SWE-bench and TB); marin-logbooks#121
  (held-out SFT loss tracks Micro210 within SFT sweeps, not across training stages; its vLLM prompt-logprob scorer
  reproduced the trainer's loss within 0.001).

## Entries

### 2026-12-28 13:30 UTC - Start

- Question or hypothesis and reason for trying it: see the question above. Plan in marin-logbooks#193.
- Published source revision: `39d199dee5c95ce1a1ca558f998199ce68385d6c` (Marin `main`).
- Command or material configuration: none yet. Surveys of the #155 rollouts, the SFT held-out splits, the December
  records and the candidate checkpoints are running.
- Decision and next action: choose the reference policy and domain sources, then build the trace sets.

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs:
- Reproduction instructions:
- Remaining uncertainty:
