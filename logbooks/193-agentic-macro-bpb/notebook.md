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

### 2026-12-28 14:10 UTC - Six-domain trace sets and action-choice benchmark built

- Question or hypothesis and reason for trying it: build six equal-weight agentic domains (300–1,000 traces each) from
  a single fixed reference policy that strictly post-dates all Snowball and Mochi training, with both pass and fail
  traces per domain for the failure-minus-success gap (Variant D) and plausible wrong actions for action-choice loss
  (Variant C).
- Published source revision: `b3298153c6d` (`build_dataset.py`), `25aa3fea2ee` (`score_checkpoint.py`, `analyze_results.py`).
- Command or material configuration: Iris CPU job `/benfeuer/amb193-build-dataset-v1` on `cw-rno2a` (8 CPU, 64 GB RAM,
  INTERACTIVE, 619.6s). Reference policy: `unsloth/Muse-Spark-Open-816B-A42B-NVFP4` (`#155` Hublot rollouts under
  `s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/rollouts/`). Rendered with
  `MARIN_CHAT_TEMPLATE` and tokenized with `marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`
  (byte-identical across all Snowball and Mochi checkpoints). Decontaminated against Marin's official 45-eval
  `marin-2026-12-10` 13-gram index (`s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz`,
  digest `47845b3fa42b12fbf25b41a565bd1af2`, 72,573 eval records including all 6 December agentic benchmarks).
- External inputs and artifact references:
  - Private dataset (`cw-rno2a`): `s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v1/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Fagentic-macro-bpb%2Fv1%2Fmanifest.json))
  - Private mirror (`cw-us-east-08a` for in-region Mochi scoring): `s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v1/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fagentic-macro-bpb%2Fv1%2Fmanifest.json))
  - Committed manifest (hashes and counts only): `data/dataset_manifest.json`
- Result: **2,400 traces** (400/domain, 53.63M full tokens / 44.88M no-think tokens) and **1,174 action-choice questions**
  (1 gold + 5 plausible wrong actions: up to 3 from other turns of the same trajectory + hard-negative Jaccard domain
  actions from the same policy, zero thinking leakage).

| Domain | Source (`#155` Muse Spark) | Traces (Pass / Fail) | Choice Qs (same-trace distractor share) | Contam dropped | Tokens (Full / No-think) | p50 / p90 tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `swe_repair` | `SWE-Rebench v2.1` | 400 (250 / 150) | 200 (60%) | 0 | 19.67M / 17.25M | 48.6k / 83.3k |
| `terminal` | `FACET-Terminal-Tasks-6k` | 400 (174 / 226) | 174 (60%) | 0 | 12.38M / 9.96M | 28.3k / 51.0k |
| `browsing_search` | `Open-DeepResearch` + `DeepResearch-9K` | 400 (250 / 150) | 200 (55%) | 3 (`boolq`) | 11.79M / 11.79M | 26.3k / 55.5k |
| `tool_schemas` | `TaskTrove:laion__toolscale-v4` | 400 (250 / 150) | 200 (60%) | 0 | 1.12M / 1.12M | 2.0k / 4.0k |
| `math_code` | `math_tir` | 400 (250 / 150) | 200 (34%) | 6 (`1 imobench-answerbench`, `5 olympiadbench`) | 6.69M / 3.74M | 11.0k / 42.6k |
| `long_context_retrieval` | `nemotron-gym-instruction-following-citation-v2` (prompt >= 4k chars) | 400 (250 / 150) | 200 (35%) | 0 | 1.97M / 1.03M | 4.0k / 6.7k |

- Interpretation and limitations: all 6 domains are temporally held out from every Snowball and Mochi checkpoint
  (rollouts generated >= 2026-12-22). Two domains (`browsing_search`, `tool_schemas`) did not store separate reasoning
  text in `#155`, so Variant B2 (obs-only decisive BPB) differs from Variant B1 (in-trace decisive BPB) on the 4 domains
  with thinking (`swe_repair`, `terminal`, `math_code`, `long_context_retrieval`) and directly tests whether copying from
  reference thinking confounds decisive-token BPB.
- Decision and next action: score all 5 full-23 Snowball checkpoints (`09-21 SFT`, `10-05 SFT`, `v0.1`, `Arm A`, `v0.2`),
  the kept Snowball v0.2 merge variants (`m1-b`, `m1-c`, `m1-d`, `m1-ties` plus Lean merges), and all 7 full-23 Mochi
  checkpoints (`SFT-400407`, `#105 control`, `#105 treatment`, `#115 treatment`, `Launch27`, `Launch28`, `SFT2-404731`)
  in-region at INTERACTIVE priority. First two scoring jobs launched: `/benfeuer/amb193-score-snowball-v02-v1` (`cw-rno2a`)
  and `/benfeuer/amb193-score-mochi-sft-400407-v1` (`cw-us-east-08a`).

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs:
- Reproduction instructions:
- Remaining uncertainty:
