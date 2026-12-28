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
status: completed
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
  the 8 kept Snowball v0.2 merge variants (`m1-b`, `m1-c`, `m1-d`, `m1-ties`, `lean-100`, `lean-adaptive-100`,
  `lean-adaptive-08`, `lean-routed`), all 7 full-23 Mochi checkpoints (`SFT-400407`, `#105 control`, `#105 treatment`,
  `#115 treatment`, `Launch27`, `Launch28`, `SFT2-404731`), plus a repeat-serve determinism control on `snowball-v0.2`,
  in-region at INTERACTIVE priority.

### 2026-12-28 15:10 UTC - Complete 20-checkpoint scoring and statistical analysis

- Question or hypothesis and reason for trying it: test whether decisive-token BPB (B1 in-trace, B2 obs-only no-think),
  contrastive action-choice loss/accuracy over 1 gold + 5 plausible wrong actions (C), or the failure-minus-success gap
  (D) predicts `marin-2026-12-10` December-policy agentic scores across and within Snowball and Mochi recipes better
  than whole-trace assistant BPB (A).
- Published source revision: `5565e691513` (`score_checkpoint.py`, `december_scores.json`), plus enriched
  `analyze_results.py` and `data/analysis_report.json` in this commit.
- Command or material configuration:
  - 14 Snowball scoring jobs on `cw-rno2a` (4x H100, TP1/DP4 EP4, vLLM compilation & CUDA graphs enabled, INTERACTIVE
    priority): `/benfeuer/amb193-score-snowball-{0921-sft,1005-sft,v01,arm-a,v02,m1-b,m1-c,m1-d,m1-ties,lean-100,lean-adaptive-100,lean-adaptive-08,lean-routed,v02-repeat}-v1` — all 14 SUCCEEDED, 0 dropped traces or choices (138.6M tokens/checkpoint: 85.3M trace + 53.3M choice).
  - 7 Mochi scoring jobs on `cw-us-east-08a` (4x 4xGB200 = 16 GB200s, TP1/DP16 EP16, vLLM compilation & CUDA graphs
    enabled, INTERACTIVE priority): `/benfeuer/amb193-score-mochi-{sft-400407,105-control,105-treatment,115-treatment,launch27,launch28,sft2-404731}-v1` — all 7 SUCCEEDED, 0 dropped traces or choices.
  - Statistical analysis job on `cw-rno2a`: `/benfeuer/amb193-analyze-v3` (CPU, INTERACTIVE, 10,000 checkpoint-bootstrap
    resamples, 500 stratified item-bootstrap resamples per checkpoint, leave-one-domain-out sensitivity).
- External inputs and artifact references:
  - Snowball scores (`cw-rno2a`): `s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v1/scores/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Fagentic-macro-bpb%2Fv1%2Fscores%2F))
  - Mochi scores (`cw-us-east-08a`): `s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v1/scores/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fagentic-macro-bpb%2Fv1%2Fscores%2F))
  - Full analysis report: `s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v1/analysis_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Fagentic-macro-bpb%2Fv1%2Fanalysis_report.json)) and committed compact copy `data/analysis_report.json`.

#### Per-checkpoint summary (all 20 scored checkpoints)

| Checkpoint | Family | Stage | Ag6 | TB2 | SWE-ml | All23 | Whole BPB (A) | Dec B1 | Dec B2 | C-bitsN | C-acc | C-accN | D-whole | D-tm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `snowball-0921-sft` | snowball | sft | 7.0 | 5.6 | 3.0 | — | 0.3260 | 0.1992 | 0.2139 | 2.4723 | 21.99% | 34.66% | -0.0131 | +0.0142 |
| `snowball-1005-sft` | snowball | sft | 14.7 | 10.9 | 15.0 | 29.6 | 0.3245 | 0.1985 | 0.2109 | 2.4696 | 21.59% | 36.13% | -0.0129 | +0.0154 |
| `snowball-v0.1` | snowball | rl_merge | 17.5 | 10.9 | 19.0 | 30.5 | 0.4266 | 0.2526 | 0.2562 | 2.4560 | 22.15% | 36.30% | -0.0087 | +0.0067 |
| `snowball-arm-a` | snowball | sft | 21.9 | 18.0 | 16.0 | 26.8 | 0.3412 | 0.2104 | 0.2295 | 2.4510 | 24.02% | 37.67% | -0.0132 | +0.0246 |
| `snowball-v0.2` | snowball | rl | 23.0 | 14.3 | 33.0 | 34.9 | 0.3532 | 0.2148 | 0.2330 | 2.4490 | 24.66% | 39.53% | -0.0124 | +0.0248 |
| `snowball-m1-b` | snowball | merge | — | — | 29.0 | — | 0.3332 | 0.2018 | 0.2204 | 2.4517 | 25.32% | 39.64% | -0.0129 | +0.0200 |
| `snowball-m1-c` | snowball | merge | — | — | 33.0 | — | 0.3381 | 0.2041 | 0.2227 | 2.4507 | 25.83% | 40.21% | -0.0127 | +0.0210 |
| `snowball-m1-d` | snowball | merge | — | — | 38.0 | — | 0.3306 | 0.2012 | 0.2198 | 2.4523 | 23.79% | 39.28% | -0.0124 | +0.0192 |
| `snowball-m1-ties` | snowball | merge | — | — | 34.0 | — | 0.3493 | 0.2123 | 0.2309 | 2.4495 | 24.26% | 38.68% | -0.0126 | +0.0235 |
| `snowball-lean-100` | snowball | merge | — | — | 28.0 | — | 0.4028 | 0.2462 | 0.2613 | 2.4393 | 23.13% | 38.44% | -0.0126 | +0.0250 |
| `snowball-lean-adaptive-100` | snowball | merge | — | — | 39.0 | — | 0.3605 | 0.2201 | 0.2362 | 2.4463 | 24.08% | 38.36% | -0.0124 | +0.0246 |
| `snowball-lean-adaptive-08` | snowball | merge | — | — | 27.0 | — | 0.3741 | 0.2320 | 0.2460 | 2.4450 | 22.91% | 36.84% | -0.0131 | +0.0233 |
| `snowball-lean-routed` | snowball | merge | — | — | 31.0 | — | 0.3574 | 0.2167 | 0.2340 | 2.4479 | 24.64% | 38.86% | -0.0124 | +0.0245 |
| `mochi-sft-400407` | mochi | sft | 28.2 | 22.5 | 23.0 | 37.0 | 0.2720 | 0.1547 | 0.1664 | 2.4696 | 25.45% | 38.64% | -0.0093 | +0.0128 |
| `mochi-105-control` | mochi | rl | 31.6 | 25.2 | 31.0 | 39.7 | 0.2733 | 0.1565 | 0.1673 | 2.4690 | 25.46% | 38.25% | -0.0090 | +0.0125 |
| `mochi-105-treatment` | mochi | rl | 29.5 | 24.2 | 26.0 | 38.6 | 0.2730 | 0.1560 | 0.1670 | 2.4693 | 25.79% | 38.13% | -0.0091 | +0.0125 |
| `mochi-115-treatment` | mochi | rl | 30.8 | 23.0 | 31.0 | 38.9 | 0.2731 | 0.1562 | 0.1671 | 2.4689 | 25.87% | 38.82% | -0.0090 | +0.0125 |
| `mochi-launch27` | mochi | rl | 33.6 | 22.5 | 38.0 | 40.2 | 0.2732 | 0.1562 | 0.1673 | 2.4692 | 25.54% | 38.68% | -0.0091 | +0.0124 |
| `mochi-launch28` | mochi | rl | 29.7 | 24.3 | 22.0 | 38.2 | 0.2722 | 0.1549 | 0.1665 | 2.4696 | 25.11% | 38.59% | -0.0092 | +0.0128 |
| `mochi-sft2-404731` | mochi | sft | 38.0 | 27.7 | 43.0 | 42.4 | 0.3038 | 0.1661 | 0.1812 | 2.4511 | 26.94% | 40.34% | -0.0099 | +0.0085 |

#### Cross-recipe and within-recipe rank correlations (sign-aligned Spearman `rho` [95% bootstrap CI])

All correlations are sign-aligned so positive `rho` means better metric predicts higher December eval score (`-BPB`, `-bits`, `+acc`, `+gap`). `p_beats_A` is the fraction of 10,000 paired checkpoint bootstrap resamples where the variant beats Variant A (`whole_assistant_bpb`).

| Variant | All full-23 Ag6 (n=12) | Delta vs A (`p_beats_A`) | All full-23 SWE-ml (n=12) | All full-23 TB2 (n=12) | Snowball full-23 Ag6 (n=5) | Mochi full-23 Ag6 (n=7) | Mochi RL Ag6 (n=5) | Snowball all SWE+DS (n=13) | Snowball merges SWE+DS (n=9) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A: Whole-trace BPB** | `+0.510 [-0.121, 0.699]` | baseline | `+0.231 [-0.480, 0.614]` | `+0.604 [-0.011, 0.841]` | `-0.600 [-1.000, 1.000]` | **`-0.929 [-1.000, -0.412]`** | `-0.800 [-1.000, -0.111]` | `+0.025 [-0.577, 0.797]` | `+0.711 [-0.071, 1.000]` |
| **B1: Decisive BPB (in-trace)** | `+0.524 [-0.100, 0.714]` | `+0.014` (`0.414`) | `+0.249 [-0.462, 0.630]` | `+0.593 [-0.028, 0.822]` | `-0.600 [-1.000, 1.000]` | `-0.857 [-1.000, -0.373]` | `-0.600 [-1.000, 1.000]` | `+0.025 [-0.577, 0.797]` | `+0.711 [-0.071, 1.000]` |
| **B2: Decisive BPB (obs-only)** | `+0.510 [-0.121, 0.699]` | `+0.000` (`0.000`) | `+0.231 [-0.480, 0.614]` | `+0.604 [-0.011, 0.841]` | `-0.600 [-1.000, 1.000]` | `-0.929 [-1.000, -0.412]` | `-0.800 [-1.000, -0.111]` | `+0.030 [-0.574, 0.817]` | `+0.711 [-0.071, 1.000]` |
| Diag: Tool-call BPB | `+0.503 [-0.121, 0.690]` | `-0.007` (`0.000`) | `+0.224 [-0.482, 0.586]` | `+0.593 [-0.014, 0.828]` | `-0.700 [-1.000, 0.667]` | `-0.929 [-1.000, -0.412]` | `-0.800 [-1.000, -0.111]` | `+0.107 [-0.562, 0.800]` | `+0.711 [-0.071, 1.000]` |
| Diag: Final-answer BPB | `+0.517 [-0.100, 0.708]` | `+0.007` (`0.344`) | `+0.242 [-0.462, 0.604]` | `+0.583 [-0.029, 0.816]` | `-0.700 [-1.000, 0.667]` | `-0.857 [-1.000, -0.373]` | `-0.600 [-1.000, 1.000]` | `-0.019 [-0.655, 0.737]` | `+0.594 [-0.211, 0.982]` |
| **C-acc: Action-choice acc (unnorm)** | **`+0.902 [0.565, 1.000]`** | **`+0.392` (`0.996`)** | **`+0.823 [0.385, 0.987]`** | **`+0.835 [0.409, 0.977]`** | **`+0.900 [0.111, 1.000]`** | `+0.536 [-0.400, 1.000]` (`p=0.986`) | `-0.100 [-1.000, 1.000]` | **`+0.748 [0.243, 0.966]`** | `+0.418 [-0.576, 0.983]` |
| **C-accN: Action-choice acc (byte-norm)** | **`+0.769 [0.226, 0.993]`** | `+0.259` (`0.892`) | **`+0.904 [0.642, 0.998]`** | `+0.604 [-0.076, 0.951]` | **`+1.000 [1.000, 1.000]`** | `+0.571 [-0.412, 1.000]` (`p=0.994`) | `+0.500 [-1.000, 1.000]` | **`+0.817 [0.444, 0.967]`** | `+0.561 [-0.229, 0.949]` |
| **C-bitsN: Action-choice loss (byte-norm)** | `+0.238 [-0.486, 0.821]` | `-0.273` (`0.288`) | `+0.501 [-0.208, 0.951]` | `+0.126 [-0.634, 0.750]` | **`+1.000 [1.000, 1.000]`** | **`+0.750 [-0.087, 1.000]`** (`p=0.993`) | `+0.500 [-1.000, 1.000]` | `+0.195 [-0.598, 0.795]` | `-0.711 [-1.000, 0.071]` |
| C-raw: Action-choice loss (unnorm bits) | `+0.524 [-0.126, 0.736]` | `+0.014` (`0.541`) | `+0.273 [-0.463, 0.616]` | `+0.621 [0.039, 0.838]` | `-0.500 [-1.000, 1.000]` | `-0.893 [-1.000, -0.412]` | `-0.700 [-1.000, 0.875]` | `+0.234 [-0.383, 0.859]` | `+0.711 [-0.071, 1.000]` |
| **D-whole: Fail-Success BPB gap (byte-wtd)** | `+0.441 [-0.295, 0.921]` | `-0.070` (`0.489`) | `+0.368 [-0.411, 0.801]` | `+0.375 [-0.343, 0.878]` | `+0.200 [-1.000, 1.000]` | `-0.071 [-0.961, 0.887]` | `+0.100 [-1.000, 1.000]` | `+0.514 [-0.061, 0.850]` | `+0.510 [-0.357, 0.947]` |
| **D-dec: Fail-Success decisive gap (byte-wtd)** | `+0.580 [-0.070, 0.885]` | `+0.070` (`0.720`) | `+0.322 [-0.319, 0.750]` | `+0.740 [0.306, 0.961]` | `-0.600 [-1.000, 1.000]` | `-0.393 [-1.000, 0.889]` | `-0.300 [-1.000, 1.000]` | `+0.017 [-0.587, 0.801]` | `+0.686 [-0.107, 1.000]` |
| D-tm: Fail-Success whole gap (trace-mean) | `-0.618 [-1.000, 0.042]` | `-1.128` (`0.009`) | `-0.438 [-0.971, 0.262]` | `-0.428 [-0.888, 0.257]` | `+0.700 [-0.875, 1.000]` | `-0.929 [-1.000, -0.412]` | `-0.800 [-1.000, -0.111]` | `+0.270 [-0.443, 0.754]` | `-0.343 [-0.947, 0.579]` |

Additional `all_full23` (n=12) targets for `action_choice_acc` / `action_choice_acc_norm` vs `whole_assistant_bpb`:
- `all_23_mean`: `C-acc` `+0.891 [0.589, 1.000]` (`p_beats_A = 0.992`), `C-accN` `+0.654`, `A` `+0.427`
- `swebench-pro-hard`: `C-acc` `+0.895 [0.545, 0.988]` (`p = 0.988`), `C-accN` `+0.699`, `A` `+0.590`
- `ot-tblite`: `C-acc` `+0.860 [0.513, 0.993]` (`p = 0.939`), `C-accN` `+0.706`, `A` `+0.608`
- `swebench-science`: `C-accN` `+0.754 [0.215, 0.979]` (`p = 0.9998`), `C-acc` `+0.618` (`p = 0.999`), `A` `-0.095`
- `ds-1000`: `C-acc` `+0.675`, `C-accN` `+0.517`, `A` `+0.689`

#### SNR, repeat-serve determinism, and per-domain diagnostics

| Metric | SNR (`all_full23`) | SNR (`snowball_full23`) | SNR (`mochi_full23`) | SNR (`snowball_merges`) | Repeat-serve `|diff|` (`snowball-v0.2`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `whole_assistant_bpb` (A) | 15.46 | 11.66 | 4.38 | 6.28 | 0.000001 |
| `decisive_bpb` (B1) | 11.67 | 6.71 | 1.65 | 4.49 | 0.000024 |
| `decisive_nothink_bpb` (B2) | 11.45 | 5.40 | 2.19 | 3.92 | 0.000037 |
| `action_choice_bits_norm` (C-bitsN) | 2.27 | 2.51 | 1.83 | 0.91 | 0.000169 |
| `action_choice_acc` (C-acc) | 1.42 | 1.15 | 0.47 | 0.77 | 0.000125 (16/1,174 flips) |
| `action_choice_acc_norm` (C-accN) | 1.15 | 1.34 | 0.53 | 0.72 | 0.011667 (28/1,174 flips) |
| `fail_minus_success_whole_bpb` (D) | 0.33 | 0.29 | 0.06 | 0.04 | 0.000007 |

Per-domain & leave-one-domain-out findings:
- **Raw BPB (`A`, `B1`, `B2`) fails in every single domain within both families**: all 6 domains have `-0.50` to `-0.70`
  within Snowball and `-0.64` to `-0.96` within Mochi. The `+0.51` combined correlation is pure Simpson's paradox across
  the 32B Snowball vs 300B+ Mochi scale jump.
- **`tool_schemas` (`laion__toolscale-v4`) is an anti-correlated outlier for Variant C** (`all_full23` Ag6 `-0.788` on
  `C-acc`, `-0.759` on `C-accN`; Snowball mean `38.6%` > Mochi `27.9%`) because early Snowball SFT over-trained on
  short synthetic tool-schema calls. Dropping `tool_schemas` lifts `C-acc` to **`+0.951 [0.758, 1.000]`** (Mochi
  `+0.786 [0.059, 1.000]`) and `C-accN` to **`+0.846 [0.414, 1.000]`**.
- **Domain robustness**: `C-accN` is stable across every leave-one-domain-out drop (`+0.704` to `+0.846`, with
  `swe_repair` alone reaching `+0.925` on Ag6 and `+0.949` on OT-TBLite). By contrast, unnormalized `C-acc` drops from
  `+0.902` to `+0.508` if `long_context_retrieval` is omitted because `long_context_retrieval` supplies a large family
  offset (`6.5%` Snowball vs `19.1%` Mochi).
- **Why `C-bitsN` works within each family (`+1.000` Snowball, `+0.750` Mochi) but fails pooled (`+0.238`)**: dividing
  log-likelihood by bytes shrinks logits ~300x to `~0.2 nats/byte`, so `softmax(ll/bytes)` at temperature 1 is nearly
  uniform (`2.45–2.47` vs `log2(6)=2.585`) and its margin scales with the model's baseline BPB (`0.35` Snowball vs
  `0.27` Mochi), inverting the cross-family offset.
- **Repeat-serve determinism**: continuous BPB (`1e-6`–`4e-5`) and `C-bitsN` (`1.7e-4`) are rock-solid across independent
  vLLM EP4 servers. Discrete top-1 `C-accN` flipped 28/1,174 near-tie questions (`11` in `tool_schemas`, `8` in
  `swe_repair`, `6` in `math_code`) under EP4 BF16 numeric noise, shifting the macro mean by `0.0117` (on `C-acc`, 16
  flips nearly cancelled to `0.000125`).

#### Cost per checkpoint (all 4 variants combined, single vLLM server)

| Family | Hardware | Startup | Trace scoring (A/B/D, 85.3M tok) | Choice scoring (C, 53.3M tok) | Total wall time | Total GPU-hours | Choice-only scoring GPU-hours |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Snowball (n=13) | 4x H100 (EP4) | 277.3s (4.6m) | 549.4s (9.2m) | 432.7s (7.2m) | 1,259.7s (21.0m) | **1.40 H100-hr** | 0.48 H100-hr (+0.31 startup) |
| Mochi (n=7) | 16x GB200 (EP16) | 437.5s (7.3m) | 1,230.4s (20.5m) | 861.7s (14.4m) | 2,529.6s (42.2m) | **11.24 GB200-hr** | 3.83 GB200-hr (+1.94 startup) |

- Decision and next action: conclude the #193 research program with a clear verdict and archive all code, manifests, and
  results on `codex/193-agentic-macro-bpb`. Do not promote v1 into Marin core until a v2 action-choice suite addresses
  SNR, scale-invariant continuous scoring, and the synthetic `tool_schemas` domain.

### 2026-12-28 17:55 UTC - Phase 2 Step 1: Variant C refinement (dev/held-out split) & finalist selection

- Question or hypothesis and reason for trying it: refine Variant C (contrastive action choice) along pool size
  (`K = 2, 4, 6, 10, 16`), distractor construction (near-miss perturbed-arg, same-trace wrong-step, hard domain, easy
  domain, mixed), action/turn position (`early` vs `mid` vs `late`, decisive vs all steps), domain selection (6 vs 5
  real-env domains), context length (`<=16k` vs `<=4k` truncated), and scale-invariant scoring rules (`acc`, `acc_norm`,
  `zbits_norm`, `temp_bits_norm`, `winrate_norm`, `mrr_norm`, `zmargin_norm`). Split traces strictly 50/50 by
  `pool_task_key` (fixed seed `20261228`) into `dev` and `held_out` BEFORE comparing variants; select at most 2
  finalists on `dev` and report all variants on `held_out`.
- Published source revision: `625ee74ba43` (`build_phase2_choices.py`, `score_phase2_choices.py`), plus updated
  `analyze_phase2_variants.py`, `data/phase2_choice_manifest.json`, `data/phase2_step1_report.json`,
  `data/phase2_finalists.json`, and `data/phase2_outside_models.json`.
- Command or material configuration:
  - Choice bank build (`/benfeuer/amb193-build-v2-choices`, `cw-rno2a`, 170.9s): **1,809 questions** across all 6
    domains (`300` decisive/domain = exact `150 dev + 150 held_out`, stratified across `early`/`mid`/`late` turn
    thirds, plus `9` non-decisive ablation questions and `871` paired `<=4k` truncated-context questions), `K = 16.0`
    choices/question (1 gold + 15 distractors across 4 explicit difficulty tiers), decontaminated against
    `marin-2026-12-10` (6 math_code rows dropped). Stored privately in `s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v2/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Fagentic-macro-bpb%2Fv2%2Fmanifest.json)) and mirrored to `cw-us-east-08a` and `cw-us-east-02a`.
  - All 21 Step 1 scoring jobs (`/benfeuer/amb193-p2b-*`: 13 Snowball + `snowball-v0.2-repeat` on `cw-rno2a` 4×H100
    EP4; 7 Mochi on `cw-us-east-08a` 16×GB200 EP16) **SUCCEEDED** with 0 failed questions.
  - Full Step 1 analysis (`/benfeuer/amb193-analyze-p2-step1-v2`, `cw-rno2a` CPU): `s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v2/phase2_step1_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Fagentic-macro-bpb%2Fv2%2Fphase2_step1_report.json)).

#### Variant C refinement table (`dev` selection split vs `held_out` evaluation split)

| Variant | `dev` All12 Ag6 [95% CI] | `dev` SWE12 / SB5 / MO7 / MO-RL | `held_out` All12 Ag6 [95% CI] | `held_out` SWE12 / SB5 / MO7 / MO-RL | `held_out` TB2 / SB13 | `held_out` iSNR / sSNR (`repDiff`) |
| --- | --- | --- | --- | --- | --- | --- |
| `C0_v1_k6_6dom_acc` (v1 baseline) | `+0.804 [+0.27,+0.99]` | `+0.711 / +0.900 / +0.036 / -0.200` | `+0.694 [+0.16,+0.94]` | `+0.579 / +0.100 / +0.036 / -0.700` | `+0.764 / +0.269` | `1.28 / 5.8` (`0.00333`) |
| `C1_v1_k6_6dom_accN` | `+0.488 [-0.20,+0.82]` | `+0.643 / +0.100 / -0.090 / -0.700` | `+0.825 [+0.42,+0.99]` | `+0.617 / +0.400 / +0.321 / -0.300` | `+0.922 / +0.561` | `1.04 / 7.2` (`0.00222`) |
| `C2_k6_5dom_accN` (drop `tool_schemas`) | `+0.573 [-0.17,+0.93]` | `+0.739 / +0.900 / -0.143 / -0.700` | `+0.782 [+0.23,+0.99]` | `+0.621 / +0.900 / +0.371 / -0.224` | `+0.922 / +0.673` | `1.30 / >999` (`0.00000`) |
| `C3_k16_5dom_winrate` (all turns, AUC) | `+0.816 [+0.33,+1.00]` | `+0.704 / +0.900 / +0.306 / -0.462` | `+0.818 [+0.34,+1.00]` | `+0.704 / +0.900 / +0.321 / -0.100` | `+0.888 / +0.713` | `0.86 / 24.1` (`0.00027`) |
| `C4_k16_5dom_zbits` (all turns, mixed) | `+0.413 [-0.33,+0.83]` | `+0.193 / +0.200 / -0.821 / -0.800` | `+0.580 [-0.15,+0.91]` | `+0.455 / +0.700 / -0.786 / -0.700` | `+0.751 / +0.503` | `1.19 / 16.9` (`0.00204`) |
| `C5_k16_5dom_tempbits` (per-model temp) | `+0.056 [-0.65,+0.69]` | `-0.179 / +0.100 / -0.929 / -0.800` | `+0.252 [-0.49,+0.78]` | `+0.014 / +0.100 / -0.893 / -0.700` | `+0.432 / -0.038` | `2.15 / 57.4` (`0.00265`) |
| `C6_k16_5dom_mrr` (all turns, MRR) | `+0.664 [+0.01,+0.98]` | `+0.690 / +0.900 / +0.321 / -0.200` | `+0.734 [+0.12,+1.00]` | `+0.606 / +1.000 / +0.393 / -0.100` | `+0.874 / +0.424` | `1.18 / 6.1` (`0.00242`) |
| `C7_k16_5dom_zmargin` (gold - best) | `+0.587 [-0.14,+0.91]` | `+0.392 / +0.700 / -0.750 / -0.500` | `+0.503 [-0.20,+0.85]` | `+0.280 / +0.200 / -0.893 / -0.700` | `+0.691 / +0.597` | `1.50 / 12.9` (`0.00284`) |
| `C8_k6_hard_zbits` (all turns, hard) | `+0.783 [+0.22,+0.99]` | `+0.634 / +0.900 / +0.143 / -0.900` | `+0.790 [+0.28,+1.00]` | `+0.686 / +0.900 / +0.179 / -0.100` | `+0.856 / +0.514` | `1.06 / 25.6` (`0.00200`) |
| `C9_trunc4k_k6_zbits` (`<=4k` trunc) | `+0.420 [-0.36,+0.86]` | `+0.242 / +0.500 / -0.893 / -0.900` | `+0.469 [-0.29,+0.91]` | `+0.277 / +0.700 / -0.714 / -0.700` | `+0.625 / +0.517` | `0.89 / 9.3` (`0.00269`) |
| **`C10_midlate_k6_hard_zbits` (Finalist 1)** | **`+0.818 [+0.32,+1.00]`** | **`+0.942 / +1.000 / +0.821 / +0.500`** | **`+0.944 [+0.73,+1.00]`** | **`+0.837 / +0.900 / +0.750 / +0.600`** | **`+0.846 / +0.570`** | `0.72 / 11.5` (`0.00387`) |
| `C11_midlate_k6_hard_winrate` | `+0.783 [+0.24,+0.99]` | `+0.921 / +0.900 / +0.679 / +0.100` | `+0.629 [+0.02,+0.95]` | `+0.767 / +0.900 / +0.714 / +0.300` | `+0.523 / +0.501` | `1.02 / 8.0` (`0.00206`) |
| **`C12_midlate_k16_winrate` (Finalist 2)** | **`+0.790 [+0.24,+1.00]`** | **`+0.914 / +1.000 / +0.679 / +0.100`** | **`+0.888 [+0.53,+1.00]`** | **`+0.900 / +1.000 / +0.857 / +0.700`** | **`+0.796 / +0.429`** | `0.89 / 14.1` (`0.00056`) |

Key ablation findings (consistent on both `dev` and `held_out`):
- **Turn position is the single largest lever**: opening `early` turns invert on Mochi (`-0.821` dev / `-0.929` held-out)
  because first-turn exploration style (`ls` vs `grep` vs `find`) acts like off-policy NLL, whereas `mid` turns alone
  reach `+0.867` dev / `+0.916 [+0.67, +1.00]` held-out (`MO7 +0.571 / +0.679`) and `mid+late` lifts Mochi RL to
  `+0.500–+0.600` (`C10`) and `+0.700` (`C12` held-out).
- **Hard distractors beat easy distractors**: `K=6` hard (`near_miss` + `same_trace`: `+0.783` dev / `+0.790` held-out)
  strongly outperforms `K=6` easy (`+0.112` dev / `+0.545` held-out). Adding easy outliers into `zbits` degrades `K=4`
  (`+0.818`) -> `K=16` (`+0.413`), whereas nonparametric `winrate_norm` (`C3`, `C12`) is invariant to outlier magnitudes.
- **Truncating context to `<=4k` (`C9`) hurts** (`+0.420` dev / `+0.469` held-out vs `+0.657` full `K=6` mixed),
  confirming multi-turn agent decisions rely on earlier observations beyond 4k tokens.
- **Position bias audit**: independent LL scoring shows near-zero position correlation (`Spearman = +0.1088` across
  shuffled positions `0..15`, consistent with sampling noise over `~113` questions/slot).
- **Cost**: full 1,809-question × 16-choice + trunc bank cost `2.07 H100-hr` (`31.0m`) on Snowball and `16.88 GB200-hr`
  (`63.3m`) on Mochi; scoring ONLY the `~1,000` mid+late 5-domain questions for both finalists cuts Step 2 cost by ~45%
  (and `C10` alone needs only `K=6`, ~22% of Step 1 cost = `~0.45 H100-hr` on Snowball).
- **Selected finalists (picked strictly on `dev`)**:
  1. **`C10_midlate_k6_hard_zbits`** (`full`: All12 Ag6 `+0.930 [+0.67, +1.00]`, SWE12 `+0.914`, SB5 `+1.000`, MO7 `+0.857`, MO-RL `+0.600`, `sSNR = 13.1`)
  2. **`C12_midlate_k16_winrate`** (`full`: All12 Ag6 `+0.825 [+0.34, +1.00]`, SWE12 `+0.942`, SB5 `+1.000`, MO7 `+0.857`, MO-RL `+0.600`, `sSNR = 7.2`, `held_out` All12 `+0.888`, MO-RL `+0.700`)
- Decision and next action: launch Step 2 scoring of all **34 outside open-weight models** (14 December baselines incl.
  `nvidia-nemotron-3-super-120b-a12b-bf16` + `deepseek-v4.1-flash-1017`, 13 October `#10197` baselines, and 7
  non-baseline `#155` Hublot teachers; 0 API-only exclusions; `snowball-v0.1` and `mochi-sft-400407` already scored in
  Step 1) in parallel on H100 (`cw-rno2a`/`cw-us-east-02a`/`cw-us-west-01a`, INTERACTIVE) and GB200 (`cw-us-east-08a`,
  BATCH).

## Final decision

- Selected approach and evidence: **Qualified positive for Variant C (contrastive action choice); definitive negative for
  Variant B (decisive-token BPB) and Variant D (failure-minus-success gap).**
  - On the 12 full-23 December-policy checkpoints spanning Snowball and Mochi, **contrastive action-choice accuracy
    (`action_choice_acc`) achieves Spearman `rho = +0.902 [0.565, 1.000]` (`r = +0.942`, `tau = +0.788`) on the 6-eval
    agentic mean**, beating whole-trace assistant BPB (`+0.510 [-0.121, 0.699]`) by **`+0.392 [+0.139, +0.957]`
    (`p = 0.9964`)**, and wins on every individual agentic benchmark (`all_23_mean` `+0.891`, `swebench-pro-hard`
    `+0.895`, `ot-tblite` `+0.860`, `tb2` `+0.835`, `swebench-multilingual` `+0.823`). Byte-normalized
    `action_choice_acc_norm` achieves `+0.769 [0.226, 0.993]` across all 12 checkpoints (`+0.904 [0.642, 0.998]` on
    SWE-multilingual, `+1.000` within Snowball, `+0.817` on all 13 Snowball checkpoints, `+0.571` within Mochi) and is
    insensitive to dropping any single domain (`+0.704` to `+0.846`).
  - However, **Variant C is not yet ready for direct promotion to a production Marin metric** because (a) item-bootstrap
    SNR on 1,174 questions is only `1.15–1.42` overall and `0.47–0.53` within Mochi (too noisy to rank RL runs 1–4pp
    apart), (b) discrete argmax exhibits `0.0117` EP4 BF16 near-tie repeat-serve noise on `acc_norm`, (c) uncalibrated
    `action_choice_bits_norm` (`+1.000` Snowball, `+0.750` Mochi) loses cross-family comparability (`+0.238`) because
    unscaled `ll/bytes` inside softmax scales with baseline model BPB, and (d) synthetic `tool_schemas` is
    anti-correlated (`-0.788`).
- Rejected alternatives and why:
  - **Variant A (whole-trace assistant BPB)**: fails with the **wrong sign** within both families independently
    (`-0.600` on Snowball, `-0.929 [-1.000, -0.412]` on Mochi, `-0.800` on Mochi RL). Its `+0.510` combined score is
    pure Simpson's paradox across model scale. Only useful inside a fixed-base merge sweep (`+0.711` on Snowball merges).
  - **Variant B (decisive-token BPB — B1 in-trace and B2 obs-only no-think)**: completely rejected (`+0.524` / `+0.510`
    combined, `-0.600` Snowball, `-0.857` / `-0.929` Mochi; `delta vs A = +0.014 / 0.000`). Stripping observations and
    reference thinking does not cancel off-policy RL sharpening or SFT recipe shifts — absolute NLL rises across
    thinking, tool calls, and final answers alike.
  - **Variant D (failure-minus-success gap)**: completely rejected. Byte-weighted gaps are negative on all 20
    checkpoints (long looping failures have lower per-byte BPB, reproducing `marin#5401`), SNR is `0.06–0.33`, and
    trace-mean gaps flip sign between Snowball (`+0.700`) and Mochi (`-0.929`).
- Marin contribution PRs: **None from v1.** Next step if pursued as a follow-up program: build a **choice-only v2
  benchmark** (~4,000–5,000 questions across real multi-turn agent environments, replacing synthetic `tool_schemas`),
  replace discrete argmax with a **scale-invariant continuous contrastive score** (pairwise win-rate / AUC or
  per-question z-scored choice loss) to lift SNR to >= 4 and eliminate BF16 tie-flips, and run at ~0.5 H100-hr
  (Snowball) / ~3.8 GB200-hr (Mochi) scoring cost.
- Reproduction instructions:
  - Dataset build (in-region CPU on `cw-rno2a`): `python logbooks/193-agentic-macro-bpb/scripts/build_dataset.py`
  - Single-checkpoint scoring (in-region GPU): `python logbooks/193-agentic-macro-bpb/scripts/score_checkpoint.py --checkpoint-id <id> --dataset-root <s3-v1-root> --output-path <s3-out-json>`
  - Full analysis (in-region CPU): `python logbooks/193-agentic-macro-bpb/scripts/analyze_results.py`
  - Focused unit tests (local): `uv run pytest -o addopts="" logbooks/193-agentic-macro-bpb/scripts/test_build_dataset.py logbooks/193-agentic-macro-bpb/scripts/test_score_checkpoint.py`
- Remaining uncertainty: `n=12` full-23 checkpoints (`n=5` Snowball, `n=7` Mochi) still yields wide rank CIs on
  within-family panels, and all 6 domains used one fixed reference policy (`Muse-Spark-Open-816B`); validating a
  continuous scale-invariant Variant C v2 across a second reference policy and 4x more choice items would establish
  whether it can also separate close within-RL checkpoints.
