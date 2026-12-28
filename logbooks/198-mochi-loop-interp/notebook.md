---
title: "Find and dampen Mochi SFT2's internal strict-loop mechanism"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/198"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/77"
  - "https://github.com/marin-community/marin-logbooks/issues/103"
  - "https://github.com/marin-community/marin-logbooks/issues/105"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/181"
research_branch: "codex/198-mochi-loop-interp"
marin_base_revision: "878c0e8b513c08656fdacd57c54f5861cdd81f61"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Find and dampen Mochi SFT2's internal strict-loop mechanism

## Question and decision criteria

- Goal and why it matters: Identify which internal components of Mochi SFT2 (`step-404731`, 535B-A23B Grug MoE with ShortConv) activate when a strict (verbatim) repetition loop begins—specifically attention heads, per-head attention output gates, MoE experts, and residual-stream directions—and test whether scaling down or biasing against the top implicated components cuts strict-loop rates on loop-prone prompts without degrading benchmark scores.
- Baseline and alternatives:
  - Baseline: Mochi SFT2 (`step-404731`, BF16 schema-3 export at `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf`), which exhibits 32.0% macro any-loop rate (22.0% strict, 10.0% rambling) across the 23 December-policy benchmarks in the #115 audit.
  - Prior work checked:
    - `#103` (`benfeuer/mochi-loop-judge-sae`, tag `loop-judge-final-20261202`): trained SAEs and probes on external reader models (Gemma-4-26B-A4B, GLM-5.3-Flash) reading Mochi traces (probe AUC ~0.80–0.85, SAE post-filter failed bar, R9+G1 LLM judge won).
    - `#105`: proposed a 1–3 layer monitoring probe on Mochi's own trainer logprob forward in `DESIGN.md`, kept "bounded activation hooks" in Open Gates, and sealed on 2026-12-26 without ever running the trainer probe.
    - `#77`: Dr. Doom FTPO on Mochi did not help.
    - `#115` (`115-mochi-loop-audit` @ `4d6609db2`): per-trial cheap strict-loop signals and stratified R9+G1 + subtype LLM judge labels across 6 checkpoints × 23 benchmarks.
  - Candidate interventions:
    1. Static checkpoint edits preserving production vLLM serving (TP1/DP16/EP16, BF16, `FULL_AND_PIECEWISE` CUDA graphs): scaling top-k loop-head `o_proj` columns or shifting persistent FP32 `router.bias` against loop-specific experts.
    2. Conditional intervention (dampen only when a cheap lexical or internal-probe detector fires) if static edits hurt normal benchmark scores.
- Evidence needed to choose:
  - Clear ranking of attention heads (exact mass at `offset = loop period` via `q`, `k`, and exact FlashAttention `lse`, plus `attn_gate`) and MoE experts (routing shift across onset vs. matched controls).
  - Out-of-benchmark held-out validation AUC for per-layer linear probes predicting "strict loop starts within N tokens".
  - Causal generation evaluation on loop-prone prompts measuring strict loop rate, rambling loop rate (same deterministic detectors and R9+G1 + subtype judge as #115), and benchmark score delta vs. unmodified Mochi SFT2.
- Constraints and unresolved questions:
  - Compute: GB200 on `cw-us-east-08a` at `BATCH` priority, job prefix `/benfeuer/loopinterp-`.
  - Serving: keep production TP1/DP16/EP16 BF16 settings; never use `--enforce-eager`.
  - Storage: read traces and checkpoints in-region on S3; no bulk S3 reads from Mac.

## Baseline

- Date: 2026-12-28
- Published source revision: `878c0e8b513c08656fdacd57c54f5861cdd81f61` (Marin `main`)
- Configuration, command, and external inputs:
  - Checkpoint: `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf`
  - Architecture: 48 layers (36 local sliding-window 2048 half-RoPE with 12 KV heads + 12 global no-RoPE full causal at layers `3,7,...,47` with 6 KV heads and `log_scaling_n_floor=65536`), 48 query heads (`head_dim=128`, `hidden_dim=6144`), ShortConv (`kernel=4` at `k, attn, mlp`), XSA, per-head `attn_gate`, 384 routed experts (`top_k=8`, `latent_dim=3072`) + 2 shared experts, persistent FP32 `router.bias`.
  - Source eval traces: `s3://marin-us-east-02a/marin/evals` and `#115` audit stage1/stage2 outputs under `s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/`.
- Result and evidence: Mochi SFT2 baseline strict-loop rates from #115 audit (`per_family_metrics.csv`): 22.0% macro strict (18.5% lexically confirmed), highest on `genomeqa` (84.4% strict / 77.7% lex), `arc-agi-2` (65.4% / 61.4%), `frontierscience-research` (36.1%), `pdbthink` (33.1%), `frontierscience-olympiad` (32.0%), `multichallenge` (28.2%), `imo-proofbench` (23.1%), `ifbench` (22.3%), `supergpqa-2500` (21.4%), `imo-answerbench` (19.1%), `gpqa-diamond` (18.9%).
- Limitations: Forward-pass stack must use Megatron (`GrugMoeBridge` / `GrugGPTModel`) because eager `GrugMoeModel` rejects the Hero architecture.

## Entries

### 2026-12-28 21:48 UTC - Program setup and prior-work audit

- Question or hypothesis and reason for trying it: Confirm prior work status (#103, #105, #77, #115), Mochi SFT2 architecture and serving geometry, and select the forward-pass instrumentation stack before launching compute.
- Published source revision: `878c0e8b513c08656fdacd57c54f5861cdd81f61`
- Result, including failure or restart: Confirmed `#105` trainer probe never ran; confirmed `GrugMoeBridge` + `GrugGPTModel` in `vendor/skyrl/skyrl-train/skyrl_train/models/grug_megatron.py` supports Mochi Hero BF16 checkpoints directly on GB200; confirmed `cw-us-east-08a` is reachable via `--cluster=marin` with 235+ GB200s in SCAVENGER available for BATCH preemption.
- Decision and next action: Step 1 — run an in-region CPU job to build and freeze the matched Mochi SFT2 strict-loop + non-loop control trace set with exact token-level loop onset and period annotations.

## Final decision

- Pending.
