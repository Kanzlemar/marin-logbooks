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

### 2026-12-28 22:01 UTC - Step 1 complete: frozen matched Mochi SFT2 trace set (`v1`)

- Question or hypothesis and reason for trying it: Build a balanced, benchmark- and length-matched corpus of exact verbatim strict-loop traces and non-loop controls (plus pure rambling controls) for Mochi SFT2 (`step-404731`) with exact token-level onset and primitive-period annotations.
- Published source revision: `f1f0f6b6ca2` (`codex/198-mochi-loop-interp`)
- Command or material configuration: Iris CPU job `/benfeuer/loopinterp-step1-traces-v2` on `cw-us-east-08a` (`BATCH` priority, 12 vCPU / 48 GB RAM, 5m45s wall time) running `logbooks/198-mochi-loop-interp/scripts/step1_build_trace_set.py` across 15 canonical Mochi SFT2 December-policy chat benchmarks (exact stride-1 64-bit hash + vectorized `arr[P:] == arr[:-P]` primitive-period detector, requiring `run_len >= max(3*P, 64)`). First attempt (`/benfeuer/loopinterp-step1-traces-v1`) failed immediately because the `#115` stage2 verdicts object was not present at `s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage2/verdicts_mochi_sft2.jsonl.gz`; v2 made stage2 verdicts optional and used exact token-level detection directly on the canonical FineStore eval archives.
- External inputs and artifact references:
  - Frozen trace set: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v1/trace_set.jsonl.gz` (8.15 MB gz; uncompressed SHA-256 `c11047b0efccca1701d44e34bb0d89a1f8faf70b750108fe5f6c6f51e6f1972d`)
  - Manifest: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v1/manifest.json` (copied locally at `logbooks/198-mochi-loop-interp/step1_manifest.json`)
  - Intervention prompt bank: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v1/prompts_for_intervention.jsonl.gz`
- Result, including failure or restart:
  - **430 frozen traces** (5.23M total eval tokens): **199 matched pairs** (150 train pairs across 11 benchmarks + 49 held-out validation pairs across 4 benchmarks: `gpqa-diamond`, `ifbench`, `imo-proofbench`, `pdbthink`) + **32 rambling-loop traces**.
  - Tight length matching: strict `eval_len` p10/p50/p90 = `[2536, 10924, 22390]` vs. control `eval_len` = `[2515, 9856, 21921]`.
  - Period distribution across selected strict loops (`p10/p50/p90 = [12, 234, 2166]`): `p_1_16`: 25, `p_17_64`: 35, `p_65_256`: 45, `p_257_2048`: 68, **`p_gt_2048`: 26**.
  - Full-scan census across the 15 benchmarks found **1,658 exact verbatim strict loops**; notably, a large fraction have `P > 2048` (`arc-agi-2` 98/261, `imo-answerbench` 50/199, `livecodebench` 35/114, `supergpqa-2500` 44/294, `gpqa-diamond` 24/117 — e.g. `arc-agi-2_pair_004` repeats a `P=3064`-token block 36.7× verbatim for 112,543 tokens).
- Interpretation and limitations:
  - Because Mochi's 36 local layers have a hard 2,048-token sliding window, **periods `P > 2048` cannot be copied by local layers at all** — they provide a natural architectural test isolating the 12 global no-RoPE layers (`3, 7, ..., 47`).
  - All 15 chat benchmarks stored text rather than `rolloutengine` token IDs in `result_blob`, so tokens were reconstructed via the exact SFT2 checkpoint tokenizer and chat template (`enable_thinking=True`).
- Decision and next action: Step 2 — launch 4× `gb200-4x` (16 GB200 GPUs, NVLink-domain coscheduled, `BATCH` priority, `TP=1, PP=1, CP=1, EP=16`, BF16, `torch.no_grad()`) teacher-forced Megatron forward pass over all 430 frozen traces.

## Final decision

- Pending.
