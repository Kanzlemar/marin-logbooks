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
- Decision and next action: Step 2 — launch 4× `gb200-4x` (16 GB200 GPUs, NVLink-domain coscheduled, `BATCH` priority, `TP=1, PP=1, CP=1, EP=16`, BF16, `torch.no_grad()`) teacher-forced Megatron forward pass over the frozen trace set.

### 2026-12-28 22:42 UTC - Step 1 `v2` fix & Step 2 complete: teacher-forced Megatron forward pass on 16× GB200

- Question or hypothesis and reason for trying it: Run exact BF16 teacher-forced forward passes over the entire matched trace set on Mochi SFT2 (`step-404731`) to record exact per-head attention mass at `offset = P - 1`, `P`, harmonics, and distance-matched control offsets (via `q`, `k`, and exact FlashAttention `lse`), per-head Grug `attn_gate` and post-gate output norm, per-layer 384-expert MoE routing histograms, LM-head next-token logprob/entropy, and pooled residual activations across 16 layers.
- Published source revision: `c02f87a9df8` (`codex/198-mochi-loop-interp`)
- Command or material configuration:
  - Step 1 `v2` rebuild (`/benfeuer/loopinterp-step1-traces-v3`, succeeded 6m44s): fixed Transformers 5.x `BatchEncoding` handling in `step1_build_trace_set.py` (earlier `v1` serialized dict keys when `apply_chat_template(..., tokenize=True)` returned a `BatchEncoding` rather than a plain `dict`). Produced **372 frozen traces** (4.94M eval tokens): **170 matched pairs** (**135 train** across 10 benchmarks + **35 held-out val** across `gpqa-diamond` [14], `ifbench` [14], `imo-proofbench` [7]) + **32 rambling-loop controls**. Strict vs. control `eval_len` p10/p50/p90 = `[3557, 11649, 22941]` vs. `[3307, 11336, 22238]`; periods `p_1_16`: 24, `p_17_64`: 27, `p_65_256`: 35, `p_257_2048`: 62, `p_gt_2048`: 22.
  - Step 2 forward (`/benfeuer/loopinterp-step2-forward-v4`, succeeded 5m52s, 0 preemptions): 4× `gb200-4x` (16 GB200 GPUs, `nvlink.domain` coscheduled, `cw-us-east-08a`, `BATCH`, `TP=1, PP=1, CP=1, EP=16`, BF16, `torch.no_grad()`). Earlier attempts caught and fixed: v1 Gloo loopback binding (fixed via pure-Python `SIOCGIFADDR` interface resolution in `step2_node_entry.py`), v2 stale S3 rendezvous across BATCH preemption + `880GB` RAM filter (fixed via attempt-scoped rendezvous URI + `700GB` host request), and v3 `BatchEncoding` prompt IDs in `traces/v1` (fixed by `traces/v2`). Model streamed from S3 in 103.3s (86.2 GiB/GPU weights, 122.0 GiB peak HBM at `S = 24,576`).
- External inputs and artifact references:
  - Frozen `v2` traces: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2/trace_set.jsonl.gz` (uncompressed SHA-256 `004d22622192103e63c9f7844408033285ab7c8e4f9f09303cb749d756068435`) and `manifest.json` (`logbooks/198-mochi-loop-interp/step1_manifest_v2.json`).
  - Step 2 activations: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2/` (`attn_and_router_v1.npz` [220.4 MB], `residuals_v1.npz` [401.8 MB], `meta.json`).
- Decision and next action: Step 3 — rank all 2,304 attention heads and 18,432 routed experts by paired DiD specificity and fit out-of-benchmark linear probes with confounder audits.

### 2026-12-28 23:10 UTC - Step 3 complete: head/expert circuit ranking, Grug `attn_gate` dead-head finding, and confounder-audited onset probes

- Question or hypothesis and reason for trying it: Rank all 2,304 heads and 18,432 experts by loop specificity (`(strict_inloop - strict_prefar) - (ctrl_inloop - ctrl_prefar)`), check cross-benchmark train-vs-val rank stability, test per-layer linear probes for loop prediction on held-out benchmarks (`gpqa-diamond`, `ifbench`, `imo-proofbench`), and audit potential confounders (`pre_far` topic/length match, prototype-window overlap, and `</think>` closure timing).
- Command or material configuration:
  - `/benfeuer/loopinterp-step3-analyze-v1` (succeeded 3m05s, `scripts/step3_analyze.py`)
  - `/benfeuer/loopinterp-step3-audit-v2` (succeeded, `scripts/step3_audit_confounders.py`)
  - `/benfeuer/loopinterp-step3-think-check` (succeeded, `scripts/step3_probe_think_check.py`)
- External inputs and artifact references:
  - Full S3 report & probe vectors: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/analysis/v2/` (`step3_report.json`, `probe_directions_v1.npz`).
  - Committed local summaries: `step3_summary.json`, `step3_audit.json`, `step3_think_check.json`.
- Result, including failure or restart:
  1. **Cross-benchmark rank generalization (10 train vs. 3 held-out val benchmarks):** Spearman `ρ = 0.7824` (`p = 0.0`) across all 2,304 heads for exact-copy mass DiD, `ρ = 0.8983` for `attn_gate` DiD, and `ρ = 0.3356` (`p = 0.0`) across all 18,432 experts for routing-frequency DiD.
  2. **LM-head deterministic lock-in vs. router entropy:** Strict loops match controls at `pre_far` (`lp = -0.1533 vs -0.1590`, `ent = 0.2390 vs 0.2461`), drop sharply at `onset_1st` (`lp = -0.0221`, `ent = 0.0498`), and lock in at `in_loop` (`lp = -0.0020`, `ent = 0.0044`, >99.8% deterministic, vs. control `-0.1232 / 0.1918` and rambling `-0.0978 / 0.1619`). Meanwhile mean router entropy *increases* slightly in strict loops (`4.16 -> 4.52` vs. control `4.11 -> 4.19`) even as specific loop experts spike dramatically.
  3. **Attention head circuit (pure induction copying at `offset = P - 1`; `offset = P` is `~0.000`) & Grug `attn_gate` dead-head discovery:**
     - **Dead / gated-off induction heads:** Several heads with top raw copy-attention mass (`L19H01` `+0.332`, `L19H06` `+0.310`, `L07H13` `+0.287`, `L07H11` `+0.278`, `L21H13` `+0.237`, `L06H37` `+0.220`, `L11H11` `+0.212`, `L21H14` `+0.207`) are **already shut off by Mochi's own `attn_gate`** (`gate = 0.004–0.174`, post-gate `out_norm = 0.001–0.031`). Ranking by raw attention mass alone would mis-target dead heads.
     - **Active high-output copying circuit (16 heads = 0.69% of 2,304, all 13/13 benchmarks positive):**
       - *Local Layer 46 copying trio* (KV group 0, massive output norm, `attn_gate` actively OPENS during loops; drives `P <= 2048`): `L46H02` (`DiD=+0.496`, `P<=64: +0.684`, `gate=1.67 [+0.34]`, `out_norm=13.45`, `eff=6.67`, `t=21.9`), `L46H01` (`+0.269`, `gate=1.52 [+0.19]`, `norm=9.19`, `eff=2.47`, `t=18.4`), `L46H03` (`+0.210`, `gate=1.34 [+0.06]`, `norm=7.42`, `eff=1.56`, `t=16.3`).
       - *Global no-RoPE copying backbone* (drives ALL periods including `P > 2048`): `L43H09` (`>2k=+0.311`, `norm=6.16`, `eff=1.32`, `t=22.9`), `L35H06` (`>2k=+0.408`, `gate=0.84 [+0.15]`, `norm=1.98`, `eff=0.72`, `t=28.6`), `L43H35` (`>2k=+0.187`, `norm=5.01`, `eff=0.62`, `t=19.8`), `L35H02` (`>2k=+0.347`, `gate=0.85 [+0.15]`, `norm=1.81`, `eff=0.46`, `t=27.0`), `L39H40` (`>2k=+0.189`, `norm=3.54`, `eff=0.43`, `t=20.2`), `L43H13/08/14` (`eff=0.39–0.40`), `L39H47` (`eff=0.35`, `gate +0.19`), `L27H38` (`>2k=+0.414`, `t=29.3`), `L35H01` (`>2k=+0.219`, `t=27.4`), `L27H33` (`>2k=+0.257`, `t=27.0`), `L27H32` (`>2k=+0.219`, `t=31.2`).
  4. **14 ultra-specific verbatim-loop MoE experts (`0.076%` of 18,432; `< 1.9%` control freq, `20×–106×` enriched, `0–6%` rambling, 12–13/13 benchmarks):**
     `L29E342` (`35.2% vs 0.84%`, **41.6×**, `t=28.9`, already `+0.263` at `onset_1st`), `L31E341` (`21.7% vs 0.33%`, **64.5×**, `0.0%` ramb, `t=23.1`), `L30E224` (`31.5% vs 0.97%`, **32.1×**, `t=19.9`), `L32E123` (`37.7% vs 1.88%`, **20.0×**, `0.0%` ramb, `t=18.2`), `L26E111` (`22.4% vs 0.48%`, **45.9×**, `0.0%` ramb, `t=16.3`), `L31E139` (`17.5% vs 0.56%`, **30.7×**, `t=15.4`), `L45E349` (`33.8% vs 1.05%`, **31.8×**, `t=15.1` — immediately preceding the L46 copying trio), `L27E291` (`31.3×`), `L28E138` (`22.1×`, `0.0%` ramb), `L31E063` (`21.9×`, `0.0%` ramb), `L33E225` (`15.2% vs 0.13%`, **106.1×**, `t=12.9`), `L30E086` (`21.4×`), `L27E244` (`27.9×`, `0.0%` ramb), `L34E378` (`28.1×`).
  5. **Held-out benchmark linear probes & confounder audit:**
     - Full held-out validation (`n = 35` pairs across `gpqa-diamond`, `ifbench`, `imo-proofbench`): `onset_within_256` (`L43`) `AUC = 0.9829 [0.947, 1.0]`, `onset_within_128` (`L44`) `0.9976`, `onset_within_64` (`L31`) `0.9984`, `at_onset_1st` (`L31`) `1.0000`, `in_loop` (`L27`) `1.0000`.
     - **Confounder checks:**
       - *Topic/length leakage (`pre_far`):* `AUC = 0.6098 [0.478, 0.739]` overall, and **`0.5217 [0.335, 0.682]`** when restricting to pairs where both traces are still inside `<think>` (exact chance).
       - *`</think>` closure confounder:* 28.2% of controls vs. 21.8% of strict traces closed `</think>` before `pre_256`. Restricting strictly to pairs where **both traces are still inside `<think>`** (`80 train / 23 val` pairs): `pre_far = 0.5217`, **`pre_256 = 0.9376 [0.843, 1.0]` (`L43`)**, **`pre_128 = 0.9830 [0.948, 1.0]` (`L44`)**, **`pre_64 = 1.0000` (`L31`)**, **`onset_1st = 1.0000` (`L31`)**, **`in_loop = 1.0000` (`L27`)**.
       - *Prototype overlap confounder:* On `pre_256` restricted strictly to `P <= 128` (where `[onset - 256, onset - 128)` ends **before the first prototype block `[onset - P, onset)` even starts**), next-token entropy has **zero signal** (`neg_ent_AUC = 0.5200`, strict `ent = 0.250` vs. ctrl `0.195`), yet deep residual probes still reach **`AUC = 1.0000` (`L43–L44`, `n_va=10`)** overall and **`0.9722 [0.875, 1.0]` (`L45`, `n_va=6`)** when also restricted to both-in-`<think>`.
       - *Within-strict temporal vs. within-control negative control:* `within_strict (onset_1st vs pre_far)` reaches `L43 = 0.9902 [0.975, 1.0]` (and `pre_128 [P<=64]` `L46 = 0.9688 [0.873, 1.0]`), whereas `within_ctrl (onset_1st vs pre_far, in-<think>)` is only `L43 = 0.6654` (best `L11 = 0.7127`).
       - *Strict vs. rambling (both stuck in `<think>` to length cap):* `pre_far` `L43 = 0.5571`, `pre_256` `L46 = 0.8018`, `onset_1st` **`L35 = 0.9607 [0.887, 1.0]`**, `in_loop` **`L35 = 1.0000 [1.0, 1.0]`**.
- Decision and next action: Step 4 — run paired causal generation interventions on production BF16 vLLM (`TP1/DP16/EP16`, `FULL_AND_PIECEWISE` CUDA graphs, `cw-us-east-08a`, `BATCH`, `limit=80`, `seed=0`) across 4 programmatically-graded December-policy benchmarks (`genomeqa`, `arc-agi-2`, `ifbench`, `gpqa-diamond`):
  - **Arm 0 (Baseline Control):** Unmodified Mochi SFT2 (`step-404731`) — launched (`/benfeuer/loopinterp-eval-arm0-baseline`).
  - **Arm A (Head `o_proj` dampening):** Scale `o_proj` columns by `0.25` on the 16 active copying heads (`edit_armA_heads_top16_s025.json`) — patching (`/benfeuer/loopinterp-step4-patch-armA-v2`).
  - **Arm B (`router.bias` expert dampening):** Shift persistent FP32 `router.bias` by `-5.0` on the 14 ultra-specific verbatim-loop experts (`edit_armB_experts_top14_d5.json`) — patching (`/benfeuer/loopinterp-step4-patch-armB-v2`).

## Final decision

- Pending.
