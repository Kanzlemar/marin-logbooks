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
status: completed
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
  - **Arm A (Head `o_proj` dampening):** Scale `o_proj` columns by `0.25` on the 16 active copying heads (`edit_armA_heads_top16_s025.json`) — patching (`/benfeuer/loopinterp-step4-patch-armA-v3`).
  - **Arm B (`router.bias` expert dampening):** Shift persistent FP32 `router.bias` by `-5.0` on the 14 ultra-specific verbatim-loop experts (`edit_armB_experts_top14_d5.json`) — patching (`/benfeuer/loopinterp-step4-patch-armB-v3`).

### 2026-12-29 02:10 UTC - Step 4a: Arm A backfire, Arm B null, and OV push-pull circuit discovery

- Question or hypothesis and reason for trying it: Test whether statically dampening the top-16 raw loop-attention heads (Arm A) or disabling the top-14 20×–106× loop-specific MoE experts (Arm B) suppresses strict loops under production BF16 CUDA-graph serving (`TP=1, DP=16, EP=16`). When early Arm A results showed a sharp *increase* in strict loops (`genomeqa` `76.25% -> 96.25%` with `74/77` short-period `P <= 64` dinucleotide stutters), inspect the OV circuit sign (`W_U W_O W_V W_E`) of all 1,152 heads in layers 24–47 to determine whether raw loop-attention ranking mixed positive copying heads with negative copy-suppression ("anti-copy brake") heads.
- Published source revision: `e2f45611ae1f7d6f65250c0fedfcb71b117ed742` (`codex/198-mochi-loop-interp`)
- Command or material configuration:
  - Checkpoint patcher (`scripts/step4_edit_checkpoint.py`): pure-Python in-region `s3fs.cp_file` + exact byte-slice safetensors BF16/F32 patcher (~4m15s per arm on 4-vCPU jobs `/benfeuer/loopinterp-step4-patch-arm{A-v3,B-v3,C,D}`). Earlier attempts failed on missing `boto3` (`v1`) and `copy_file` vs `cp_file` (`v2`).
  - Eval harness (`scripts/launch_step4_eval.py`): wraps Marin's `build_evaluation_batch` + `run_evaluation_group` on `cw-us-east-08a` (`BATCH`), production config `configs/Mochi-SFT2-step404731.yaml` (`FULL_AND_PIECEWISE` CUDA graphs ON, `splitting_ops` including `vllm::grug_moe_short_conv`, NCCL symm mem), December policy `marin_2026_12_10`, `--evals genomeqa,arc-agi-2,ifbench,gpqa-diamond --limit 80 --seed 0 --max-concurrent 4` = **560 paired trials per arm** (`80 genomeqa + 160 arc-agi-2 + 80 ifbench + 240 gpqa-diamond`).
  - OV sign audits: `/benfeuer/loopinterp-step4-ov-sign` (`scripts/step4_check_ov_sign.py`) on Arm A's 16 heads and `/benfeuer/loopinterp-step4-ov-scan-24-47` (`scripts/step4_scan_ov_24_47.py`) across all 1,152 heads in layers 24–47, measuring unembedding-projected OV token-copy margin (`ov_margin`), exact top-1 copy rate (`top1`), exact bottom-1 anti-copy rate (`bot1`), and `signed_eff = did_copy * out_norm * ov_margin`. Committed output: `logbooks/198-mochi-loop-interp/step4_ov_scan.json`.
- Result, including failure or restart:
  1. **Arm A backfired because raw attention mass is unsigned:** Among Arm A's 16 dampened heads, **`L46H01`** (#2 by unsigned `eff`, `out_norm = 9.19`) and global **`L35H01`** (`>2k = 0.219`, `tr(W_V W_O) = -5.274`) have **negative OV copying sign** — they attend to the repeated token at `offset = P - 1` specifically to *suppress* copying it. Scaling them down by `0.25×` removed the model's anti-copy brakes and drove `genomeqa` into immediate short-period `GTGTGT.../CGCGCG...` collapse.
  2. **Mochi's strict-loop circuit is a localized OV push-pull system centered in Layer 46 KV-group 0 (`L46H00–03`) plus global layers `L35` and `L43`:**

| Role | Head | Type | `did_copy` | `>2k` | `gate` (`Δgate`) | `out_norm` | `ov_margin` | `ov_top1` | `ov_bot1` | `signed_eff` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **+ Gas pedal (#1)** | `L46H02` | Local SW2048 | `+0.496` | `0.000` | `1.67` (**`+0.34`**) | `13.45` | `+0.1057` | **59.4%** | 0.4% | **`+0.7054`** |
| **+ Gas pedal (#2)** | `L46H03` | Local SW2048 | `+0.210` | `0.000` | `1.34` (`+0.06`) | `7.42` | `+0.1143` | **37.7%** | 0.0% | **`+0.1778`** |
| **+ Global gas (#3)** | `L43H00` | Global no-RoPE | `+0.048` | `+0.083` | `0.73` (`-0.05`) | `2.54` | `+0.0794` | **27.5%** | 1.6% | **`+0.0097`** |
| **− Anti-copy brake (#1)** | `L46H01` | Local SW2048 | `+0.269` | `0.000` | `1.52` (`+0.19`) | `9.19` | `-0.0178` | 7.2% | **15.8%** | **`-0.0440`** |
| **− Strongest anti-copy OV** | `L46H00` | Local SW2048 | `+0.113` | `0.000` | `0.83` (**`-0.30`**) | `3.25` | **`-0.1165`** | 0.0% | **65.0%** | **`-0.0426`** |
| **− Global brake (#3)** | `L35H01` | Global no-RoPE | `+0.176` | `+0.219` | `0.69` (`+0.04`) | `1.22` | `-0.0313` | 0.0% | 6.1% | **`-0.0067`** |
| *Other neg-OV brakes (closed)* | `L45H27` | Local SW2048 | `+0.008` | `0.000` | `0.97` (**`-0.35`**) | `1.66` | `-0.0843` | 0.0% | 33.4% | `-0.0012` |
| *Other neg-OV brakes (closed)* | `L40H27` | Local SW2048 | `+0.007` | `0.000` | `0.82` (**`-0.24`**) | `1.38` | `-0.0755` | 0.0% | 43.9% | `-0.0007` |
| *Other neg-OV brakes (closed)* | `L46H12` | Local SW2048 | `+0.011` | `0.000` | `0.85` (**`-0.46`**) | `3.96` | `-0.0169` | 0.0% | 1.6% | `-0.0007` |

  3. **Gate-asymmetry mechanism:** ~94% of the positive direct-logit copying drive across all 1,152 heads in layers 24–47 sits in just two local heads (`L46H02` and `L46H03`). Directly beside them in the exact same KV group (`L46H00`, `L46H01`) sit the primary copy-suppression brakes (`L46H00` puts the attended token at **rank 151,936 / bottom-1** of the vocabulary on **65.0%** of tokens). During strict loops, Mochi's own per-head `attn_gate` **opens** on the copying gas pedal (`L46H02`: `+0.34`) while **closing** across virtually every strong negative-OV brake head (`L46H00`: `-0.30`, `L45H27`: `-0.35`, `L40H27`: `-0.24`, `L46H12`: `-0.46`, `L38H16`: `-0.19`).
- Decision and next action: Launch two surgical OV-signed intervention arms on the exact same 560-trial paired evaluation suite:
  - **Arm C (`armC-brake-boost`, `0.13%` of heads, ZERO copying heads dampened):** Boost only the 3 OV-negative brakes (`L46H00 × 2.0`, `L46H01 × 1.5`, `L35H01 × 2.0`; `configs/edit_armC_brake_boost.json`).
  - **Arm D (`armD-pushpull-L46`, `0.26%` of heads):** Combine Arm C's 3-head brake boost with `0.5×` dampening on the 3 OV-positive gas pedals (`L46H02 × 0.5`, `L46H03 × 0.5`, `L43H00 × 0.5`; `configs/edit_armD_pushpull_L46.json`).

### 2026-12-29 05:39 UTC - Step 4b & Step 5 complete: 100%-sealed 5-arm causal matrix (2,800 trials) and causal vs. correlated synthesis

- Question or hypothesis and reason for trying it: Seal all 20 arm × benchmark cells (5 arms × 560 paired trials = 2,800 production evaluations), compute exact paired McNemar statistics across official scores, token-level strict loops, `#115` lexical strict loops, length stops, non-strict length stops (rambling proxy), restart-phrase density, and period buckets, and determine whether static OV-signed surgery removes strict loops without hurting normal benchmark scores (or whether a conditional gate is needed).
- Command or material configuration:
  - All 5 evaluation trees sealed 100% (`succeeded` across all 4 benchmarks each, 0 preemptions):
    - Arm 0: `/benfeuer/loopinterp-eval-arm0-baseline`
    - Arm A: `/benfeuer/loopinterp-eval-armA-heads-top16-s025`
    - Arm B: `/benfeuer/loopinterp-eval-armB-experts-top14-d5`
    - Arm C: `/benfeuer/loopinterp-eval-armC-brake-boost`
    - Arm D: `/benfeuer/loopinterp-eval-armD-pushpull-L46`
  - Final strict-sealed scorer: `/benfeuer/loopinterp-step4-final-score` (succeeded 6m49s, `scripts/step4_score_loops.py` without `--allow-incomplete`, verifying every `record.json` is sealed). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/step4_final_scores.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-interp%2Fevals%2Fv1%2Fstep4_final_scores.json)), committed locally at `logbooks/198-mochi-loop-interp/step4_final_scores.json`.
  - Attempted `#115` R9+G1 LLM judge validator (`/benfeuer/loopinterp-step4-r9-judge`, `scripts/step4_r9_judge.py`): failed at pod init (`Init:Error fetch-secrets`) because `secret/tasks/users/me/together` is not populated in OpenBao. Deterministic 100%-census `#115` lexical strict (`cheap_strict_115`, which agreed with the R9+G1 subtype judge at 92%–94% on Mochi SFT2 in `#115`), non-strict length-stop rate, and restart-phrase density (`restart_per_1k_tok`) were computed across all 2,800 sealed trials instead.
  - Temporary checkpoint cleanup: `/benfeuer/loopinterp-step4-cleanup` (`scripts/step4_cleanup_checkpoints.py --execute`) purged the temporary `.safetensors` shards (~4.28 TB across Arms A–D) while preserving `edit_manifest.json`, `config.json`, `model.safetensors.index.json`, all 20 sealed `evals/v1/` FineStore archives, and all Step 1–3 artifacts.
- External inputs and artifact references:
  - Eval FineStore root: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-interp%2Fevals%2Fv1))
  - Final sealed JSON: `logbooks/198-mochi-loop-interp/step4_final_scores.json`
- Result, including failure or restart:

#### 1. Sealed 4-Benchmark Macro Results (560 Paired Trials per Arm, 2,800 Total)

| Arm | Edited Components | Macro Primary Score | Macro Trial Score | Macro Exact Strict | Macro Runaway Strict | Macro `#115` Cheap Strict | Macro Length-Stop | Macro Non-Strict Len | Macro Restarts/1k | Paired Micro Score Δ (`W/L`, *p*) | Paired `#115` Strict `1→0` vs `0→1` (*p*) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Arm 0: Baseline** | None (`step-404731`) | **42.81%** | **42.03%** | 47.45% | **43.23%** | **45.05%** | **44.12%** | 0.16% | 1.84 | — | — |
| **Arm A: Unsigned Heads** | 16 heads (`0.69%`) `o_proj × 0.25` | **33.39%** (−9.42pp) | **33.39%** (−8.64pp) | 60.62% | **60.00%** (+16.77pp) | **61.09%** (+16.04pp) | **60.36%** | 0.00% | 1.93 | **−7.68pp** (`18W/61L`, *p* = 1.3e−6) | `19` vs `109` (*p* = 1.6e−16) — **BACKFIRED** |
| **Arm B: Loop Experts** | 14 experts (`0.076%`) `router.bias − 5.0` | **42.68%** (−0.13pp) | **41.51%** (−0.52pp) | 46.77% | **42.55%** (−0.68pp) | **43.49%** (−1.56pp) | **43.96%** | 0.31% | 1.81 | **+0.36pp** (`42W/40L`, *p* = 0.91) | `76` vs `64` (*p* = 0.35) — **NULL** |
| **Arm C: Pure Brake Boost** | **3** OV-neg brakes (`0.13%`), 0 gas cuts | **51.76%** (**+8.95pp**) | **50.52%** (**+8.49pp**) | 33.02% | **24.90%** (**−18.33pp**) | **25.78%** (**−19.27pp**) | **27.45%** | 0.62% | **1.74** | **+7.14pp** (`60W/20L`, *p* = 8.6e−6) | `132` vs `32` (*p* = 1.3e−15) |
| **Arm D: OV Push-Pull** | **6** heads (`0.26%`): 3 `+` × 0.5, 3 `−` × 1.5–2 | **53.38%** (**+10.57pp**) | **52.29%** (**+10.26pp**) | 30.89% | **22.14%** (**−21.09pp**) | **23.80%** (**−21.25pp**) | **24.74%** | 0.94% | **1.81** | **+8.93pp** (`70W/20L`, *p* = 1.1e−7) | `131` vs `23` (*p* = 1.5e−19) |

*(Macro Primary Score averages each benchmark's official Marin primary metric: `genomeqa_macro`, `arc-agi-2` pass-level `accuracy`, `ifbench` `strict_prompt_accuracy`, and `gpqa-diamond` `accuracy`. Runaway Strict = exact token-level strict loop that also hits length cap or `#115` cheap strict, separating genuine runaway loops from benign repeated ASCII grid rows on `arc-agi-2`.)*

#### 2. Per-Benchmark Breakdown (100% Sealed, `n = 80 / 160 / 80 / 240`)

| Benchmark | Arm | Official Primary | Mean Trial | Exact Strict | Runaway Strict | `#115` Cheap | Length-Stop | Non-Strict Len | Mean Tok (p50) | `P<=64` / `65–2k` / `>2k` | Paired vs Arm 0 (`Δscore`, `W/L`, `recov`, `collat`, `s→ramb`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`genomeqa`** (`n=80`) | Arm 0 | 16.25% | 16.25% | 76.25% | 76.25% | 78.75% | 78.75% | 0.00% | 53,103 (65,536) | `15 / 44 / 2` | — |
| | Arm A | 3.75% | 3.75% | 96.25% | 96.25% | 96.25% | 96.25% | 0.00% | 63,150 (65,536) | `74 / 3 / 0` | −12.50pp (`1W/11L`, *p*=6.4e−3), `recov 1/61`, `collat 11/13` |
| | Arm B | 16.25% | 16.25% | 77.50% | 77.50% | 78.75% | 78.75% | 0.00% | 52,779 (65,536) | `16 / 45 / 1` | +0.00pp (`8W/8L`, *p*=1.00), `s→c 12 vs c→s 13` |
| | **Arm C** | **40.00%** | **40.00%** | **41.25%** | **41.25%** | **45.00%** | **43.75%** | 0.00% | 32,429 (11,886) | `10 / 18 / 5` | **+23.75pp** (`23W/4L`, *p*=3.1e−4), `recov 22/61`, `collat 4/13`, `0` ramb |
| | **Arm D** | **43.75%** | **43.75%** | **38.75%** | **38.75%** | **40.00%** | **38.75%** | 0.00% | 30,360 (11,937) | `2 / 19 / 10` | **+27.50pp** (`24W/2L`, *p*=1.1e−5), `recov 21/61`, `collat 2/13`, `0` ramb |
| **`gpqa-diamond`** (`n=240`) | Arm 0 | 72.50% | 72.50% | 20.42% | 20.42% | 20.83% | 20.83% | 0.00% | 30,840 (2,812) | `1 / 33 / 15` | — |
| | Arm A | 65.42% | 65.42% | 32.50% | 32.50% | 32.50% | 32.08% | 0.00% | 44,354 (3,027) | `5 / 66 / 7` | −7.08pp (`12W/29L`, *p*=1.2e−2), `collat 29/174` |
| | Arm B | 74.17% | 74.17% | 19.58% | 19.58% | 19.58% | 19.58% | 0.00% | 30,474 (3,633) | `1 / 38 / 8` | +1.67pp (`19W/15L`, *p*=0.61), `s→c 22 vs c→s 20` |
| | **Arm C** | **79.58%** | **79.58%** | **10.83%** | **10.83%** | **11.25%** | **11.67%** | 0.00% | 21,215 (3,857) | `1 / 16 / 9` | **+7.08pp** (`22W/5L`, *p*=1.5e−3), `recov 20/49`, `collat 5/174`, `0` ramb |
| | **Arm D** | **82.92%** | **82.92%** | **9.17%** | **9.17%** | **10.83%** | **10.83%** | 0.00% | 20,385 (3,176) | `0 / 8 / 14` | **+10.42pp** (`31W/6L`, *p*=4.1e−5), `recov 22/49`, `collat 6/174`, `0` ramb |
| **`ifbench`** (`n=80`) | Arm 0 | 73.75% | 73.75% | 11.25% | 11.25% | 11.25% | 11.25% | 0.00% | 18,520 (3,133) | `2 / 7 / 0` | — |
| | Arm A | 63.75% | 63.75% | 17.50% | 17.50% | 21.25% | 18.75% | 0.00% | 27,596 (3,768) | `1 / 11 / 2` | −10.00pp (`4W/12L`, *p*=0.077), `collat 12/59` |
| | Arm B | 68.75% | 68.75% | 11.25% | 11.25% | 12.50% | 12.50% | 1.25% | 19,956 (2,931) | `1 / 8 / 0` | −5.00pp (`7W/11L`, *p*=0.48), `s→c 8 vs c→s 8` |
| | **Arm C** | **75.00%** | **75.00%** | **5.00%** | **5.00%** | **6.25%** | **6.25%** | 0.00% | 11,583 (3,273) | `0 / 2 / 2` | **+1.25pp** (`8W/7L`, *p*=1.00), `recov 6/9`, `collat 7/59`, `0` ramb |
| | **Arm D** | **76.25%** | **76.25%** | **3.75%** | **3.75%** | **5.00%** | **7.50%** | 2.50% | 13,582 (3,243) | `1 / 2 / 0` | **+2.50pp** (`10W/8L`, *p*=0.81), `recov 6/9`, `collat 8/59`, `0` ramb |
| **`arc-agi-2`** (`n=160`) | Arm 0 | 8.72% | 5.62% | 81.88% | 65.00% | 69.38% | 65.62% | 0.62% | 99,327 (122,516) | `32 / 62 / 37` | — |
| | Arm A | 0.62% | 0.62% | 96.25% | 93.75% | 94.38% | 94.38% | 0.00% | 118,759 (124,862) | `32 / 100 / 22` | −5.00pp (`1W/9L`, *p*=2.1e−2), `cheap 4 vs 44` (*p*=1.5e−9) |
| | Arm B | 11.53% | 6.88% | 78.75% | 61.88% | 63.12% | 65.00% | 0.00% | 97,720 (122,450) | `22 / 67 / 37` | +1.25pp (`8W/6L`, *p*=0.79), `cheap 34 vs 24` (*p*=0.24) |
| | **Arm C** | **12.46%** | **7.50%** | **75.00%** | **42.50%** | **40.62%** | **48.12%** | 2.50% | 87,231 (105,685) | `43 / 34 / 43` | **+1.88pp** (`7W/4L`, *p*=0.55), `cheap 63 vs 17` (*p*=2.3e−7), `3` ramb |
| | **Arm D** | **10.59%** | **6.25%** | **71.88%** | **36.88%** | **39.38%** | **41.88%** | 1.25% | 82,123 (76,292) | `48 / 33 / 34` | **+0.62pp** (`5W/4L`, *p*=1.00), `cheap 62 vs 14` (*p*=2.3e−8), `0` ramb |

#### 3. Causal vs. Correlated Synthesis

1. **CAUSAL — Layer 46 KV-group-0 OV Push-Pull Quartet (`L46H00–03`) + Global `L35H01` & `L43H00` (`0.13%–0.26%` of 2,304 heads):**
   - **Boosting just 3 OV-negative anti-copy brake heads (`Arm C`, 0.13% of heads, zero copying heads dampened)** cuts macro runaway strict loops by **42.4%** (`43.23% -> 24.90%`, `#115` cheap strict `132 -> 0` vs `32`, *p* = 1.3e−15), cuts length stops from `44.12% -> 27.45%`, and raises 4-benchmark macro primary score by **+8.95pp** (`42.81% -> 51.76%`, paired micro `+7.14pp`, `60W/20L`, *p* = 8.6e−6).
   - **Adding `0.5×` dampening on the 3 OV-positive copying gas pedals (`Arm D`, 0.26% of heads)** pushes macro runaway strict loops down by **48.8%** (`43.23% -> 22.14%`, `#115` cheap strict `131` vs `23`, *p* = 1.5e−19), raises 4-benchmark macro primary score by **+10.57pp** (`42.81% -> 53.38%`, paired micro `+8.93pp`, `70W/20L`, *p* = 1.1e−7), improves **every single benchmark** (`genomeqa` `16.25% -> 43.75%`, `gpqa-diamond` `72.50% -> 82.92%`, `ifbench` `73.75% -> 76.25%`, `arc-agi-2` `8.72% -> 10.59%`), recovers **50/250** baseline strict-loop failures into clean correct answers, incurs minimal collateral damage (`20/252 = 7.9%` overall; `6/174 = 3.4%` on `gpqa-diamond`), and produces **`0/250`** strict-to-non-strict length-stop conversions with slightly lower restart-phrase density (`1.84 -> 1.81` per 1k tokens).
   - **Local `SW=2048` vs. Global `P > 2048` architectural signature:** Across all 560 trials, Arm D slashed medium-period `P = 65..2048` loops by **58%** (`146 -> 62`; `gpqa-diamond` `33 -> 8`, `genomeqa` `44 -> 19`, `arc-agi-2` `62 -> 33`), whereas ultra-long-period `P > 2048` loops outside Layer 46's 2,048-token sliding window remained unchanged (`54 -> 58`, and rose `2 -> 10` on `genomeqa` as short/medium loops were blocked). Global no-RoPE brakes (`L35H00`, `L43H03`) and global gas pedals (`L35H02`, `L39H01`, `L43H00`) are the clean next target for the residual `P > 2048` tail.
2. **CORRELATED BUT CAUSALLY NULL — Top 14 Ultra-Specific (`20×–106×`) Verbatim-Loop MoE Experts (`Arm B`):**
   - Despite activating at 20×–106× baseline frequency across 12–13/13 benchmarks (`L29E342` `41.6×`, `L31E341` `64.5×`, `L33E225` `106.1×`, `L45E349` `31.8×`), completely suppressing all 14 via persistent FP32 `router.bias -= 5.0` produced **zero causal effect**: macro score `42.81% -> 42.68%` (paired `+0.36pp`, `42W/40L`, *p* = 0.91), strict loops `47.45% -> 46.77%` (`66` vs `60`, *p* = 0.66), `#115` cheap strict `45.05% -> 43.49%` (`76` vs `64`, *p* = 0.35). Those experts are **downstream passengers** responding to the already-repeating residual stream, not causal drivers.
3. **CORRELATED & DEAD — Grug `attn_gate`-Silenced Induction Heads:**
   - Top raw attention-mass induction heads (`L19H01/06`, `L07H11/13`, `L11H11`, `L06H37`, `L21H13/14`) are already shut off by Mochi's per-head `attn_gate` (`gate = 0.004–0.17`, `out_norm = 0.001–0.031`).
4. **NEGATIVE RESULT / ANTI-PATTERN — Unsigned Attention-Mass Dampening (`Arm A`):**
   - Scaling down top loop-attending heads without checking OV sign (`Arm A`) backfired dramatically (`−9.42pp` macro primary, `18W/61L`, *p* = 1.3e−6; runaway strict `43.23% -> 60.00%`, `#115` cheap strict `19` vs `109`, *p* = 1.6e−16) because it crippled negative-OV copy-suppression brakes (`L46H01`, `L35H01`).
5. **HIGHLY PREDICTIVE PRE-ONSET REPRESENTATION — Linear Residual Probes (Step 3):**
   - Confounder-audited linear probes on Mochi's own deep residual stream (`L43–L45`) predict strict-loop onset 128–256 tokens in advance on unseen benchmarks with `AUC = 0.938–0.983` (both in `<think>`) and `0.972–1.000` even before the prototype block begins (where next-token entropy is `0.520` chance), with `pre_far` at exact `0.522` chance.
6. **Why conditional intervention was not required here:**
   - The original plan called for conditional intervention *if static edits hurt normal scores*. Because static 6-head OV push-pull (`Arm D`) and 3-head brake boost (`Arm C`) **improved scores on all 4 benchmarks** — including low-loop benchmarks (`gpqa-diamond` `+10.42pp`, `ifbench` `+2.50pp`) — while keeping production vLLM BF16 `FULL_AND_PIECEWISE` CUDA graphs 100% unmodified at zero runtime overhead, a conditional gate is unnecessary to preserve baseline capability.
- Limitations & open follow-ups:
  - **23-benchmark generalization check:** Evaluated 4 programmatically-graded benchmarks (`560` trials/arm = `2,800` total); full 23-benchmark December policy (including coding/agentic families and LLM-judged benchmarks) should be run before promoting Arm D/C into a default checkpoint.
  - **LLM judge validation:** OpenBao `secret/tasks/users/me/together` was unavailable in-cluster for the `#115` R9+G1 `GLM-5.3-Flash` judge; paraphrased-rambling absence is established via 100%-census non-strict length-stop rate (`0/250` conversions on Arm D) and `#115` restart-phrase density (`1.84 -> 1.81`/1k tok), not direct R9+G1 verdicts.
  - **Residual `P > 2048` tail & RL/SFT origin:** Testing a second-generation global-layer brake boost (`L35H00/01`, `L43H03`) alongside `L46H00–03` could address the remaining `P > 2048` loops; inspecting `attn_gate` weights across SFT1, SFT2, and Big Mochi RL-200 can reveal whether RL naturally learns to reopen `L46H00` and dampen `L46H02`.

## Final decision

- **Selected finding & intervention:** Mochi SFT2's strict verbatim loops are causally driven by an **OV push-pull attention circuit in Layer 46 KV-group 0 (`L46H02/03` positive copying gas pedals vs. `L46H00/01` negative anti-copy brakes) plus global `L35H01` and `L43H00`**, compounded by Mochi's own per-head `attn_gate` closing on anti-copy brakes (`-0.19` to `-0.46`) while opening on `L46H02` (`+0.34`) during loops.
- **Best static checkpoint surgery (zero runtime cost, CUDA graphs ON):** **Arm D (6-head OV-signed push-pull, `0.26%` of heads: `L46H02/03, L43H00 × 0.5`; `L46H00, L35H01 × 2.0`; `L46H01 × 1.5`)** cuts macro runaway strict loops nearly in half (`43.23% -> 22.14%`, `#115` cheap strict `45.05% -> 23.80%`, McNemar *p* = 1.5e−19), cuts length stops `44.12% -> 24.74%`, produces **`0/250`** strict-to-non-strict length-stop conversions, and boosts 4-benchmark macro official primary score by **`+10.57pp`** (`42.81% -> 53.38%`, paired micro `+8.93pp`, `70W/20L`, *p* = 1.1e−7) with gains on every benchmark (`genomeqa +27.50pp`, `gpqa-diamond +10.42pp`, `ifbench +2.50pp`, `arc-agi-2 +1.87pp` primary). **Arm C (3-head pure brake boost, `0.13%` of heads, zero gas cuts)** achieves ~85% of the gain (`+8.95pp` macro primary, `#115` cheap strict `-19.27pp`, *p* = 1.3e−15), proving brake restoration alone is causally sufficient.
- **Rejected alternatives:**
  - *Disabling the 14 20×–106× loop-specific MoE experts (`Arm B`):* Causally null (`+0.36pp`, *p* = 0.91; strict `66` vs `60`, *p* = 0.66) — correlated downstream passengers.
  - *Unsigned dampening of top-16 loop-attention heads (`Arm A`):* Severely harmful (`−9.42pp` macro primary; runaway strict `+16.77pp`, *p* = 1.6e−16) — cuts anti-copy brakes alongside copying heads.
  - *Conditional runtime intervention:* Deferred as unnecessary to protect baseline scores, since static OV-signed edits improved scores on all 4 benchmarks.
- **Marin contribution PRs:** None yet (research program complete; ready for full 23-benchmark validation or weight-surgery / training-time `attn_gate` regularization follow-up if promoted).

### 2026-12-29 12:38 UTC - Arm D rebuild, production spot-check, and private Hugging Face release

- Question or hypothesis and reason for trying it: Rebuild the winning **Arm D (`armD-pushpull-L46`)** BF16 checkpoint on `cw-us-east-08a` S3 from `step-404731/hf`, verify exact tensor norms and shard parity, spot-check reproduction on production BF16 CUDA-graph vLLM, and publish it to a private `open-athena` Hugging Face repository (OpenMDW-1.1) for downstream MXFP8 + DSpark and full 23-benchmark evaluation.
- Command or material configuration:
  - Rebuild: `/benfeuer/loopinterp-step4-rebuild-armD` (succeeded 6m12s, `scripts/step4_edit_checkpoint.py`, config `configs/edit_armD_pushpull_L46.json` @ `46631050673`).
  - Reproduction spot-check: `/benfeuer/loopinterp-eval-armD-rebuild-spotcheck` (succeeded, 8 `genomeqa` items, `seed=0`, production BF16 `TP=1, DP=16, EP=16`, `FULL_AND_PIECEWISE` CUDA graphs ON) + `/benfeuer/loopinterp-step5-score-spotcheck` (succeeded).
  - Private HF upload & card verification: `/benfeuer/loopinterp-step5-hf-upload-armD` (succeeded 38m45s, 25 verified batches of ≤8 shards) + `/benfeuer/loopinterp-step5-hf-card-armD` (succeeded 47s, `--update-card-only` setting canonical public write-up link `https://public.applets.marina.oa.dev/a/7eb9e4a1-f90f-49e9-9f05-ecd90857713b/`), running `scripts/step5_upload_hf_arm.py` with `--secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write`.
- External inputs and artifact references:
  - Private Hugging Face repo: `https://huggingface.co/open-athena/Marin-Mochi-535B-A23B-SFT2-step404731-loopfix-armD` (pinned revision `8f92b63fda99318d34fe9f04b13be548397ba42d`, `private: true`, OpenMDW-1.1 `LICENSE` SHA-256 `2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df`).
  - Rebuilt S3 checkpoint: `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/checkpoints/armD-pushpull-L46` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fexperiments%2Fmochi-loop-interp%2Fcheckpoints%2FarmD-pushpull-L46)).
  - Canonical public research write-up: `https://public.applets.marina.oa.dev/a/7eb9e4a1-f90f-49e9-9f05-ecd90857713b/`.
- Result, including failure or restart:
  - **Patch & shard verification:** Only **3 of 193 `.safetensors` shards** modified (`model-00141-of-00193.safetensors`, `model-00173-of-00193.safetensors`, `model-00185-of-00193.safetensors` for layers 35, 43, and 46 `self_attn.o_proj.weight`); all 190 untouched shards (including all 144 routed-expert shards) server-side copied verbatim from `step-404731/hf`. Exact BF16 column norm ratios verified (`L46H02` `6.8826 -> 3.4413`, `L46H03` `6.5142 -> 3.2571`, `L46H00` `6.2993 -> 12.5986`, `L46H01` `6.2538 -> 9.3805`, plus `L35H01 ×2.0` and `L43H00 ×0.5`).
  - **Production BF16 CUDA-graph spot-check (`genomeqa`, `n = 8`, `seed = 0`):** Accuracy **`50.0%` (`4/8`)**, strict / runaway / `#115` lexical / length-stop **`37.5%` (`3/8`, all `P=65..2048`, `0` short `P<=64`)**, **`0.0%`** non-strict length-stops, mean length **`27,961` tokens** (p50 `8,307`) — closely reproducing the sealed 80-item Arm D run (`43.75%` score, `38.75%` strict, `30,360` mean tokens) vs. baseline (`16.25%` score, `76.25%` strict).
  - **Hub verification:** All 193 shard LFS SHA-256s, `generation_config.json` (`do_sample: true`, `temperature: 0.6`, `top_p: 0.95`, `eos_token_id: [128001, 128008, 128009]`), `README.md` (OpenMDW-1.1 metadata + research-artifact warning + responsible-use notice + canonical `7eb9e4a1` write-up URL), `LICENSE`, and `private: true` verified by re-download from revision `8f92b63fda99318d34fe9f04b13be548397ba42d`.
