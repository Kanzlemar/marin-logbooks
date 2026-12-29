---
title: "Push Mochi SFT2 looping below Arm D: long, short, and residual loops"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/77"
research_branch: "codex/203-mochi-loop-v2"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Push Mochi SFT2 looping below Arm D: long, short, and residual loops

## Question and decision criteria

- Goal and why it matters: Follow up on `#198` (`Arm D`, 6-head static attention rescaling that cut Mochi SFT2 runaway verbatim loops from `43.2% -> 22.1%` and raised the 4-benchmark average score `+10.6` points to `53.4%`) to diagnose and reduce the remaining 171 exact-repeat items across three distinct buckets:
  1. **Long loops (period > 2,048 tokens):** `54 -> 58` items under Arm D, outside Layer 46's 2,048-token sliding window and therefore governed by the 12 global no-RoPE layers (`3, 7, ..., 47`).
  2. **Short loops (period ≤ 64 tokens):** `50 -> 51` items (48 on `arc-agi-2`). Determine first whether these are genuine runaway loops or legitimately repetitive grid outputs (comparing repeated spans against gold reference grids and stop reasons), and target only real degenerate loops.
  3. **Residual medium loops (period 65–2,048 tokens):** `146 -> 62` items. Identify what drives the remaining 62 loops (Layer 46 scale strength, per-head `attn_gate` closure on neighboring brakes, other KV groups, neighboring layers) and test refined static edits (or a small conditional gate if static edits harm non-loop accuracy).
- Baseline and alternatives:
  - **Arm 0 (Baseline):** Unmodified Mochi SFT2 (`step-404731`, `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf`).
  - **Arm D (#198 Winner):** 6-head OV push-pull (`L46H02/03, L43H00 × 0.5`; `L46H00, L35H01 × 2.0`; `L46H01 × 1.5`).
  - **Alternatives to test:**
    - **Static head edits (Arms E, F, G):** Global-layer OV-signed edits stacked on Arm D (Arm E); stronger Layer 46 + neighboring-layer local edits + global edits (Arm F); aggressive push-pull boundary test (Arm G).
    - **Arm F1 (SAE / transcoder feature intervention, DIRECTIVE-1229-0920):** Train sparse autoencoders on Mochi SFT2 token-level residual activations at layers 43–46 plus implicated global layers (`L35, L39, L43`), identify features that separate loop onset and in-loop states from controls across held-out benchmarks, and intervene by clamping/ablating the top loop features at inference inside a CUDA-graph-safe vLLM hook.
    - **Arm F2 (Probe-gated conditional intervention, DIRECTIVE-1229-0920):** Use the `#198` pre-onset residual probes (`L43–L45`, AUC `0.94–0.98` at `128–256` tokens pre-onset) or retrained versions to conditionally trigger head scaling (Arm D / refined) or F1 feature clamping only when the probe predicts an imminent loop, using branchless CUDA-graph-safe tensor gating inside vLLM (`FULL_AND_PIECEWISE` CUDA graphs ON).
- Evidence needed to choose:
  - Production BF16 vLLM (`TP1/DP16/EP16`, `FULL_AND_PIECEWISE` CUDA graphs enabled) paired evaluations on the same 4 benchmarks (`genomeqa`, `arc-agi-2`, `ifbench`, `gpqa-diamond`, `limit=80`) plus at least one held-out benchmark not used for head selection (`livecodebench`, `pdbthink`, or `supergpqa-2500`).
  - 2-seed confirmation on the final candidate(s) vs. Arm 0 and Arm D.
  - Period-bucket table, runaway strict / `#115` strict / length-stop rates, primary score, paired W/L with McNemar p-values, and rambling checks (including R9+G1 LLM judge if Together secret is available).
- Constraints:
  - Compute: GB200 on `cw-us-east-08a` at `BATCH` priority, job prefix `/benfeuer/loopv2-`, no artificial job timeouts, temporary `.safetensors` shards purged after evals seal.
  - Reuse `#198` traces (`traces/v2`), activations (`activations/v2`), and sealed evals (`evals/v1`) under `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/`.
  - All new checkpoints, evals, and analyses stored under `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/`.

## Baseline

- Date: 2026-12-29
- Published source revision: `a9b155a824d9ca51c035233256e2f77fb5c3c422` (Marin `main`)
- Reference `#198` Arm 0 vs. Arm D (560 paired trials, `seed=0`, commit `46631050673`):
  - **Arm 0:** Macro primary `42.81%`, runaway strict `43.23%`, `#115` strict `45.05%`, length stops `44.12%`, non-strict length stops `0.16%`; period counts `P<=64: 50`, `65..2048: 146`, `>2048: 54` (`250` total exact repeats).
  - **Arm D:** Macro primary `53.38%` (`+10.57pp`), runaway strict `22.14%` (`-21.09pp`), `#115` strict `23.80%`, length stops `24.74%`, non-strict length stops `0.94%`; period counts `P<=64: 51`, `65..2048: 62`, `>2048: 58` (`171` total exact repeats, `115` on `arc-agi-2`).

## Entries

### 2026-12-29 - Program kickoff and Phase 1 diagnostic design

- Created coordinating issue `marin-community/marin-logbooks#203` and cross-linked `#198`.
- Initialized research branch `codex/203-mochi-loop-v2` from Marin `a9b155a824d` with inherited workflows removed.
- Next: run two fast in-region CPU diagnostic jobs on `cw-us-east-08a` reusing `#198` artifacts:
  1. Complete 48-layer OV-sign scan (`L0..47`) joined with Step 2 activations, focusing on (a) all 12 global no-RoPE layers restricted to `P > 2048` onsets & in-loop, and (b) Layer 46 + neighboring-layer anatomy for residual medium loops (`65..2048`).
  2. Complete audit of all 51 Arm D short-period (`P <= 64`) hits against gold answers/grids and stop reasons, plus Arm 0 -> Arm D period-bucket transition matrix and residual medium/long loop forensics.

### 2026-12-29 - Phase 1 complete: global P>2048 OV scan, ARC-AGI-2 gold-grid audit, and residual medium-loop anatomy

- Published source revisions: `93c76664e40` (Phase 1A/1B), `421038ff34c` (Phase 1C + Arm D/E/F/G configs).
- Jobs (all `succeeded` on `cw-us-east-08a`, `BATCH`):
  - `/benfeuer/loopv2-check-evals-secret`: verified OpenBao `secret/tasks/users/me/evals` provides `TOGETHER_API_KEY` for the R9+G1 LLM judge.
  - `/benfeuer/loopv2-phase1a-ov-scan` (1m34s): full 48-layer (2,304-head) OV direct-logit + residual-trace (`tr(W_V W_O)`) scan joined with `#198` Step 2 activations (`activations/v2`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1a_ov_scan_all48.json`.
  - `/benfeuer/loopv2-phase1b-audit-armD` (3m12s): full Arm 0 -> Arm D period-bucket transition matrix, short-loop audit, and residual medium/long loop forensics over `#198` sealed FineStore evals (`evals/v1`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1b_armD_loop_audit.json` (`phase1b_summary.json`).
  - `/benfeuer/loopv2-phase1c-gold-grid` (54s): exact gold-grid match of all Arm D & Arm 0 `arc-agi-2` short (`P<=64`) and residual medium (`65..2048`) hits against pinned `ARC-AGI-2` (`f3283f72`). Output: `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1c_gold_grid_check.json` (`phase1c_gold_summary.json`).

#### Key findings

1. **Short loops (`P <= 64`: 50 -> 51 in Arm D) — mostly legitimate ARC-AGI-2 grids, not runaway loops:**
   - Arm D already cut real runaway short-period hits by **69%** (`29 -> 9` across 560 items; `genomeqa 15->2`, `ifbench 2->1`, `gpqa 1->0`, `arc-agi-2 11->6`, and only **3** items total—2 `genomeqa`, 1 `ifbench`—are sustained short-period runaway loops).
   - Of Arm D's 48 `arc-agi-2` short hits, **42/48 (87.5%) finished cleanly** (`!length_stop`, `!#115 cheap strict`), **30/48 (62.5%)** match a repeated span in the exact **gold reference output grid** (`29/48` ≥3× in gold), and 4 are exact-match correct answers. The raw count stayed flat (`50 -> 51`) solely because Arm D unblocked 21 more `arc-agi-2` items to finish thinking and print their final grids.
   - The same effect explains **14/33** of Arm D's `arc-agi-2` medium hits (`P = 67..90`, `3 tokens/cell × 24..30 grid columns`): 14/33 finished cleanly (6/14 match gold ≥2×), whereas 0/19 runaway `arc-agi-2` medium loops match gold.
   - Across all 171 Arm D exact-repeat hits: **56 (33%) are benign finished ARC-AGI-2 grids**, and **115 (67%) are real runaway loops** (`58` long `P>2048`, `48` real medium `65..2048`, `9` short length-stops).

2. **Long loops (`P > 2048`: 54 -> 58 in Arm D) — 100% genuine runaways, 57% escaped from shorter loops, driven by global KV-group 0 (`L35`, `L39`, `L43`):**
   - All `58/58` hit the length cap (`57/58` `#115` cheap strict; median period `2,580`, right above Layer 46's 2,048-token window).
   - Arm 0 -> Arm D origin of the 58 long loops: `26` came from Arm 0 medium loops (`65..2048`), `7` from short loops, `16` stayed `>2048` (Arm D fixed `22` of Arm 0's `54`), and `9` from clean.
   - Scanning all 12 global layers (`3, 7, ..., 47`) on `P > 2048` pairs (`n=22`, identical ranking across train and held-out val) shows early global layers (`L03–L23`) are gated off (`gate 0.00–0.13`) and `L47` has near-zero copy mass (`0.003`). Almost all signed global drive sits in **KV-group 0 (`H00–H03`) of `L35`, `L39`, and `L43`**:
     - *Global gas pedals:* `L43H00` (`seff=+0.0196`, `ov=+0.0794`, already `×0.5`), `L35H02` (`gt2k=+0.347`, `gate +0.34`, `seff=+0.0125`, `teff=+0.0069`, untouched!), `L39H01` (`seff=+0.0052`, `tr=+3.49`), `L35H03` (`gt2k=+0.169`, `seff=+0.0039`, `teff=+0.0067`), `L39H02/03` (`seff=+0.0036/+0.0026`).
     - *Global brakes:* `L35H01` (`gt2k=+0.219`, `ov=-0.0313`, `tr=-5.27`, already `×2.0`), `L35H00` (`gt2k=+0.068`, `ov=-0.0152`, `tr=-6.73`, untouched!), `L43H03` (`ov=-0.0380`, `bot1=12%`, strongest direct-logit negative global OV, untouched!), `L31H02` (`gt2k=+0.063`, `tr=-4.39`).
   - Post-Arm-D global `P > 2048` net push-pull balance is still positive (`+0.0460` gas vs `-0.0363` brake = `+0.0097` net).

3. **Residual medium loops (`65..2048`: 48 real runaways left in Arm D) — 82.5% of remaining medium-loop copying drive is STILL `L46H02/03`:**
   - Post-Arm-D medium-loop push-pull balance across all 48 layers: `pos=+0.5482`, `neg=-0.1880`, `net=+0.3602` — of which Layer 46 alone accounts for `net=+0.2972` (**82.5%**): `L46H02` at `×0.5` still supplies `+0.3624` and `L46H03` supplies `+0.0721`!
   - Non-L46 medium backup gas pedals: `L41H21` (`kv=5`, `ov=+0.0736`, `top1=41%`, `seff=+0.0101`, low `ctrl_norm=1.45`), `L35H02` (`+0.0075`), `L45H26/24` (`kv=6`, `+0.0051/+0.0042`).
   - Gate-closing anti-copy brakes in neighboring layers: `L45H27` (`dgate=-0.30`, `ov=-0.0843`, `bot1=33%`), `L40H27` (`dgate=-0.21`, `ov=-0.0755`, `bot1=44%`), `L46H12` (`dgate=-0.39`, `ov=-0.0169`).

#### Parallel Phase 2 execution plan (Head edits + F1 + F2)

1. **Static head-edit screening (`seed=0`, 4 core + 2 held-out benchmarks `livecodebench` & `pdbthink`):**
   - `Arm D ref` (6 heads), `Arm E` (13 heads: Arm D L46 + global `L35/39/43` KV-group-0 surgery), `Arm F` (16 heads: Arm E + stronger `L46H02/03 ×0.25`, `L46H00 ×2.5`, `L41H21 ×0.5`, `L45H27/L40H27 ×2.0`), `Arm G` (19 heads: aggressive static frontier test).
2. **Arm F1 (SAE / transcoder features):**
   - Collect ~400k token-level residual activations on `#198` `traces/v2` (strict, matched control, and rambling) at `L35, L39, L43, L44, L45, L46` via a 6-minute 16× GB200 teacher-forced Megatron pass.
   - Train sparse autoencoders (starting small `d=4096` on `L45`/`L46`, scaling to `d=16384` across `L35/L43/L45/L46` once signal is verified), rank loop-separating features on train vs held-out benchmarks, and evaluate branchless CUDA-graph-safe feature ablation/clamping in production BF16 vLLM.
3. **Arm F2 (Probe-gated conditional intervention):**
   - Wire branchless per-token linear probe gating (`L45` / `L43` / `L35` pre-onset probes from `#198`) directly into `GrugMoe` inside vLLM (`FULL_AND_PIECEWISE` CUDA graphs ON, zero `.item()` syncs), triggering Arm D (or refined) head scaling / F1 feature clamping only when the probe predicts an imminent loop, and compare directly against static Arm D on score, loop rate, and non-loop collateral damage.

### 2026-12-29 - Arms F1 (SAEs) & F2 (single-token onset probes) trained; CUDA-graph-safe vLLM hook wired

- Published source revision: `a003d265ba4` (`codex/203-mochi-loop-v2`).
- **Token-level residual activation collection (`/benfeuer/loopv2-f1-collect-tokens-v1`, 4× `gb200-4x` = 16 GB200s, `BATCH`, succeeded in 6m06s):**
  - Collected `239,166` single-token residual vectors (`189,582` train across 10 benchmarks, `49,584` held-out val across `gpqa-diamond`, `ifbench`, `imo-proofbench`) across 8 target layers (`L34, 35, 39, 42, 43, 44, 45, 46`, 2.94 GB/layer fp16) covering `pre_far`, `pre_256`, `pre_128`, `pre_64`, `onset_1st`, `in_loop`, and `uniform_bg` across all 372 `#198` `v2` traces (170 strict, 170 matched controls, 32 rambling).
  - Stored at `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_activations/v1/`.

#### Arm F1 — TopK Sparse Autoencoder scaling results (trained strictly on 10 train benchmarks, evaluated on 3 held-out val benchmarks)

| Layer | Dict (`d_sae`) | Sparsity (`L0`) | Val MSE | Val $R^2$ | Val Cos | Dead Frac | Train-Val Feature Rank $\rho$ | Top Held-Out Loop Feature (`vaAUC` / `P>2k AUC` / `in-loop` vs `ctrl` fire) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `L45` (pilot) | 4,096 | 64 | 0.1652 | 0.6692 | 0.8961 | 0.00% | 0.968 | `f2172`: `0.696` / **`0.930`** (`54%` vs `1%`); `f2686`: `0.763` / `0.872` (`69%` vs `2%`); `f3451`: `44%` vs `0.0%` |
| `L35` (global) | 16,384 | 96 | 0.1861 | 0.6883 | 0.8805 | 0.32% | 0.973 | `f764`: `0.660` / `0.704` (`51%` vs `11%`); `f479`: `d2k=+1.17` (`24%` vs `3%`) |
| `L39` (global) | 16,384 | 96 | 0.2169 | 0.6357 | 0.8721 | 0.08% | 0.937 | `f10830`: `0.641` / **`0.799`** (`43%` vs `3%`); `f14701`: `0.631` / `0.714` (`41%` vs `2%`) |
| `L43` (global) | 16,384 | 96 | 0.2083 | 0.6450 | 0.8809 | 0.00% | 0.970 | `f6055`: `0.699` / **`0.860`** (`59%` vs `1%`); `f13683`: `0.622` / `0.719` (`33%` vs `1%`) |
| `L45` (local) | 16,384 | 96 | 0.1451 | 0.7094 | 0.9090 | 0.00% | 0.969 | `f4947`: `0.768` / **`0.941`** (`75%` vs `2%`); `f8587`: `0.669` / `0.852` (`48%` vs `1%`) |
| `L46` (local) | 16,384 | 96 | 0.0029 | 0.9953 | 0.9429 | 66.65% | 0.988 | `f7045`: **`0.836`** / **`0.910`** (`95%` vs `39%`); `f13365`: `0.810` / `0.902` |

- Assembled multi-layer JumpReLU sparse clamping hook `mochi-sft2-armF1-sae-clamp.npz` (`L35:12, L39:12, L43:12, L45:16` at `alpha=1.5`, `L46:4` at `alpha=1.0`, all thresholded at 99th-percentile control activation `p99` so `99%` of normal tokens get zero delta).

#### Arm F2 — Single-token onset probe calibration (`/benfeuer/loopv2-f2-train-probes`, held-out val benchmarks)

| Probe Layer (gates layer) | Group CV AUC | Val Ctrl FPR (mean $p$) | `pre_256` AUC | `pre_128` AUC (TPR) | `pre_64` AUC (TPR) | `onset_1st` AUC (TPR) | `in_loop` AUC (TPR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L34` (`-> L35`) | 0.9594 | 2.1% (`0.033`) | 0.916 | 0.944 (`63%`) | 0.969 (`74%`) | 0.9940 (`95%`) | 0.9977 (`99%`) |
| `L42` (`-> L43`) | 0.9581 | 2.1% (`0.034`) | 0.921 | 0.950 (`67%`) | 0.973 (`78%`) | 0.9959 (`97%`) | 0.9981 (`99%`) |
| `L45` (`-> L46`) | 0.9561 | 2.3% (`0.041`) | 0.922 | 0.948 (`71%`) | 0.969 (`81%`) | **0.9960 (`98%`)** | **0.9985 (`100%`)** |

- Exported two branchless CUDA-graph-safe hooks on S3 (`hooks/`): `mochi-sft2-armF2-probe-armD.npz` (conditional Arm D 6-head scaling) and `mochi-sft2-armF2-probe-armF.npz` (conditional strong L46 + global L35/L43 scaling).
- **Serving change (`FULL_AND_PIECEWISE` CUDA graphs ON, never eager):** Added opt-in `lib/marin/src/marin/inference/mochi_loop_hook.py` activated via `vllm_wheel_entrypoint.py` + in-region S3 staging in `vllm_server.py` (only for served names starting with `mochi-sft2-armF1` or `mochi-sft2-armF2`). Uses pure static-shape registered buffers + branchless tensor ops (`F.linear`, `sigmoid`, `torch.where`), disabling only the shared compilation cache when a hook is active so hooked graphs compile cleanly without colliding with unmodified Mochi.

#### Baseline R9+G1 LLM judge (`/benfeuer/loopv2-r9-judge-arm0-armD-core4`, `GLM-5.3-Flash` via `secret/tasks/users/me/evals`, `n=30/bench`)

- **Arm 0:** R9+G1 macro strict `43.85%`, rambling `11.07%`, any-loop `54.92%`.
- **Arm D:** R9+G1 macro strict **`20.83%`** (`−23.0pp`), rambling `28.69%`, any-loop `49.52%`. Note: `gpqa-diamond` Arm D rambling had wide CI (`[16.5%, 95.3%]`) because `passed` holds `199/240` population weight with only `n=5` sampled; final judge runs will use `sample_per_bench=60`.
