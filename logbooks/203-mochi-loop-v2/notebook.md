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
  - **Alternatives to test:** Global-layer OV-signed edits stacked on Arm D; refined Layer 46 / neighboring-layer static edits; stronger Layer 46 push-pull vs. conditional gating if collateral damage appears.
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
