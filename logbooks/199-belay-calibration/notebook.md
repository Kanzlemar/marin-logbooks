---
title: "Validate Belay GPU-hour forecasts against measured stage costs"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/199"
related_issues: ["https://github.com/marin-community/marin/issues/13822"]
research_branch: "codex/199-belay-calibration"
marin_base_revision: "d84c1c476bfcd9c5a3e7c3d76a0c179456accfc0"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Can Belay forecast GPU-hours for a fixed workload?

## Question and decision criteria

Can short pilots at each context length price long-context extension (LCE) on independent starts? Compare the [Gate 4 calculator](https://github.com/marin-community/marin/pull/13851) at constant base utilization with direct timing. Report signed error as predicted / observed − 1. A provisional pass requires ≤10% absolute error for each length and total on each held-out start. Record unsupported configurations separately. Keep architecture and optimizer fixed.

## Baseline

For the [#169](https://github.com/marin-community/marin-logbooks/issues/169) staged D2048 run, 4K utilization predicted 393.3 GB200-hours against 638.2 measured over six launches. A 32-step median from the separate full ladder predicted 600.9 hours. The median residual of 14 other short launches added 3.73 hours per launch, bringing this to 623.2 hours. This retrospective allowance is specific to 64 GB200s. The new pilots estimate it afresh.

## Entries

### 2026-12-29 05:41 UTC — Fix the D1024 protocol

The research tree starts at Marin’s S7 launcher. The calculator and its scaling inputs come from [095f5ff](https://github.com/marin-community/marin/pull/13851) plus the timing change. The default remains analytic until a full measurement set is supplied for a run. Do not extrapolate timings to hero scale.

Use the [S7 D1024](https://wandb.ai/marin-community/marin_moe/runs/s7n-d1024) and [Aug Hero D1024](https://wandb.ai/marin-community/marin_moe/runs/lc1-h235-d1024) ladder recipes. Check the assembled model against their recorded settings. The local shape check matches all eight calculator FLOP counts. For 4K, 16K, 65K and 262K the S7 counts are 465401856, 540899328, 842889216 and 2050848768 forward FLOPs/token. Aug counts are 453417984, 543064320, 848591424 and 2057435280.

For each recipe and length, use one 4×GB200 tray with EP4, CP1, one process, bf16 computation, fp32 weights and 1,048,576 processed tokens per update. The original 8×H100 EP8 layout would need twice this many tokens at 262K with CP1. Use full optimizer updates with fresh initialization, eight cycling synthetic batches, one contiguous segment per sequence and the last target masked. Synchronize each step. This isolates training cost and launch overhead. Real data, loader stalls, checkpoint save/restore, production interconnect and model quality require separate validation. No persistent checkpoints.

Run `MARIN_CLI=/path/to/current/marin bash logbooks/199-belay-calibration/launch.sh RECIPE LENGTH SPLIT` from this archive. Use `s7n` and `aug`, lengths 4096, 16384, 65536 and 262144 and splits `pilot`, `a` and `b`. Each Iris job runs at batch priority with no retries and a 1,800-second cap. Start at 4K for both architectures and check the environment before scaling out.

1. Pilot seed 101 uses 37 updates. Discard the first five for steady timing and take the median of the next 32. For each cell, take the larger of zero and the pilot task duration minus 37 median steps as the fixed launch allowance. This includes compilation, setup and warmup. Use task start and finish timestamps, excluding queue time.
2. Freeze two predictions for each of 128 updates on independent starts. Compare 4K time × the causal FLOP ratio with the local median. Report raw steady timing and full cost with the same allowance for both predictors. Also show the original analytic calculation without overhead. Use GPU-hours = 4 × (128 × seconds per update + allowance) / 3600. Keep 4K as a control outside the LCE total.
3. Start holdouts with paired seeds 102 and 103 after freezing predictions. Confirm all updates have finite loss, count distinct attempts and require completion markers. Report placement reuse and per-start errors. A preemption is a separate observation. No automatic resubmission.

## Remaining validation

Hold out D1280 for transfer, then test SFT packing, serving prefill/decode and memory at held-out concurrency, RL update and scoring pass counts, the actual search-to-learning FLOP ratio, and a short end-to-end workload against a ledger of allocated GPU time. The model should reproduce disabled-stage parity and avoid double-counting simultaneous work.

### 2026-12-29 05:48 UTC — Fix the pilot environment

Both 4K jobs at e3cd118ef272a0e3da2e65fc9322a740a7b62d18 (bc199-aug-4096-pilot-1 and bc199-s7n-4096-pilot-1) failed during imports. Restricting installation to marin-core omitted dupekit, which the original ladder launcher imports through the dataset configuration. Both stopped before the first update. The two 39.02-second task attempts consumed 0.087 GB200-hours combined. Exclude them from successful launch calibration and retain them in total experiment cost.

Use the standard workspace GPU install. A frozen dependency dry run includes marin-dupekit and marin-dupekit-native. The corrected jobs carry suffix 2. Hardware, workload, batch priority and time limits are unchanged.

### 2026-12-29 05:50 UTC — Prepare independent scoring

Run the two SQL files with `uv run finelog query marin-cw --format jsonl` using stdin. The queries select this study’s task attempts and benchmark markers in the original 48-hour collection window. Extend both time bounds together if the queue delay requires it. The attempts table records state changes. Only terminal records count for pricing. Confirm final status against the parent Iris controller.

Run `uv run python -m logbooks.199-belay-calibration.score pilot attempts.jsonl logs.jsonl frozen` from the research root. This checks the pilot steps and writes a new forecast and the CLI pilot input. Keep immutable copies before inspecting holdouts. Run the same command with `a` and `b` in place of `pilot` to compare each start with the forecast. The calculator accepts `--context-pilots frozen/pilots.json`. Its default schedule differs from the 128-step timing validation.

An eight-cell arithmetic check using synthetic times and a known 100-second intercept recovered all eight costs. Six extension cells feed the calculator. The two 4K controls only set the reference rates.

### 2026-12-29 06:17 UTC — Test width transfer

Withhold the D1280 extension steps. Use the same tray, global tokens per update and steady timing convention, retaining the reference optimizer schedules from the [S7 D1280](https://wandb.ai/marin-community/marin_moe/runs/s7n-d1280L16) and [Aug D1280](https://wandb.ai/marin-community/marin_moe/runs/lc1-h235-d1280) rungs. S7 uses 16 layers and Aug uses 14. S7’s original batch was larger, so this checks transfer at constant processed tokens per update. Run one 37-step trial per cell, beginning with 4K to check memory and establish the new anchor. Advance only on successful setup. Use the same launch command with recipe keys aug1280 and s7n1280, split pilot.

Compare each extension’s median time divided by that recipe’s own D1280 4K median with three forecasts. Use the D1280 FLOP ratio alone, the observed D1024 timing ratio alone, and the D1280 FLOP ratio multiplied by the D1024 time-to-FLOP correction. Freeze these three choices before measuring D1280. Report errors by length without selecting the best predictor afterward. Run `uv run python -m logbooks.199-belay-calibration.width attempts.jsonl logs.jsonl frozen/forecast.json`.

### 2026-12-29 06:49 UTC — Isolate layout and local checkpoint costs

At 65,536 tokens compare EP4 against EP2 with a data axis of two. Keep D1024, CP1, four GB200s, 1,048,576 tokens per update and seed 101 fixed. For each architecture use the original EP4 median as the prediction for both layouts. Score the signed error against steps 6–37. The EP4 repeat controls for run variation. This tests whether changing the execution layout requires a fresh timing measurement.

Use the previous command with splits `ep4` and `ep2` at 65536. After update 18 synchronously save all optimizer and model arrays to a temporary task-local directory, reload and compare each shard, remove the directory and continue with the restored state. Time local save and restore separately from verification and optimizer steps. This measures a warm local read with the process alive. Remote storage and cold startup require separate tests. Retain no checkpoints.

### 2026-12-29 06:54 UTC — Separate scheduler attempts

Join the terminal task record to the exact Finelog task and attempt. A batch preemption can leave a partial sequence starting at zero before Iris places the same job again. Score a single successful attempt only. Charge all attempts with start and end times to study overhead. No model, forecast or launch setting changes.

Use `uv run python -m logbooks.199-belay-calibration.layout attempts.jsonl logs.jsonl` to check saved state verification, the 19 resumed updates and the layout forecast errors.

### 2026-12-29 13:54 UTC — Independent timing results

**Measure each length on the intended layout.** On four GB200s the D1024 pilots predicted 14.107 GB200-hours for 12 independent extension jobs. The jobs used 14.142 hours. Transferring the D1024 timing ratios to D1280 missed by up to 24.93% for Aug Hero and 3.01% for S7.

#### D1024 forecasts

We froze the forecasts at 06:14 UTC before submitting the holdouts. The eight pilots used seed 101. The holdouts used seeds 102 and 103 on separate starts. In each row, the pilot and both holdouts used three distinct nodes. The 4K model assumes the measured 4K utilization stays constant as length changes. The pilot model charges four GPUs for 128 median steps plus the estimated launch time. Launch time includes setup, compilation and warmup. Peak memory is the maximum per-device JAX peak across the four GPUs in each pilot, in decimal GB.

| Recipe | Tokens | Pilot s/step | Launch s | Peak GB | Forecast GPU-h | Seed 102 GPU-h (error) | Seed 103 GPU-h (error) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aug Hero | 4,096 | 5.643 | 74.8 | 55.7 | 0.8857 | 0.8858 (-0.02%) | 0.8948 (-1.02%) |
| Aug Hero | 16,384 | 5.897 | 78.3 | 55.7 | 0.9257 | 0.9306 (-0.53%) | 0.9296 (-0.42%) |
| Aug Hero | 65,536 | 6.753 | 80.0 | 55.7 | 1.0493 | 1.0775 (-2.62%) | 1.0435 (+0.56%) |
| Aug Hero | 262,144 | 10.919 | 72.0 | 55.8 | 1.6329 | 1.6438 (-0.66%) | 1.6358 (-0.18%) |
| S7 | 4,096 | 5.127 | 169.2 | 87.4 | 0.9171 | 0.9159 (+0.14%) | 0.9144 (+0.29%) |
| S7 | 16,384 | 5.285 | 160.8 | 87.3 | 0.9303 | 0.9315 (-0.13%) | 0.9317 (-0.15%) |
| S7 | 65,536 | 6.027 | 165.9 | 87.3 | 1.0415 | 1.0358 (+0.55%) | 1.0374 (+0.39%) |
| S7 | 262,144 | 9.072 | 165.1 | 87.4 | 1.4736 | 1.4814 (-0.53%) | 1.4630 (+0.72%) |

Each error is forecast / measured − 1. With per-length pilots, all 16 jobs and all four three-phase totals met the 10% criterion. The totals below exclude the four 4K controls. Mean absolute percentage error gives each of the 12 extension jobs equal weight.

| Forecast | Predicted GB200-hours | Mean absolute error | Worst absolute error |
|---|---:|---:|---:|
| 4K utilization alone | 22.972 | 53.63% | 122.62% |
| 4K utilization + launch allowance | 24.576 | 62.62% | 132.15% |
| Per-length pilot + same launch allowance | 14.107 | 0.62% | 2.62% |

| Recipe | Seed | Pilot GB200-hours | Measured GB200-hours | Error |
|---|---:|---:|---:|---:|
| Aug Hero | 102 | 3.608 | 3.652 | -1.21% |
| Aug Hero | 103 | 3.608 | 3.609 | -0.03% |
| S7 | 102 | 3.445 | 3.449 | -0.09% |
| S7 | 103 | 3.445 | 3.432 | +0.39% |

#### Does the timing ratio transfer to D1280?

We measured a new 4K anchor at D1280 and ran one 37-step pilot per length. Direct transfer multiplies the new 4K time by the D1024 long/short time ratio. The adjusted forecast multiplies the D1280 FLOP ratio by the D1024 time ratio divided by the D1024 FLOP ratio. All three errors refer to steady step times. Depth also changes between these configurations.

| Recipe | Tokens | Measured s/step | Peak GB | Direct s/step | Direct error | 4K utilization error | Adjusted error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aug Hero | 4,096 | 8.900 | 81.6 | Anchor | — | — | — |
| Aug Hero | 16,384 | 9.537 | 81.5 | 9.300 | -2.48% | +11.05% | -3.11% |
| Aug Hero | 65,536 | 12.092 | 81.6 | 10.650 | -11.93% | +36.45% | -12.75% |
| Aug Hero | 262,144 | 22.939 | 81.7 | 17.221 | -24.93% | +74.03% | -25.79% |
| S7 | 4,096 | 10.570 | 109.2 | Anchor | — | — | — |
| S7 | 16,384 | 11.043 | 108.1 | 10.897 | -1.32% | +8.94% | -3.37% |
| S7 | 65,536 | 12.711 | 107.9 | 12.427 | -2.24% | +40.58% | -8.75% |
| S7 | 262,144 | 19.284 | 109.1 | 18.704 | -3.01% | +113.79% | -14.15% |

#### Layout and local checkpoint checks

At 65,536 tokens, the original D1024 EP4 pilot predicted both four-way and two-way expert parallelism. All four jobs restored identical shards after update 18, deleted the temporary checkpoint and finished 19 more updates. The I/O timings exclude comparison and cleanup. Reload used warm local storage within the same process.

| Recipe | Layout | Measured s/step | EP4 forecast error | Save s | Reload s |
|---|---|---:|---:|---:|---:|
| S7 | EP4 | 6.026 | +0.02% | 8.63 | 3.66 |
| S7 | EP2 | 6.079 | -0.85% | 6.92 | 3.63 |
| Aug Hero | EP4 | 6.739 | +0.21% | 8.21 | 4.26 |
| Aug Hero | EP2 | 5.963 | +13.25% | 6.73 | 5.67 |

#### Cost and reproduction

The study used **28.953 GB200 task-hours** across 36 completed jobs (28.4094 hours), two setup failures (0.0867 hours) and one preempted attempt (0.4564 hours). Iris restarted `bc199-s7n1280-262144-pilot-2` after preemption. Only the completed attempt contributes to the median. The study total includes pilots, controls, validation and layout checks. Queue time is excluded.

Expand each group below as a Cartesian product to recover the Iris job names. The suffix identifies the submission. The source links pin the launcher and benchmark for each group.

| Job names | Source | Count |
|---|---|---:|
| `bc199-{aug,s7n}-4096-pilot-1` | [e3cd118ef2](https://github.com/marin-community/marin-logbooks/commit/e3cd118ef272a0e3da2e65fc9322a740a7b62d18) | 2 |
| `bc199-{aug,s7n}-4096-pilot-2` | [7f0ea22631](https://github.com/marin-community/marin-logbooks/commit/7f0ea226316936a6235b892238bed933ed3df727) | 2 |
| `bc199-{aug,s7n}-{16384,65536,262144}-pilot-2` and `bc199-{aug,s7n}-{4096,16384,65536,262144}-{a,b}-2` | [38d7438564](https://github.com/marin-community/marin-logbooks/commit/38d7438564514850a24ae0daf404dc092a871afb) | 22 |
| `bc199-{aug1280,s7n1280}-{4096,16384,65536,262144}-pilot-2` | [e5c3629a83](https://github.com/marin-community/marin-logbooks/commit/e5c3629a835ddd8518ccaab531725768af5cad9d) | 8 |
| `bc199-{aug,s7n}-65536-{ep4,ep2}-2` | [c629b7d2b5](https://github.com/marin-community/marin-logbooks/commit/c629b7d2b5cd9ef0336856f826fadc7f69246837) | 4 |

Use the [attempt-aware scorer](https://github.com/marin-community/marin-logbooks/tree/306c683786c94bd2726b146b09ed63c52b5860e2/logbooks/199-belay-calibration) with the commands above. The frozen D1024 forecast has SHA-256 `92c1ce3e57e210f0b7b02dbbccfafd321c840d08e9285671bd2674a0cdcb9761`. Raw traces remain private.

For [Marin #13822](https://github.com/marin-community/marin/issues/13822), calibrate the intended width, length, batch and parallel layout with the production data pipeline. This trial used synchronized optimizer updates on synthetic sequences on one tray. It leaves multi-rack scaling, real loader stalls, cold checkpoint restarts and post-training costs open. These trials measure budgeting error. Training quality and speedup require separate evaluations.
