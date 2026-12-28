---
title: "Mochi SFT2 (step-404731) MXFP8 + DSpark k=4 + Sticky Routing + 7200s Tool-Clock Re-Eval"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/181"
research_branch: "benfeuer/181-mochi-sft2-mxfp8-dspark-eval"
marin_base_revision: "5f7887bc051"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: completed
---

# Mochi SFT2 (`step-404731`) MXFP8 + DSpark + Tool-Clock Re-Eval

## Summary

Re-evaluating `mochi-sft2-step404731` under the December policy (`marin-2026-12-10-tool7200`) with **experts-only offline MXFP8** (`565.44 GB`, 8× GB200 DP8/EP8, `--moe-backend=deep_gemm`), **DSpark speculative decoding (`k=4`)**, **sticky DP session routing (`X-Session-ID`)**, and a **7,200 s environment-only tool clock (`#13875`)** lifts the 23-benchmark mean from **42.44% → 44.46%** (**+2.01 pp**, lower bound **44.17%**), within **1.05 pp** of Mochi RL 200 (**45.51%**) and **0.78 pp** on the 14 unflagged benchmarks (**35.32%** vs **36.10%**).

- **17 chat benchmarks:** **44.31%** vs **44.03%** Dec BF16 (**+0.28 pp**) — confirming experts-only MXFP8 + DSpark `k=4` matches BF16 quality at half the GPUs.
- **6 agent benchmarks:** **44.88%** (lb **43.77%**) vs **37.94%** Dec BF16 (**+6.94 pp**, lb +5.83 pp) and **36.33%** Mochi RL 200 (**+8.55 pp**, lb +7.43 pp).
- **`tb2` decomposition:** Dec BF16 wall-clock **27.65%** (56.8% timeouts) → BF16 single-variable tool-clock **38.68%** (94/243, lb 35.21%, **+11.03 pp**, 18.4% timeouts) → MXFP8+DSpark+sticky+7200s **40.50%** (98/242, lb 36.70%, **+12.84 pp**, 1.87% timeouts).

## Evidence Index

- Full 23-family + BF16 ablation record manifest: [evidence/eval_records_manifest.csv](evidence/eval_records_manifest.csv)
- Serving & policy configs:
  - [Mochi-SFT2-step404731-MXFP8.yaml](../../experiments/evaluation/serve/models/open-athena/Mochi-SFT2-step404731-MXFP8.yaml)
  - [marin_2026_12_10_tool7200/evaluations.yaml](../../experiments/evaluation/policy/versions/marin_2026_12_10_tool7200/evaluations.yaml)
  - [configs/ablation-tb2-tool-clock.yaml](configs/ablation-tb2-tool-clock.yaml)
- Offline MXFP8 quantization & validation scripts: [scripts/mochi_mxfp8/](../../scripts/mochi_mxfp8/)

## Key Technical Findings

1. **Experts-only MXFP8 matches the BF16 parallelism noise floor:** Quantizing only the 97.6% routed MoE expert weights (144/193 shards) to OCP MXFP8 (`float8_e4m3fn` + block-32 E8M0 scales, MSE scale mode) while keeping the 2.4% dense/attention/latent/shared-expert shards (49/193 shards) in BF16 shrinks the checkpoint `1070.96 GB → 565.44 GB` (`1.89×`) and achieves `mean |Δlogp| = 0.0538`, `top-20 KL = 0.00297`, `ΔNLL = +0.00217` vs BF16 (compared to the BF16 DP8 vs DP16 noise floor `0.0417` / `0.00253`, and v1 all-linear MXFP8 `0.1518` / `0.02041`).
2. **8× GB200 (DP8/EP8) MXFP8 + DSpark `k=4` + sticky routing beats 16× GB200 BF16 at half the GPUs:** In 4-arm `tb2`-shaped benchmarks, Arm C (8× GB200 MXFP8 + `#13876`–`#13878`) achieved `399.99 tok/s` aggregate (**1.57×** per replica, **3.13× per GPU** vs 16× GB200 BF16 baseline), `72.1%` prefix-cache hit rate (up from `5.9%`), and `2.518 tok/step` DSpark acceptance (`37.94%`, zero degradation vs BF16 `2.467`).
3. **Remaining chat gap to RL 200 is runaway `<think>` length truncation, not format compliance:** Per-sample audits across `genomeqa`, `imo-answerbench`, `frontierscience-olympiad`, and `ifbench` show `0.00%–0.13%` parse failure on `finish_reason=stop` rows; SFT2 hits `finish_reason=length` inside `<think>` on `75.8%` of `genomeqa`, `27.9%` of `imo-answerbench`, `33.0%` of `frontierscience-olympiad`, and `25.7%` of `ifbench`, while outscoring RL 200 on completed/parsed rows (`genomeqa` `65.77%` vs `57.70%` macro, `imo-answerbench` `92.09%` vs `85.21%`, `frontierscience-olympiad` `71.64%` vs `65.66%`).
4. **Infrastructure bugs diagnosed and fixed:** (a) `shellbox` Daytona `auto_stop_interval=30, auto_delete_interval=0, ttl_minutes=360` caused 50% of BF16 `tb2` and 19% of MXFP8 `tb2` `infra_error`s (0% after raising to 180 / 60 / 720); (b) hardcoded 36h `WORKER_TIMEOUT` killed long agent evals (removed in draft PR `marin-community/marin#13930`).
