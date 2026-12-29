# Mochi 262K Long-Context Extension Redo on the #162 r4 Mix

- **Coordinating issue:** [marin-community/marin-logbooks#202](https://github.com/marin-community/marin-logbooks/issues/202)
- **Related mix & Snowball ablation:** [marin-community/marin-logbooks#162](https://github.com/marin-community/marin-logbooks/issues/162)
- **Original Mochi 262K LCE recipe selection:** [marin-community/marin-logbooks#37](https://github.com/marin-community/marin-logbooks/issues/37)
- **Marin base commit:** `a9b155a824d` (`origin/main`)
- **Eval definitions base:** `eae0d03a716` (`benfeuer/lce-evals-benchmarks`, draft PR `marin#13984`) + `runner.py` isolated `secret_spec` fix from `b6a8e5c9f06` (`benfeuer/lce-evals-repro`, draft PR `marin#13983`)

## Question and Decision Criteria

Rerun Mochi 535B-A23B's final 262K LCE phase on the decontaminated `#162` r4 mix, starting from the exact pre-LCE merged `step-390251` checkpoint that initialized Mochi's release 262K LCE run (`hero-lce-log65536sq-step390k` -> `step-393491`).

Before launching any training run:
1. Verify the exact starting checkpoint, reference post-LCE checkpoint, existing BF16 schema-3 exports, and `#162` r4 mix manifests in-region on CoreWeave S3.
2. Compute paired baseline scores on all 10 `#162` benchmarks (`mrcr-32k/65k/128k/256k`, `ruler-202k`, `ruler-256k`, `longbench-v2` `no-thinking`, `aa-lcr` with `zai-org/GLM-5.3-Flash`, `gpqa-diamond`, `imo-answerbench` with `zai-org/GLM-5.3-Flash`) for both `step-390251` (merged, pre-LCE) and `step-393491` (release post-LCE), with 95% confidence intervals, `stop_reason=length` rates, and mean completion lengths.
3. Propose the Mochi training plan (rack layout, step/token budget, LR schedule, priority) for confirmation before submitting any training job.

## 2026-12-29 11:33 UTC — In-Region S3 Verification of Checkpoints, Exports, and r4 Mix

### Inputs & Verification Jobs
Verified read-only in-region via Iris CPU jobs on `cw-us-east-02a` and `cw-us-east-08a` (both exit 0):

| Artifact | S3 Path | Region & Durability | Verified Size & Contents |
|---|---|---|---|
| **Pre-LCE starting checkpoint (merged handoff)** | `s3://marin-us-east-02a/marin/grug/hero-ctx65k-merge-hb-avg11/checkpoints/step-390251` | `US-EAST-02A`, permanent (delete-deny protected) | `3,381` files, `3,996.06 GiB` (`4,290,734,858,910 B`); `manifest.json`, `manifest.ocdbt`, `metadata.json` confirm equal-weight (1/11) hyperball average of `hero-ctx65k-step372k` `step-385500..step-390251`, optimizer state from `step-390251` |
| Raw unmerged pre-LCE checkpoint | `s3://marin-us-east-02a/marin/grug/hero-ctx65k-step372k/2026.08.19.2/checkpoints/step-390251` | `US-EAST-02A`, permanent (`is_temporary: false`) | `28,622` files, `8,216.00 GiB` |
| Post-LCE release checkpoint | `s3://marin-us-east-02a/marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-393491` | `US-EAST-02A`, permanent (`is_temporary: false`) | `30,219` files, `3,997.16 GiB` |
| Pre-LCE merged BF16 schema-3 export | `s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1` | `US-EAST-02A`, permanent (also HF `open-athena/Marin-Mochi-535B-A23B` branch `merged`) | `390` files, `997.42 GiB`, `export-manifest.json` complete (`export_id: 67d9108e...`); `max_position_embeddings: 65536`, `qk_mult: 1.66`, `log_scaling_*: null` |
| Post-LCE release BF16 schema-3 export (02a) | `s3://marin-us-east-02a/marin/exports/mochi/step-393491/468c3103dd-cpu-20261110-schema3-a1` | `US-EAST-02A`, permanent (also HF `open-athena/Marin-Mochi-535B-A23B` branch `step-393491`; byte-identical 08a mirror verified at `997.42 GiB`, same `export_id: 1218e3a0...`) | `390` files, `997.42 GiB`, `export-manifest.json` complete; `max_position_embeddings: 262144`, `log_scaling_n_floor: 65536`, `log_scaling_alpha: 0.1`, `log_scaling_power: 2.0` |
| `#162` r4 decontaminated mix | `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/` | `US-EAST-02A`, permanent | `data-262k.json` (126,365 B), `data.json` (129,744 B), `length_stats.json` (59,614 B), `mix/` |

### Existing Eval Audit
- `02a/marin/evals`: 27,676 directories scanned; 19 matched the 10-eval prefixes; **0** Mochi/Hero hits.
- `08a/marin/evals`: 13 directories scanned; **0** matching 10-eval hits.
- Conclusion: all 10 benchmarks must be computed for both `pre_lce` (`step-390251` merged) and `post_lce` (`step-393491`).

## 2026-12-29 11:40 UTC — Baseline Eval Launcher (`experiments/mochi_lce_redo/evaluate.py`)

Prepared `experiments/mochi_lce_redo/evaluate.py` directly matching `#162`'s 10-benchmark selections, tokenizer (`marin-community/marin-tokenizer@a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2`), and chat template (`MARIN_CHAT_TEMPLATE`, `apply_chat_template=True`, without SFT's `--default-chat-template-kwargs '{"enable_thinking": true}'`).

Serving on `cw-us-east-08a` GB200s (`INTERACTIVE` priority):
- Topology: 4x `GB200: 4` nodes (16 GPUs in 1 NVLink domain), TP1/BF16, DP16, EP16 (`--enable-expert-parallel`), `gpu_memory_utilization=0.9`, `max_model_len=262144`, `max_num_batched_tokens=2048`, `max_num_seqs=64`, `vllm_use_nccl_symm_mem=True`, `auto_overrides=False`.
- Compilation & CUDA graphs: `FULL_AND_PIECEWISE` with `splitting_ops=["vllm::unified_attention_with_output", "vllm::unified_kv_cache_update", "vllm::grug_moe_short_conv"]` and inductor combo kernels enabled (no eager mode).
- `pre_lce` (`step-390251` merged) passes `hf_overrides='{"max_position_embeddings": 262144}'` so 128k/256k benchmarks evaluate at the identical 262,144 served window.
- Next step: run in-region `--plan` checks on `cw-us-east-08a`, then submit both 10-benchmark baseline eval groups.

## 2026-12-29 12:12 UTC — Baseline Launch Retry for `pre_lce` (`max_seq_len` Override)

- Dry-run plan `/benfeuer/mochilce-eval-plan-v3` passed for both checkpoints on `cw-us-east-08a`.
- Submitted both 10-benchmark eval groups at `INTERACTIVE` priority (`fb64ad8f37e`):
  - `post_lce` (`step-393491`): `/benfeuer/mochilce-eval-post-lce` — corpus builds completed, 4x `GB200x4` (DP16/EP16) vLLM server loaded weights cleanly and entered `torch.compile`.
  - `pre_lce` (`step-390251` merged): `/benfeuer/mochilce-eval-pre-lce` — failed at vLLM `ModelConfig` validation (`max_model_len (262144) > derived max_model_len (max_seq_len=65536.0)` because `hf_overrides` set only `max_position_embeddings` and not `max_seq_len`).
- Fix: updated `pre_lce` `hf_overrides` to `{"max_position_embeddings": 262144, "max_seq_len": 262144}` and forwarded `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` (via `EVAL_RUNTIME_ENV_KEYS`). Resubmitted `pre_lce` as `/benfeuer/mochilce-eval-pre-lce-r2`.

