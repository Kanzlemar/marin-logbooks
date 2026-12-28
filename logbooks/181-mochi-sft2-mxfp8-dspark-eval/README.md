# Mochi SFT2 (`step-404731`) MXFP8 + DSpark `k=4` + Sticky Routing + 7200s Tool-Clock Archive

Coordinating issue: `marin-community/marin-logbooks#181`

## What Is In This Branch

This research branch preserves the exact merged evaluation tree (`0b1608ff3a59` + Daytona sandbox lifecycle & `WORKER_TIMEOUT=None` retry fixes) plus the offline MXFP8 quantization/validation scripts from `mochi-mxfp8`:

- **Merged PRs:**
  - `marin-community/marin#13875`: `RolloutLimits.total_tool_time` and `AgentTimeoutClock.TOOL` (cumulative tool-turn clock, still grades on expiry per `#10197`).
  - `marin-community/marin#13876`: Raise Rigging Prometheus `sample_limit` to `8192` so DP16/DP8 Mochi servers do not drop vLLM telemetry.
  - `marin-community/marin#13877`: Thread `X-Session-ID` via `ContextVar` in `rolloutengine` for DP-rank sticky routing.
  - `marin-community/marin#13878`: DSpark speculative decoding (`k=4`), `router: {}`, and `tb2` dedicated-server isolation in curated eval configs.
  - `marin-community/marin#13930`: Draft PR removing the hardcoded 36h `WORKER_TIMEOUT` in `dataset_evaluator` / `task_worker`.
  - `marin-community/vllm#156`: Offline `compressed-tensors` MXFP8 support in `GrugMoeForCausalLM` (inlined in `lib/marin/src/marin/inference/vllm_wheel_entrypoint.py` for this sweep until a combined GPU wheel is cut).
- **Serving & Policy Configs:**
  - `experiments/evaluation/serve/models/open-athena/Mochi-SFT2-step404731-MXFP8.yaml`
  - `experiments/evaluation/policy/versions/marin_2026_12_10_tool7200/{policy.py,evaluations.yaml}`
  - `logbooks/181-mochi-sft2-mxfp8-dspark-eval/configs/{ablation-tb2-tool-clock.yaml,model-mochi-sft2-step404731-dec.yaml}`
- **Offline MXFP8 Compression & Validation Scripts:**
  - `scripts/mochi_mxfp8/quantize_mxfp8.py`
  - `scripts/mochi_mxfp8/make_experts_only_from_mxfp8.py`
  - `scripts/mochi_mxfp8/patch_vllm_grugmoe_mxfp8.py`
  - `scripts/mochi_mxfp8/validate_mxfp8.py`
  - `scripts/mochi_mxfp8/run_pair_validation.py`
  - `scripts/mochi_mxfp8/test_quantize_mxfp8.py`
- **Manifest of S3 Eval Records:** `evidence/eval_records_manifest.csv`

## Reproduce

### 1. Produce Experts-Only MXFP8 Checkpoint (In-Region on `cw-us-east-08a`)

```bash
uv run python scripts/mochi_mxfp8/quantize_mxfp8.py \
  --src s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf \
  --dst s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf-mxfp8 \
  --experts-only \
  --scale-mode mse
```

### 2. Validate MXFP8 vs BF16 Logprobs (8× GB200 DP8/EP8, `--moe-backend=deep_gemm`)

```bash
uv run python scripts/mochi_mxfp8/validate_mxfp8.py \
  --endpoint http://<server>/v1 \
  --model mochi-sft2-step404731-mxfp8 \
  --output mxfp8_experts_only_outputs.json
```

### 3. Run the 23-Family `marin-2026-12-10-tool7200` Re-Eval (on `cw-us-east-08a`)

```bash
uv run python -m experiments.evaluation.policy.cli launch \
  --policy marin-2026-12-10-tool7200 \
  --model experiments/evaluation/serve/models/open-athena/Mochi-SFT2-step404731-MXFP8.yaml \
  --cluster marin \
  --region us-east-08a \
  --priority interactive \
  --secret-ref secret/tasks/users/me/hf \
  --secret-ref secret/tasks/users/me/evals
```

### 4. Key Iris Job Roots (`cw-us-east-08a`)

- Combined 23-family MXFP8+DSpark+sticky+7200s roots:
  - `/benfeuer/eval-20261225-201948-mochi-sft2-step404731-mxfp8-13aa35370753460c8deb31ef59fa1d90-51e87fd3` (Server 1: chat families)
  - `/benfeuer/eval-20261225-201948-mochi-sft2-step404731-mxfp8-9ea78661df5e4bad9927bde4bf914daa-e48f1ff7` (Server 2: agent families)
  - `/benfeuer/eval-20261225-201948-mochi-sft2-step404731-mxfp8-2a6b62911b124b91bba7552149c71f33-b9eda244` (Server 3: initial `tb2`)
  - `/benfeuer/eval-20261227-030453-mochi-sft2-step404731-mxfp8-6e66cd6ae79941d1b627c2461e67641e-4615e21b` (resumed `tb2`, sealed at `242/267 = 90.64%`)
- BF16 single-variable `tb2-tool-clock` ablation roots:
  - `/benfeuer/eval-20261225-142540-mochi-sft2-step404731-75b14f70896c4f3085adf97abe303341-6fd4abcf` (initial 36h run)
  - `/benfeuer/eval-20261227-030556-mochi-sft2-step404731-35129f12a7d04d47856d0dd5bbd45576-f3e87cfd` (resumed, sealed at `243/267 = 91.01%`)
- 4-arm GB200 serving benchmarks (`step-404731` BF16 vs MXFP8 + `#13876`–`#13878`):
  - `/benfeuer/mochi-serving-b-4arm-sft2-mxfp8` (Arms A & B)
  - `/benfeuer/mochi-serving-b-arms-cd-mxfp8` (Arm C: 8× GB200 MXFP8)
  - `/benfeuer/mochi-serving-b-arm-d-mxfp8-16gpu` (Arm D: 16× GB200 MXFP8)
  - `/benfeuer/mochi-serving-b-arms-ce-10m-v2` (Arms C & E 10m replay + FP8 KV logprob check)
  - `/benfeuer/mochi-serving-b-arm-g-tp4-4gpu-10m-v2` & `/benfeuer/mochi-serving-b-arm-g2-tp2-8gpu-10m` (Arms G & G2 via `marin-community/vllm#157`)
