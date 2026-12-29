---
title: "Mochi SFT attention-gate imbalance investigation (#203)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/181"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/77"
  - "https://github.com/marin-community/marin/issues/8818"
  - "https://github.com/marin-community/marin/pull/8833"
  - "https://github.com/marin-community/marin/issues/8089"
  - "https://github.com/marin-community/marin/issues/12586"
  - "https://github.com/marin-community/marin/issues/12738"
research_branch: "codex/203-mochi-gate-sft"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Mochi SFT attention-gate imbalance investigation

## Question and decision criteria

- **Goal and why it matters:** Determine whether Mochi's SFT recipe or SFT data creates or amplifies the learned per-head `attn_gate` imbalance found in `#198` (during strict loops in Mochi SFT2 `step-404731`, `attn_gate` opens on copying head `L46H02` by `+0.34` and closes on anti-copy brake heads `L46H00` `-0.30`, `L45H27` `-0.35`, `L40H27` `-0.24`, `L46H12` `-0.46`; statically rescaling 6 heads halved strict loops).
- **Scope boundary:** Peer lane `mochi-loop-v2` (`codex/203-mochi-loop-v2`) owns the inference-time circuit and intervention work on `#203`. This lane (`mochi-gate-sft`) owns only the training-cause investigation.
- **Lineage checkpoints measured (frozen `#198` v2 trace set, 372 traces = 170 strict/control pairs + 32 rambling):**
  1. `pre_lce_390251`: `s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1`
  2. `post_lce_393491`: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf`
  3. `sft1_400407`: `s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1`
  4. `sft2_404731`: `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf` (activations reused directly from `#198` `activations/v2`)
  5. `rl_200`: `s3://marin-us-east-02a/marin/users/dlwh/checkpoints/mochi-rl/train-long-levanter-10rack-b0b13b7b6d-in-59542a09-resume-step-160/2026.11.25/exports/global_step_200/policy`

## Baseline

- **Date:** 2026-12-29
- **Frozen trace set (`#198` v2):** `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2/trace_set.jsonl.gz` (SHA-256 uncompressed `004d22622192103e63c9f7844408033285ab7c8e4f9f09303cb749d756068435`; 372 traces, `max_eval_len=24,576`).
- **Known `#115` December-policy 23-benchmark loop rates (R9+G1 stratified judge):**
  - Mochi SFT1 (`step-400407`): `32.7%` any-loop macro (`24.2%` strict, `8.4%` rambling; `21.4%` lex-confirmed strict).
  - Mochi SFT2 (`step-404731`): `32.0%` any-loop macro (`22.0%` strict, `10.0%` rambling; `18.5%` lex-confirmed strict).
  - Big Mochi RL (`step-200`): `25.7%` any-loop macro (`8.2%` strict, `17.5%` rambling).

## Entries

### 2026-12-29 12:55 UTC - Milestone 1: 5-checkpoint lineage gate measurement & recipe audit

- **Question:** Does the copier-vs-brake `attn_gate` asymmetry originate in pretraining and grow during SFT, appear only in SFT, or grow at SFT2? What happens under Big Mochi RL step 200? Which recipe settings differ across pretraining, LCE, SFT1, SFT2, and RL?
- **Published source revisions:**
  - Probe & forward runner: `981b933128e`
  - 5-checkpoint paired analysis: `20bafefc5fd`
- **Jobs executed (all in-region `cw-us-east-08a`, `BATCH`, TP1/EP16/BF16 for GPU):**
  - `/benfeuer/gatesft-probe-weights-v1` (CPU, succeeded 86.9s): byte-range extraction of all 48×48×6144 `attn_gate.weight` tensors across all 5 checkpoints -> `s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/weights/lineage_gate_weights.json`.
  - `/benfeuer/gatesft-fwd-pre-lce-390251` (16× GB200, succeeded 250.0s) -> `s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/activations/pre_lce_390251/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-fwd-post-lce-393491` (16× GB200, succeeded 268.9s) -> `.../activations/post_lce_393491/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-fwd-sft1-400407` (16× GB200, succeeded 245.7s) -> `.../activations/sft1_400407/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-fwd-rl-200` (16× GB200, succeeded ~250s) -> `.../activations/rl_200/attn_gates_v1.npz`.
  - `/benfeuer/gatesft-analyze-lineage-v2` (CPU, succeeded 7.4s) -> `s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/analysis/lineage_gate_report_v2.json`.

#### Result 1: Per-head gate DiD, absolute gate operating point, and LM entropy across the 5-checkpoint lineage (`n = 170` matched strict/control pairs)

| Checkpoint | `L46H02` DiD (copier) | `L46H00` DiD (brake) | `L45H27` DiD (brake) | `L40H27` DiD (brake) | `L46H12` DiD (brake) | Core Asym (`H02 − 4 brakes`) | Onset Asym | Global `P>2k` Asym | `L46H02` abs (`ctrl -> loop`) | `L46H00` abs (`ctrl -> loop`) | Abs Loop Gap (`H02 − H00`) | `in_loop` Entropy | `#115` Strict Loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pre-LCE base (`390251`)** | `+0.257` | `-0.302` | `-0.283` | `-0.288` | `-0.432` | **`+0.583`** | `+0.353` | `-0.243` | `1.288 -> 1.667` | `1.194 -> 0.852` | `+0.815` | `0.00901` | — |
| **Post-LCE base (`393491`)** | `+0.274` | `-0.321` | `-0.292` | `-0.286` | `-0.440` | **`+0.609`** | `+0.367` | `-0.257` | `1.269 -> 1.661` | `1.202 -> 0.838` | `+0.823` | `0.00866` | — |
| **SFT1 (`400407`)** | `+0.322` | `-0.331` | `-0.288` | `-0.266` | `-0.441` | **`+0.654`** | `+0.376` | `-0.200` | `1.198 -> 1.623` | `1.272 -> 0.911` | `+0.712` | `0.00862` | `24.2%` |
| **SFT2 (`404731`)** | `+0.342` | `-0.300` | `-0.352` | `-0.241` | `-0.458` | **`+0.680`** | `+0.416` | `-0.154` | `1.196 -> 1.672` | `1.203 -> 0.828` | **`+0.844`** | **`0.00445`** | `22.0%` |
| **Big Mochi RL (`200`)** | `+0.388` | `-0.317` | `-0.287` | `-0.260` | `-0.418` | `+0.709` | `+0.391` | `-0.195` | **`1.040 -> 1.543`** | **`1.394 -> 1.055`** | **`+0.488`** | **`0.01862`** | **`8.2%`** |

Paired transition tests (`n = 170` pairs):
- `pre_lce -> post_lce`: Core Asym `+0.0257 ± 0.0070` (`p = 2.3e-11`), `L46H02` `+0.0171` (`p = 7.4e-8`), global `P>2k` `-0.0138` (`p = 0.022`), `in_loop` entropy `-0.00035` (`p = 0.25`, NS).
- `post_lce -> sft1`: Core Asym **`+0.0451 ± 0.0276` (`p = 1.6e-3`)**, `L46H02` **`+0.0484` (`p = 2.5e-5`)**, global `P>2k` **`+0.0575` (`p = 1.9e-5`)**, `in_loop` entropy `-0.00003` (`p = 0.93`).
- `sft1 -> sft2`: Core Asym `+0.0260 ± 0.0279` (`p = 0.070`), `L46H02` `+0.0196` (`p = 0.087`), global `P>2k` **`+0.0458` (`p = 1.4e-4`)**, **`in_loop` entropy `-0.00417` (`p = 2.5e-7`, cut in half!)**, absolute in-loop `L46H02 − L46H00` gap worsens `+0.712 -> +0.844` (`+0.132`!), onset asymmetry jumps `+0.376 -> +0.416`.
- `pre_lce -> sft2` (cumulative): Core Asym **`+0.0968 ± 0.0296` (`p = 1.4e-9`, +16.6%)**, `L46H02` **`+0.0852` (`p = 8.1e-10`, +33.1%)**, global `P>2k` **`+0.0895` (`p = 2.2e-6`)**, `in_loop` entropy `-0.00456` (`p = 3.5e-8`, -51%).
- `sft1 -> rl_200`: `L46H02` baseline gate drops `-0.158` (`1.198 -> 1.040`) and in-loop drops `-0.080` (`1.623 -> 1.543`); `L46H00` brake baseline gate rises `+0.122` (`1.272 -> 1.394`) and in-loop rises `+0.144` (`0.911 -> 1.055`); absolute in-loop `L46H02 − L46H00` gap drops **`-0.224`** (`+0.712 -> +0.488`); **`in_loop` entropy more than doubles (`+0.01000`, `p = 5.0e-24`)**! (Note: `L46H02` *DiD* rises `+0.066` only because RL lowered the baseline `pre_far` gate even more than the in-loop ceiling.)

#### Result 2: `attn_gate.weight` parameter norms and transition rotations

| Checkpoint / Transition | Whole L2 / Diff | Mean Head L2 / Cos | `L46` Mean L2 / Rel Diff | `L46H02` | `L46H00` | `L45H27` | `L46H12` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pre_lce_390251` | `309.00` | `5.2447` | `0.7606` | `0.6422` | `0.6996` | `0.6945` | `0.6476` |
| `post_lce_393491` | `308.99` | `5.2430` | `0.7582` | `0.6412` | `0.6972` | `0.6947` | `0.6429` |
| `sft1_400407` | `309.08` | `5.2429` | `0.7706` | `0.6491` | `0.7155` | `0.7193` | `0.6480` |
| `sft2_404731` | `309.09` | `5.2430` | `0.7706` | `0.6502` | `0.7158` | `0.7203` | `0.6487` |
| `rl_200` | `309.08` | `5.2429` | `0.7707` | `0.6492` | `0.7154` | `0.7193` | `0.6481` |
| *`pre_lce -> post_lce`* | `3.87 (1.25%)` | `cos 0.9995` | `rel 6.20%` | `rel 4.91%` | `rel 4.40%` | `rel 6.28%` | `rel 5.69%` |
| *`post_lce -> sft1`* | **`8.60 (2.78%)`** | `cos 0.9956` | **`rel 19.45%`** | **`14.86%`** | **`15.46%`** | **`20.07%`** | **`18.86%`** |
| *`sft1 -> sft2`* | `1.60 (0.52%)` | `cos 0.9998` | `rel 4.71%` | `5.45%` | `5.16%` | `4.66%` | `4.25%` |
| *`sft1 -> rl_200`* | **`0.31 (0.10%)`** | `cos 1.0000` | **`rel 0.44%`** | `0.66%` | `0.44%` | `0.46%` | `0.51%` |

Key structural insight:
1. Whole-tensor `attn_gate` norm barely grows after pretraining (`309.00 -> 309.09`, dominated by early layers `L1–L5` with L2 ~8–10 vs `L46` with L2 `0.76`).
2. **In Layer 45–46, SFT1 rotated `attn_gate.weight` by `14.9%–20.1%` (`~4×` larger than LCE or SFT2)** — directly explained by SFT1's `4.33×` elevated `adam_lr = 3.2905e-5` with `warmup=0` and `WD=0`.
3. **In `rl_200`, `attn_gate.weight` moved by only `0.44%` (`cos = 1.0000`), yet RL shifted the Layer 46 gate operating point dramatically (`L46H02` `-0.158` ctrl / `-0.080` loop, `L46H00` `+0.122` ctrl / `+0.144` loop, `in_loop` entropy `2.16×` higher)!** That proves the gate operating point is strongly controlled by the **upstream residual stream `x`** entering `2*sigmoid(x @ attn_gate)` as well as by `attn_gate` itself.

#### Result 3: Complete Recipe Audit (Pretraining vs LCE vs SFT1 vs SFT2 vs RL-200)

| Knob | Pretraining (`0 -> 390251`) | LCE (`390251 -> 393491`) | SFT1 (`393491 -> 400407`, `hero-sft-fullab-step393k-v2`) | SFT2 (`400407 -> 404731`, `ricardo-lean-repair-books`) | Big Mochi RL (`step 200`) |
|---|---|---|---|---|---|
| **`attn_gate` optimizer** | Unconstrained `Adam` (matrices on Frobenius-hyperball `MuonH`) | Unconstrained `Adam` | Unconstrained `Adam` (restored pretrain moments, `β2=0.95, ε=6.04e-15`) | Unconstrained `Adam` (restored SFT1 moments, `β2=0.95, ε=6.04e-15`) | Unconstrained `Adam` (fresh moments, `β2=0.95, ε=1e-8`) |
| **MuonH peak LR** | `3.2905e-3` -> `1.645e-4` (5%) | `1.645e-4` -> `3.2905e-5` (1%) | `3.2905e-5` -> `3.29e-6` (10% linear decay) | `1.4030e-5` (sqrt-scaled for 5.5× smaller batch) -> `1.40e-6` | `1.0e-5` |
| **Adam peak LR (`attn_gate`)** | `7.5935e-4` (`muon / 4.333`) -> `3.797e-5` | `3.797e-5` -> `7.5935e-6` | **`3.2905e-5` (`= muon_lr`, 4.33× higher ratio; instant 4.33× jump from LCE end!)** | `3.2377e-6` (`muon / 4.333`, **10.16× lower than SFT1**) | `2.3077e-6` (`muon / 4.333`) |
| **Warmup** | Pretrain warmup | None | **None (`warmup=0`)** | 2% `ResumeWarmup` (86 steps from `0.1×`) | N/A |
| **Gate/Router WD** | `0.02` linear -> `0.0` (on from step 58k, PR #8833; hits `0.0` at 390,251) | `0.0` (past `num_train_steps`) | **`0.0`** | **`0.0`** | `0.0` |
| **Gate init** | `zeros((D, H))` (`gate = 1.0`) | Inherited | Inherited | Inherited | Inherited |
| **Loss masking** | All-position | All-position | **ALL-POSITION (`TextLmDatasetFormat`, `loss_weight = 1` on prompts, tool outputs, file dumps!)** | **Assistant-only** (`ChatLmDatasetFormat(mask_user_turns=True)`) on 90% SFT; all-pos on 10% clean books | RL policy gradient on sampled assistant tokens only |
| **Packing & cross-doc mask** | `block_cross_document_attention=True` (default); unpacked stream | `block_cross_document_attention=True`; length-skewed 4× `>65k` | `block_cross_document_attention=True`, `pack=262,144`; **pre-#12784** (last token still predicted next doc's BOS) | `block_cross_document_attention=True`, `pack=256`, `lookahead=128`; **post-#12784** (zero cross-segment loss) | Sample packing (`flash_attn`), cross-doc isolated |
| **Context vs SW=2048** | `4K -> 16K -> 65K`; 36 local (`SW=2048`) + 12 global no-RoPE | `262,144` (log-scaling floor 65,536, `α=0.1, p=2.0`) | `262,144` (`128×` SW=2048; same log-scaling) | `262,144` (`128×` SW=2048; same log-scaling) | `65,536` (`16K` max new tokens/turn) |
| **z-loss / regularizers** | `z_loss=1e-4`, `clip=1.0` (from step 356k), router bias `UPDATE` | `z_loss=1e-4`, `clip=1.0`, router bias `UPDATE` | `z_loss=1e-4`, `clip=1.0`, `router_bias=FROZEN`, `CF=1.625` (0.58–0.94% drops), special-token LM-head LR `√32×` | `z_loss=1e-4`, `clip=1.0`, `router_bias=FROZEN`, `CF=1.625`, `reseed_special_tokens=False` | TIS off-policy correction, `moe_router_replay=True`, no clip |
| **Tokens / Epochs** | 18T tokens (`<= 8` epochs/cell) | 149.5B tokens (3,240 × 176 × 262k) | 319.1B tokens (6,916 × 176 × 262k): **1.0 epoch** of 216 10.05 stores (79.6%) + 20.4% Harrier replay | 36.27B tokens (4,324 × 32 × 262k): **5.17 epochs** of 6.32B unique SFT tokens (90%) + 0.30 epochs clean books (10%) | 200 RL updates (online rollouts) |

- **Next action:** Complete SFT1/SFT2 data scan (`/benfeuer/gatesft-scan-sft-data-v2`), rank all hypotheses by evidence, and propose 1–3 cheap SFT continuation tests.

## Final decision

Pending SFT data scan completion and hypothesis synthesis.
