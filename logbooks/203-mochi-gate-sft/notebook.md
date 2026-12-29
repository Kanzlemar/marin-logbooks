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
  - "https://github.com/marin-community/marin/issues/12586"
  - "https://github.com/marin-community/marin/issues/12738"
research_branch: "codex/203-mochi-gate-sft"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Mochi SFT attention-gate imbalance investigation

## Question and decision criteria

- **Goal and why it matters:** Determine whether something in Mochi's SFT recipe or SFT data creates or amplifies the learned per-head `attn_gate` imbalance found in `#198` (during strict loops in Mochi SFT2 `step-404731`, `attn_gate` opens on copying head `L46H02` by `+0.34` and closes on anti-copy brake heads `L46H00` `-0.30`, `L45H27` `-0.35`, `L40H27` `-0.24`, `L46H12` `-0.46`; statically rescaling 6 heads halved strict loops). Knowing *when* along the training lineage the gate asymmetry arises and *which* recipe/data factor drives it decides what cheap SFT ablation to test before the next SFT run.
- **Scope boundary:** Peer lane `mochi-loop-v2` (`codex/203-mochi-loop-v2`) owns the inference-time circuit and intervention work on `#203`. This lane (`mochi-gate-sft`) owns only the training-cause investigation.
- **Lineage checkpoints to measure (frozen `#198` v2 trace set, 372 traces = 170 strict/control pairs + 32 rambling):**
  1. Pre-LCE base `step-390251` (merged 11-checkpoint hyperball average)
  2. Post-LCE base `step-393491` (262K context extension with log-scaling)
  3. SFT1 `step-400407` (`hero-sft-fullab-step393k-v2`)
  4. SFT2 `step-404731` (`mochi-sft2-ricardo-lean-repair-books`, activations already sealed in `#198` `activations/v2`)
  5. Big Mochi RL `step-200` (if HF export is accessible)
- **Evidence needed to choose:**
  1. Exact per-head gate mean, gate DiD during loops, copier-vs-brake asymmetry, and `attn_gate` parameter norms across the full lineage.
  2. Config diff across pretraining, LCE, SFT1, and SFT2 (optimizer routing, LR/WD, loss masking, packing/cross-doc masking, sequence length vs 2,048 sliding window, LR schedule, z-loss, epochs).
  3. Per-source SFT1 and SFT2 data scan using the `#198` exact period detector (verbatim repeated spans, length truncation, near-duplicate repeats across epochs).
  4. Ranked hypotheses and 1–3 cheap continuation test proposals (no training launched without explicit approval).

## Baseline

- **Date:** 2026-12-29
- **Reference `#198` SFT2 (`step-404731`) activations:** `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2/` on frozen trace set `s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2/trace_set.jsonl.gz` (SHA-256 uncompressed `004d22622192103e63c9f7844408033285ab7c8e4f9f09303cb749d756068435`).
- **Known `#115` December-policy 23-benchmark loop rates (R9+G1 stratified judge):**
  - Mochi SFT1 (`step-400407`): `32.7%` any-loop macro (`24.2%` strict, `8.4%` rambling; `21.4%` lex-confirmed strict).
  - Mochi SFT2 (`step-404731`): `32.0%` any-loop macro (`22.0%` strict, `10.0%` rambling; `18.5%` lex-confirmed strict).
  - Big Mochi RL (`step-200`): `25.7%` any-loop macro (`8.2%` strict, `17.5%` rambling).

## Entries

### 2026-12-29 12:45 UTC - Branch setup and Step 1a weight-norm / checkpoint discovery scripts

- **Question:** Verify all 5 lineage checkpoint URIs (and locate Big Mochi RL step-200 HF export), extract `attn_gate` parameter norms and cross-checkpoint weight deltas via in-region CPU byte-range reads, and prepare the teacher-forced Megatron forward-pass runner for the non-SFT2 checkpoints.
- **Next action:** Push initial scripts, launch CPU weight-norm + URI discovery job (`/benfeuer/gatesft-probe-weights-v1`), and then submit 16× GB200 forward passes for the verified lineage checkpoints.

## Final decision

Pending lineage measurements, recipe audit, and SFT data scan.
