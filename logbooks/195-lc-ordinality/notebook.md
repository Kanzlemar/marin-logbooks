---
title: "Long-context ordinal-binding RL dataset"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/195"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/162"
research_branch: "codex/195-lc-ordinality"
marin_base_revision: "39d199dee5c95ce1a1ca558f998199ce68385d6c"
status: active
---

# Long-context ordinal-binding RL dataset

## Question and decision criteria

Mochi SFT/SFT2 scores 38.5–38.8 on December-policy MRCR (≤64K) versus Inkling 2 Small's 88.7. Per-row failure analysis showed 90% of Mochi's failures are verbatim copies of the wrong matching instance, strongly biased toward the most recent instance (55–72% success on the last ordinal vs 4–26% on earlier ordinals).

Program plan ([marin-logbooks#195](https://github.com/marin-community/marin-logbooks/issues/195)):

1. Repeat the per-ordinal MRCR failure analysis on Snowball v0.1 and Snowball v0.2 December MRCR rows.
2. Build a synthetic RL dataset on `#162` long-context documents (`2026.12.23-r4`) targeting long-context ordinal binding across inserted and mined instances, five task types (count, k-th, k-th-from-last, relative, ordered list), 2–16 instances, spread/clustered/late-heavy placements, and chat/document/agent-trace formats without copying MRCR templates. Verify programmatic binary exact-match graders against oracle, copy-last, and copy-random baselines.
3. Publish the dataset to private `open-athena` Hugging Face storage (OpenMDW 1.1) and declare it as a standard Marin RL data source on a draft PR.
4. Propose a small Snowball RL ablation against a matched control on `#195` (launch gated on coordinator approval).

## Chronological log

### 2026-12-28 — Setup and Step 1 launch (Snowball v0.1 / v0.2 MRCR analysis + #162 haystack probe)

- Branched `codex/195-lc-ordinality` from Marin `39d199dee5c95ce1a1ca558f998199ce68385d6c`.
- Located December-policy (`marin-2026-12-10`) MRCR candidate runs for Snowball v0.1 (`marin-snowball-67b-a2b-v0.1`) and Snowball v0.2 (`snowball-arm-a-doom-rlvr-step40`, plus any newer `v0.2` directory in `s3://marin-us-east-02a/marin/evals/`).
- Prepared `logbooks/195-lc-ordinality/scripts/step1_snowball_mrcr.py` to run as an interactive in-region CPU job on `cw-us-east-02a`:
  - Inspects `record.json` across candidate Snowball December MRCR runs and selects the canonical succeeded v0.1 and v0.2 runs.
  - Runs the same per-bin, per-needle, per-ordinal, and all-turn failure-class matching analysis used for Mochi, writing bounded per-row extracts to `s3://marin-us-east-02a/marin/evals/_analysis/lc-ordinality/`.
  - Inspects `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/` (`data-262k.json`, `SUMMARY.md`, and representative cache layouts) to plan Step 2 haystack sampling.
