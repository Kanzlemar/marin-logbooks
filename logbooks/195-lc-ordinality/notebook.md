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
- Prepared `logbooks/195-lc-ordinality/scripts/step1_snowball_mrcr.py` to run as an interactive in-region CPU job on `cw-us-east-02a` (`/benfeuer/lc-ordinality-step1-mrcr`, commit `89e8d63f020b`).

### 2026-12-28 — Step 1 results: Snowball v0.1, v0.2, and v0.2-SFT December MRCR analysis

Job: `/benfeuer/lc-ordinality-step1-mrcr` (interactive CPU on `cw-us-east-02a`, succeeded in 10m10s, source `89e8d63f020b`).
Artifact: `s3://marin-us-east-02a/marin/evals/_analysis/lc-ordinality/snowball_mrcr_per_row.parquet` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fevals%2F_analysis%2Flc-ordinality%2Fsnowball_mrcr_per_row.parquet)), 3,588 rows (3 × 1,196 eligible ≤64K MRCR rows; 1,204 >64K excluded by cohort `group_filter`, identical across models).

Runs analyzed:
- **Snowball v0.1**: `policy-marin-2026-12-10-marin-snowball-67b-a2b-v0.1-mrcr-cd6fafad69269b1c93c5e452970dad32-f6e7bcf5432c-a1` (`open-athena/Marin-Snowball-67B-A2B-v0.1`, DP4, 131K)
- **Snowball v0.2**: `policy-marin-2026-12-10-snowball-arm-a-doom-rlvr-step40-mrcr-48d741562fa61c1439e204038cf25693-f9f27e6461a3-a1` (`open-athena/snowball-arm-a-doom-rlvr-step40`, v0.2 anchor, DP4, 131K)
- **Snowball v0.2 SFT** (reference): `policy-marin-2026-12-10-snowball-67b-a2b-packed-sft-262k-2026-12-17-mrcr-75e8d8dabfa57879c88779882c63794a-8bae30cc6832-a1` (`packed-snowball-262k-16node/2026.12.17.2/hf/step-654`, DP4, 131K)

Validation: 0 candidate-count mismatches across all 3,588 rows; reconstructed similarity reproduces recorded `accuracy` within 0.02 on 99.6% (v0.1), 94.8% (v0.2), and 99.5% (v0.2-SFT); `has_think=0.0000`; `max_tokens=4096` on every row.

#### Overall and by bin × needle count

| Model | Overall | 8K | 16K | 32K | 64K | 2n | 4n | 8n | Prefix hit | Length stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Snowball v0.1 | 0.2135 | 0.236 | 0.215 | 0.216 | 0.185 | 0.346 | 0.179 | 0.117 | 0.9774 | 4 |
| Snowball v0.2 | 0.2842 | 0.319 | 0.316 | 0.324 | 0.176 | 0.464 | 0.241 | 0.150 | 0.9490 | 38 |
| Snowball v0.2 SFT | 0.2926 | 0.316 | 0.298 | 0.316 | 0.239 | 0.478 | 0.255 | 0.146 | 0.9833 | 21 |

#### Mean MRCR score (≥0.9 rate) by requested ordinal

**Snowball v0.1:**

| Needles | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | .235 (.151) | **.458 (.386)** | | | | | | |
| 4 | .095 (.021) | .108 (.019) | .168 (.066) | **.362 (.272)** | | | | |
| 8 | .097 (.020) | .083 (.022) | .080 (.000) | .078 (.000) | .118 (.037) | .097 (.019) | .148 (.061) | **.223 (.132)** |

**Snowball v0.2:**

| Needles | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | .254 (.161) | **.675 (.614)** | | | | | | |
| 4 | .146 (.041) | .123 (.019) | .211 (.104) | **.509 (.457)** | | | | |
| 8 | .073 (.000) | .102 (.022) | .072 (.000) | .090 (.000) | .103 (.019) | .114 (.019) | .176 (.082) | **.451 (.358)** |

**Snowball v0.2 SFT:**

| Needles | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | .247 (.161) | **.712 (.660)** | | | | | | |
| 4 | .140 (.031) | .189 (.095) | .202 (.094) | **.513 (.413)** | | | | |
| 8 | .084 (.000) | .130 (.044) | .098 (.020) | .069 (.000) | .103 (.037) | .085 (.019) | .149 (.041) | **.435 (.377)** |

#### Failure breakdown (score ≤ 0.5) and recency collapse

| Failure class | Snowball v0.1 (1000/1196) | Snowball v0.2 (920/1196) | Snowball v0.2 SFT (902/1196) |
| --- | ---: | ---: | ---: |
| Wrong ordinal (verbatim ≥0.85) | 395 (39.5%) | 449 (48.8%) | 543 (60.2%) |
| Partial other turn (0.40–0.85) | 276 (27.6%) | 202 (22.0%) | 153 (17.0%) |
| Partial right instance (0.40–0.85) | 237 (23.7%) | 171 (18.6%) | 137 (15.2%) |
| Nonce missing | 27 (2.7%) | 61 (6.6%) | 20 (2.2%) |
| Regenerated / hallucinated | 43 (4.3%) | 28 (3.0%) | 18 (2.0%) |
| Wrong request type (≥0.85) | 19 (1.9%) | 8 (0.9%) | 20 (2.2%) |
| Truncated | 2 (0.2%) | 1 (0.1%) | 11 (1.2%) |

Among `wrong_ordinal` failures, share picking the **last** matching needle (mean selected 1-indexed position):
- Snowball v0.1: 2n **80.6%** (1.81), 4n **76.0%** (3.58), 8n **59.8%** (7.08)
- Snowball v0.2: 2n **87.8%** (1.88), 4n **72.7%** (3.49), 8n **69.1%** (7.09)
- Snowball v0.2 SFT: 2n **82.8%** (1.83), 4n **74.9%** (3.52), 8n **67.0%** (7.24)

#### Interpretation & `#162` haystack probe

1. Snowball v0.1 and v0.2 exhibit the exact same recency-collapse ordinal-binding failure as Mochi, and even more severely on early ordinals (v0.2 scores 0.0% ≥0.9 on 1st/3rd/4th of 8 needles, vs 35.8% on 8th of 8).
2. Existing v0.2 RL did not improve ordinal binding over v0.2 SFT (0.2926 → 0.2842), and v0.2 also shows a 64K drop (0.324 at 32K → 0.176 at 64K), supporting the two-target test (`#162` LCE r4 checkpoint + v0.2/v0.25).
3. `#162` `2026.12.23-r4` (`s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/data-262k.json`) exposes 164 Levanter `flat_cache` components under `s3://marin-us-east-02a/marin/lcemix/caches-r4/2026.12.23/` spanning prose (`a/`), single-file code (`b1/`), cross-repo contexts (`crossrepo/`), and replay (`d/`), tokenized with `marin-community/marin-tokenizer`.

### 2026-12-28 — Step 2 complete: `#162` r4 dataset build (8,000 train + 600 eval) and verifyit grader verification

- Probe job: `/benfeuer/lc-ordinality-probe-r4` (interactive CPU on `cw-us-east-02a`, 52s, succeeded). Confirmed `marin-community/marin-tokenizer`, verified `starcoder2_ir_python` is LLVM IR while `crossrepo/prod_v1_band_topup` and `crossrepo/prod_v1_topup` contain clean `File: <path>` multi-file Python repositories.
- Build job: `/benfeuer/lc-ordinality-build-v1` (BATCH CPU on `cw-us-east-02a`, 16 CPU / 64 GB RAM, 1h39m, succeeded; source `60357705feb`).
- Artifacts: `s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v1/`:
  - `train.parquet` (8,000 rows, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Flc-ordinality%2F2026.12.28-v1%2Ftrain.parquet))
  - `eval.parquet` (600 rows, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Flc-ordinality%2F2026.12.28-v1%2Feval.parquet))
  - `teacher_sample_400.parquet` (400 stratified rows, [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Flc-ordinality%2F2026.12.28-v1%2Fteacher_sample_400.parquet))
  - `build_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Flc-ordinality%2F2026.12.28-v1%2Fbuild_report.json))

#### Composition (strictly document-disjoint: 2,716 train source docs vs 279 eval source docs, 0 overlap)

| Split | Total | Inserted / Mined | Doc / Chat / Agent-trace | `count` / `kth` / `kth_from_last` / `relative` / `ordered_list` | `8k` / `16k` / `32k` / `64k` / `128k` | Early-half ord | Last-ord share |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| `train` | 8,000 | 4,800 / 3,200 | 3,286 / 2,423 / 2,291 | 1,418 / 2,261 / 1,468 / 1,395 / 1,458 | 1,702 / 2,070 / 2,172 / 1,541 / 515 | 67.0% | 6.7% |
| `eval` | 600 | 360 / 240 | 259 / 172 / 169 | 107 / 173 / 100 / 118 / 102 | 112 / 154 / 168 / 125 / 41 | 70.1% | 4.9% |
| `teacher_400` | 400 | 202 / 198 | 132 / 137 / 131 | 79 / 81 / 81 / 80 / 79 | 80 / 82 / 81 / 82 / 75 | 66.9% | 6.6% |

Instance counts span `2..16`; inserted placements are balanced across `spread` (1,600), `clustered` (1,594), and `late_heavy` (1,606); domains span prose (3,493), crossrepo (3,380), and code (1,127).

#### Programmatic `verifyit` `ExactSpec` grader verification (0 failures across all 8,600 rows)

| Baseline / Check | Train (8,000) | Eval (600) | Contract |
| --- | --- | --- | --- |
| Oracle bare (`gold`) | 8,000 / 8,000 (100.0%) | 600 / 600 (100.0%) | Must be 1.0 |
| Oracle `\boxed{gold}` | 8,000 / 8,000 (100.0%) | 600 / 600 (100.0%) | Must be 1.0 |
| Oracle prose + `\boxed{gold}` | 8,000 / 8,000 (100.0%) | 600 / 600 (100.0%) | Must be 1.0 |
| Empty reply | 8,000 / 8,000 score 0.0 | 600 / 600 score 0.0 | Must be 0.0 |
| Copy last instance | 343/343 = 1.0 when gold; 7,657/7,657 = 0.0 when not (4.29% overall) | 19/19 = 1.0; 581/581 = 0.0 (3.17% overall) | 1 iff coincides |
| Copy random instance | 1,429/1,429 = 1.0 when gold; 6,571/6,571 = 0.0 when not (17.86% overall) | 110/110 = 1.0; 490/490 = 0.0 (18.33% overall) | 1 iff coincides |
| Copy near-miss distractor | 6,608 / 6,608 score 0.0 | 492 / 492 score 0.0 | Must be 0.0 |
| Ordered-list reversed | 1,458 / 1,458 score 0.0 | 102 / 102 score 0.0 | Must be 0.0 |
| Ordered-list truncated | 1,458 / 1,458 score 0.0 | 102 / 102 score 0.0 | Must be 0.0 |

### Step 2b (v1): 4-teacher solvability audit and defect triage

- East (`cw-us-east-02a`, `/benfeuer/lc-ordinality-teacher-audit-east-v2`): Inkling 2 Small `321/386` (**83.2%**, 14 `over_ctx`, `inserted` **99.0%**), Mistral 5 Flash `354/400` (**88.5%**, `inserted` 96.5%, `mined` 80.3%), Muse Spark Open `331/399` (**83.0%**, 1 `over_ctx`, `inserted` 97.0%).
- West (`cw-us-west-01a`, `/benfeuer/lc-ordinality-teacher-audit-west-v2`): DeepSeek V4.1 Flash `346/400` (**86.5%**, `inserted` 97.5%, `mined` 75.3%).
- Zero HTTP errors across 1,600 evaluations; zero GLM-5.3 or Kimi traffic. Merged via `/benfeuer/lc-ordinality-teacher-audit-merge-v1` to `s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v1/teacher_audit_{raw,difficulty}.parquet` and `teacher_audit_summary.json`.
- Audited all 28 all-strong-teacher failures (27 `mined`, 1 `inserted`). Found and fixed 8 concrete defects in `build_dataset.py` (`4e22aa1e2f3`):
  1. Silent target-slot drop when `len(haystack_segments) < num_targets + num_distractors + 2` (`FAIL[11]`, `lcord-train-00557-0bd4187e`) -> fixed `compute_insertion_indices` + added mandatory exact-count & ordinal-order post-render check on every inserted row.
  2. Dropped `mined_rivers` (hidden whitelist + person-name false positives like `Hudson`/`Shannon`) and `mined_elements`; added unambiguous `mined_iso_date` (`YYYY-MM-DD`).
  3. Removed hidden `1700-2099` year restriction in `MONTH_YEAR_RE` (`FAIL[6,19]`).
  4. Rejected borderline month-year formats (day-before-month, `<Month>, <YYYY>`, `<Month> of <YYYY>`), >12 day-date distractors, and >150-paragraph OCR dumps.
  5. Hardened `mined_us_states` against hyphenated `New-York`, state demonyms (`Californian`), `<State> (River|City|County)`, and >150-paragraph slices (`FAIL[3,21,25]`).
  6. Required `bool(sub.handlers)` for `python_topdef_try_except` (excludes `try/finally` without `except`), rejected slices with conditional module-level `def` (`if`/`try`), and capped at `<=100` top-level `def`s (`FAIL[10]`).
  7. Restricted `crossrepo_file_imports_*` to unambiguous top-level `import <mod>` (rejecting slices with `from <mod> import`, `import <mod>.sub`, or nested imports) (`FAIL[15]`).
  8. Added explicit plain-text `\boxed{...}` instruction (no `\text{}`, `\_`, `\ `) and capped `128k` prompts at `<=108K` Marin tokens (`110K` hard ceiling) for 0 `over_ctx` on 131K servers.
- Submitted BATCH rebuild `/benfeuer/lc-ordinality-build-v2` -> `s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v2/`.
- Posted full v1 audit table & defect triage on `marin-logbooks#195#issuecomment-8159460477`.

### Step 2b (v2 CLEARED): Rebuild & 4-teacher solvability verification

- BATCH rebuild `/benfeuer/lc-ordinality-build-v2b` (`48f94a37b21`, 40m43s, succeeded) wrote `s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v2/`:
  - `train.parquet`: 8,000 rows (`4,800` inserted / `3,200` mined; `2,581` unique `#162` docs; `max=109,436` tokens; early-half ordinal share 66.4%, last 7.9%) — **0/8,000** grader + inserted-integrity failures (`oracle` 100%, `copy_last` 5.06%, `copy_random` 17.67%, `distractor` 0/6,932, `ordered_list` rev/trunc 0/1,407).
  - `eval.parquet`: 600 rows (`360` inserted / `240` mined; `259` unique `#162` docs, **0 overlap** with train; `max=109,813` tokens; early-half 69.7%, last 4.2%) — **0/600** failures (`oracle` 100%, `copy_last` 2.83%, `copy_random` 16.00%).
- 4-teacher verification on `2026.12.28-v2/teacher_sample_400.parquet` (`/benfeuer/lc-ordinality-teacher-audit-east-v2data`, `/benfeuer/lc-ordinality-teacher-audit-west-v2data`, `/benfeuer/lc-ordinality-teacher-audit-merge-v2`; 0 HTTP errors across 1,600 evaluations):
  - **Mistral 5 Flash**: **96.75%** (387/400, +8.3pp vs v1; `inserted` 99.5%, `mined` 93.7%, `64k` 98.8%, `128k` 98.4%)
  - **DeepSeek V4.1 Flash**: **95.50%** (382/400, +9.0pp; `inserted` 99.1%, `mined` 91.5%, `64k` 97.5%, `128k` 96.7%)
  - **Muse Spark Open**: **93.00%** (372/400, +10.0pp, 0 `over_ctx`; `inserted` 99.5%, `mined` 85.7%)
  - **Inkling 2 Small**: **92.11%** (362/393, 7 `over_ctx`, +9.0pp; `inserted` 98.1%, `mined` 85.5%)
  - Strong-teacher union solve rate: **393/400 (98.25%)**; **0/211** all-strong-teacher failures in `inserted`. All 7 remaining all-strong-teacher failures (1.75%, all `mined`) inspected and documented on `#195`.
- Posted cleared `v2` table & Atlas handoff on `marin-logbooks#195`.

### Step 3: Atlas ingestion confirmed — ready for RL handoff

- `atlasmgr` ingested `2026.12.28-v2` via draft PR [`marin-community/marin#13970`](https://github.com/marin-community/marin/pull/13970) (Stages 1–9 passed in-region on `cw-us-east-02a`: `openmdw-1.1` permit, 0 rejections, 0 duplicates, 1.0 oracle pass rate, `GOOD` QC on both splits, 0/8,000 contamination, live Postgres promotion to **`Available`**, and `/benfeuer/atlas-ingest-lc-ordinality-verify` `published_artifacts_ok=True`):
  - **`Marin:lc-ordinality/train`** (`Available`, `IntendedUse.TRAIN`, 8,000 tasks): `commit_receipt_id` `4ae0b6e3-661f-4e67-a7fb-1f064a27e780`, `final_tasks_sha256` `e056f4afdfe35e32d1294f339468b17fab99592a057ee779aff51de321c6b501`, `final_tasks_uri` `s3://marin-us-east-02a/marin/scratch/atlas-manager/ingest-lc-ordinality/storage-r2/deduped/marin-lc-ordinality-train/e056f4afdfe3/v2/tasks.parquet`, upstream `train.parquet` SHA-256 `2c637e49ef658d37ed5211af8cd575987e439b24e415b33ed8f3a249809c5808`.
  - **`Marin:lc-ordinality/eval`** (`Available`, `IntendedUse.EVAL`, 600 tasks, doc-disjoint): `commit_receipt_id` `29ee8e10-b9b2-42ed-a772-8e6da9ec307e`, `final_tasks_sha256` `3fc8b149c346553ed1cb7ae76414852e1ef0df8e10530a03d0122c6a207075bf`, `final_tasks_uri` `s3://marin-us-east-02a/marin/scratch/atlas-manager/ingest-lc-ordinality/storage-r2/deduped/marin-lc-ordinality-eval/3fc8b149c346/v2/tasks.parquet`, upstream `eval.parquet` SHA-256 `1446c5c38bb16ae745ea1623cb71be73bd1510e86ede348dd58c547513adb3d8`.
  - Note: frozen Atlas load/flip is a separate follow-up per PR `#13970`.
- Reported final Atlas source/release IDs and links to the coordinator (`b610073d-d871-4fd6-a41f-c087d2723ec1`). Per the 12:45 user ruling, this lane stops here and `#195` hands off to Karan Sagar for RL.
