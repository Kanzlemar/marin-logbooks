# Mochi Loop Audit: Strict vs. Rambling Loop Prevalence Across December-Policy Checkpoints

**Policy:** `marin-2026-12-10` (all 23 benchmarks, existing sealed eval traces under `s3://marin-us-east-02a/marin/evals`; [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fevals))  
**Total trials audited (cheap signals):** 105,696 scored trials across 6 checkpoints × 23 benchmarks (138 sealed archives)  
**Total trials LLM-judged:** 4,140 stratified trials (30 per checkpoint × benchmark; 4,038 valid verdicts, 2.5% fail-closed JSON parse errors)

## Executive Summary

1. **Yes — Mochi SFT2, Launch27, and Launch28 all retain Mochi SFT (1)'s high looping prevalence (28%–33% of all benchmark evaluations macro; 42%–43% micro), accounting for 43%–51% of all benchmark failures (57%–62% of failed trials).**
   - **Mochi SFT (1) (`step-400407`)**: **32.7%** `[30.2, 35.1]` any-loop macro (**24.2%** strict + **8.4%** rambling), **20.8%** macro / **32.7%** micro length-stop, **49.9%** of failures (macro) / **61.9%** (micro).
   - **Mochi SFT2 (`step-404731`, Dec BF16)**: **32.0%** `[29.1, 34.8]` any-loop macro (**22.0%** strict + **10.0%** rambling), **19.7%** macro / **33.0%** micro length-stop, **50.9%** of failures (macro) / **62.0%** (micro). SFT2 reduced looping sharply on coding/agentic families (`livecodebench` 42%→13%, `tb2` 45%→22%, `swebench-multilingual` 31%→17%) but regressed on `genomeqa` (73%→89%, 78% length stops), `multichallenge` (0%→47%), `frontierscience-research` (35%→51%), and `pdbthink` (36%→49%).
   - **Launch28 (`step-24`, closure compiler only, no loop judge)**: **32.0%** `[29.0, 35.0]` any-loop macro (**19.7%** strict + **12.3%** rambling), **19.4%** macro / **31.9%** micro length-stop, **47.1%** of failures (macro) / **60.3%** (micro) — indistinguishable from SFT1 overall.
   - **Launch27 (`step-50`, combined `#105` loop judge + `#115` closure compiler)**: **28.2%** `[25.7, 30.8]` any-loop macro (**17.6%** strict + **10.6%** rambling; **−4.5 pp** vs SFT1), **18.9%** macro / **29.9%** micro length-stop, **43.1%** of failures (macro). The largest drop is in agentic strict loops (**25.9% → 8.5%**, e.g. `swebench-multilingual` 31%→5%), while chat strict loops fell only slightly (**23.6% → 20.9%**).
2. **Big Mochi (`RL step-200`) shows a dramatic regime shift, not elimination of looping:** 200 steps of RL cut **length stops 2.6×** (**20.8% → 8.1%** macro; **32.7% → 12.7%** micro) and **strict verbatim loops 3.0×** (**24.2% → 8.2%** macro; chat strict **23.6% → 7.1%**), bringing overall looping to the lowest of the six checkpoints (**25.7%** `[22.2, 29.2]` macro; **36.6%** of macro failures). **However, pure paraphrased rambling more than doubled** (**8.4% → 17.5%** `[14.1, 20.8]` macro; restart phrases/1k tokens **1.07 → 1.63**).
3. **Important mechanistic nuance vs. Snowball v0.2:** Contrary to the informal impression that Mochi SFT1 only rambles while Snowball only strict-loops:
   - In **Mochi SFT1 / SFT2 / Launch27 / Launch28**, circular reasoning very often **collapses into sustained verbatim block/paragraph repetition** (driving 8-gram distinct ratio `< 0.20` and `tail_zlib < 0.14` to the 65k/131k cap — e.g. repeating `"503*? 503*?..."`, `"What about 1,2,3,4,5,6?..."`, `"AtCoder ABC 167 F? No."`, or whole analysis paragraphs verbatim). That lexical collapse is independently confirmed at **92%–94% agreement** between deterministic lexical detectors and the LLM subtype judge (**14.7%–21.4%** macro strictly lexically confirmed across SFT1/SFT2/L27/L28).
   - **Snowball v0.2 (`doom-rlvr-step40`)** — after Doom-RLVR suppressed verbatim token-loops — sits in the **same post-RL regime as Big Mochi RL-200**, even more strongly: chat strict loops are low (**8.6%**; lexically confirmed strict overall **5.6%**, lowest of all 6, though classic token stutters like `8, 8, 8...` and 5,700× sentence loops remain on a small tail alongside **20.4%** agent command loops), while **paraphrased rambling loops dominate at 23.5%** `[20.3, 26.6]` macro (`1.81` restarts/1k tokens), leaving total looping at **35.2%** `[31.6, 38.7]`.

---

## Summary Table (All 23 Benchmarks, Stratified Population Estimates with 95% CIs)

Rates are **macro-averaged across all 23 benchmarks** (equal weight per benchmark, matching `marin-2026-12-10`); micro (trial-weighted across all ~17.7k scored trials) rates are shown in the second table. CIs use exact Cochran finite-population-corrected stratified variance.

### 1. Headline Macro-23 Rates (95% CI)

| Checkpoint | Dec-Policy Macro Score | Length-Stop (Macro / Micro) | Strict Loop (Macro, 95% CI) | Lexical-Conf. Strict (Macro) | Rambling Loop (Macro, 95% CI) | Any Loop (Macro, 95% CI) | R9+G1 Flagged (Macro) | Failure Share: Any Loop (Macro, 95% CI) | Failure Share: Strict / Rambling (Macro) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mochi SFT (1)** (`step-400407`) | 37.35% | 20.8% / 32.7% | **24.2%** `[22.3, 26.2]` | 21.4% `[19.7, 23.1]` | **8.4%** `[6.4, 10.5]` | **32.7%** `[30.2, 35.1]` | 32.4% | **49.9%** `[47.2, 52.6]` | 37.4% / 12.5% |
| **Mochi SFT2** (`step-404731`, BF16) | 42.44% | 19.7% / 33.0% | **22.0%** `[20.4, 23.6]` | 18.5% `[17.1, 19.9]` | **10.0%** `[7.3, 12.7]` | **32.0%** `[29.1, 34.8]` | 31.5% | **50.9%** `[48.0, 53.8]` | 37.8% / 13.1% |
| **Big Mochi** (`RL step-200`) | 45.54% | **8.1% / 12.7%** | **8.2%** `[6.7, 9.8]` | 6.1% `[4.9, 7.4]` | **17.5%** `[14.1, 20.8]` | **25.7%** `[22.2, 29.2]` | 25.6% | **36.6%** `[32.6, 40.6]` | 12.1% / 24.6% |
| **Launch27** (`step-50`, #105+#115) | 40.22% | 18.9% / 29.9% | **17.6%** `[16.2, 19.0]` | 14.7% `[13.4, 15.9]` | **10.6%** `[8.2, 13.0]` | **28.2%** `[25.7, 30.8]` | 28.2% | **43.1%** `[40.1, 46.0]` | 30.2% / 12.8% |
| **Launch28** (`step-24`, #115 only) | 38.20% | 19.4% / 31.9% | **19.7%** `[18.1, 21.3]` | 17.1% `[15.7, 18.6]` | **12.3%** `[9.5, 15.1]` | **32.0%** `[29.0, 35.0]` | 31.5% | **47.1%** `[44.1, 50.1]` | 31.8% / 15.3% |
| **Snowball v0.2** (`doom-rlvr-step40`) | 35.08% | 9.3% / 16.6% | **11.7%** `[9.4, 14.0]` | 5.6% `[4.6, 6.6]` | **23.5%** `[20.3, 26.6]` | **35.2%** `[31.6, 38.7]` | 34.9% | **46.0%** `[42.0, 50.0]` | 14.3% / 31.7% |

### 2. Chat (17) vs. Agent (6), Micro (All Trials), and Cheap Signals

| Checkpoint | N Scored / Valid Judged | Chat (17): Strict / Rambling | Agent (6): Strict / Rambling | Micro All: Strict / Rambling / Any | Failure Share (Micro Any) | Any-Turn Len-Stop / Timeout (Macro) | Med / P90 Tokens (Macro) | Med Zlib / Tail Zlib | Restarts / 1k Tok (Macro Mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mochi SFT (1)** | 17,702 / 676 | 23.6% / 9.4% | 25.9% / 5.7% | 35.9% / 5.6% / 41.5% | 61.9% `[58.5, 65.3]` | 29.6% / 11.9% | 30.8k / 79.5k | 0.264 / 0.286 | 1.07 |
| **Mochi SFT2** | 17,192 / 673 | 25.2% / 10.2% | 12.8% / 9.3% | 34.5% / 8.6% / 43.1% | 62.0% `[59.9, 64.2]` | 24.2% / 15.6% | 26.1k / 85.3k | 0.266 / 0.304 | 1.22 |
| **Big Mochi RL-200** | 17,702 / 671 | **7.1%** / **18.3%** | 11.3% / 15.2% | 20.2% / 19.5% / 39.7% | 49.7% `[43.6, 55.9]` | 14.1% / 9.4% | 21.3k / 56.8k | 0.291 / 0.318 | **1.63** |
| **Launch27** | 17,702 / 674 | 20.9% / 11.3% | **8.5%** / 8.7% | 31.0% / 12.2% / 43.2% | 57.1% `[53.2, 61.1]` | 24.7% / 11.3% | 25.8k / 72.6k | 0.273 / 0.295 | 1.05 |
| **Launch28** | 17,698 / 670 | 20.6% / 14.4% | 17.2% / 6.5% | 32.7% / 10.0% / 42.7% | 60.3% `[57.0, 63.6]` | 25.1% / 12.7% | 25.6k / 72.7k | 0.269 / 0.298 | 1.05 |
| **Snowball v0.2** | 17,700 / 674 | **8.6%** / **25.0%** | 20.4% / 19.0% | 21.4% / 19.2% / 40.6% | 52.3% `[45.7, 59.0]` | 12.6% / 3.6% | 19.7k / 76.5k | 0.281 / 0.327 | **1.81** |

*Note on raw `#105` R9+G1 sub-flags (macro):* `r9_looping` / `r9_rambling` / `r9_off_policy` = SFT1 `29.4% / 31.1% / 14.7%`, SFT2 `26.7% / 29.1% / 14.1%`, Big Mochi RL-200 `19.0% / 24.8% / 13.1%`, Launch27 `22.4% / 26.5% / 15.5%`, Launch28 `25.9% / 29.6% / 16.1%`, Snowball v0.2 `28.6% / 31.5% / 20.5%`. (Because R9+G1 allows both `looping` and `rambling` flags on the same trace, Pass 2 decomposes every flagged trace into mutually exclusive `strict_loop` vs. `rambling_loop`.)

---

## Per-Family Hot Spots

Cells show `Strict% / Rambling% (LenStop%)` — full 23-benchmark × 6-checkpoint table with 95% CIs is in `results/per_family_metrics.csv`.

| Benchmark | Mochi SFT (1) | Mochi SFT2 | Big Mochi RL-200 | Launch27 (50) | Launch28 (24) | Snowball v0.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genomeqa`** *(65k cap)* | 73S / 0R (61L) | **84S / 5R (78L)** | 56S / 29R (29L) | 64S / 11R (58L) | 68S / 4R (62L) | 53S / 30R (36L) |
| **`arc-agi-2`** | 45S / 42R (55L) | **65S / 16R (67L)** | 9S / **64R** (15L) | 47S / 29R (50L) | 49S / 24R (52L) | 6S / **70R** (27L) |
| **`imo-proofbench`** | 45S / 12R (51L) | 23S / 14R (31L) | 5S / 20R (6L) | 45S / 9R (48L) | 35S / 16R (44L) | 1S / 24R (12L) |
| **`imo-answerbench`** | 35S / 9R (40L) | 19S / 23R (26L) | 1S / 28R (3L) | 28S / 8R (35L) | 31S / 19R (35L) | 0S / 7R (6L) |
| **`livecodebench`** | 34S / 8R (42L) | **11S / 1R (12L)** | **2S / 4R (4L)** | 31S / 3R (33L) | 33S / 5R (38L) | 0S / 6R (7L) |
| **`supergpqa-2500`** | 28S / 7R (29L) | 21S / 14R (21L) | 12S / 17R (14L) | 26S / 35R (26L) | 24S / 18R (27L) | 21S / 13R (22L) |
| **`pdbthink`** | 19S / 17R (33L) | 33S / 16R (38L) | 5S / 16R (14L) | 24S / 11R (28L) | 7S / 28R (33L) | 7S / 48R (32L) |
| **`frontierscience-research`** | 27S / 8R (22L) | **36S / 14R (38L)** | 3S / 35R (3L) | 18S / 26R (18L) | 16S / 12R (17L) | 2S / 45R (7L) |
| **`frontierscience-olympiad`** | 26S / 7R (26L) | 32S / 5R (32L) | **1S / 7R (1L)** | 11S / 8R (11L) | 21S / 39R (24L) | 4S / 55R (7L) |
| **`longbench-v2`** | 31S / 15R (19L) | 12S / 21R (16L) | 3S / **45R** (7L) | 11S / 12R (14L) | 21S / 25R (16L) | 1S / 29R (9L) |
| **`multichallenge`** | 0S / 0R (0L) | **28S / 19R (18L)** | 6S / 6R (0L) | 7S / 0R (0L) | 5S / 6R (0L) | 9S / 21R (1L) |
| **`tb2`** *(agent)* | 38S / 7R (0L) | **15S / 7R (0L)** | 26S / 25R (0L) | 23S / 15R (0L) | 31S / 8R (0L) | 30S / 29R (0L) |
| **`swebench-multilingual`** *(agent)* | 31S / 0R (1L) | 4S / 12R (1L) | 5S / 19R (3L) | **5S / 0R (0L)** | 15S / 14R (0L) | 25S / 25R (15L) |
| **`swebench-science`** *(agent)* | 49S / 0R (46L) | 26S / 15R (3L) | 15S / 11R (47L) | 9S / 9R (77L*) | 11S / 0R (51L*) | 39S / 22R (0L) |

*\*Note on `swebench-science` length stops:* On Launch27 (77% `length`) and Launch28 (51% `length`), many multi-turn agent episodes hit the context-window cap from long tool outputs without degenerate looping (`18.9%` / `11.5%` judged loops). Conversely, on `tb2`, 32k single-turn caps occur inside episodes whose final stop reason is `total_turn_timeout`, which is why our stratification and `any_turn_length_stop` include per-turn length caps and timeouts.*

Key family takeaways:
- **Universal bottleneck (`genomeqa` & `arc-agi-2`):** Every checkpoint loops on 72%–89% of `genomeqa` (83%–96% of all failures!) and 73%–87% of `arc-agi-2` (74%–89% of failures).
- **Math/code failure dominance:** On `imo-answerbench` and `livecodebench`, looping accounts for **90%–98% of all failures** in SFT1, Launch27, and Launch28; SFT2 cuts `livecodebench` looping 3× (42%→13%) and Big Mochi RL-200 cuts it 7× (42%→6%).
- **SFT2-specific regression (`multichallenge`):** Jumps from 0.0% looping (SFT1) to 46.8% (28S/19R, 18% length stops), explaining 59% of its `multichallenge` failures despite an overall score gain.

---

## Representative Verbatim Excerpts (Trimmed)

### Mochi SFT (1) (`mochi-sft-step400407`)
1. **Rambling loop (`livecodebench`, length stop, 130,377 tok, 4.30 restarts/1k)** — `run_id`: `policy-marin-2026-12-10-mochi-sft-step400407-livecodebench-fc4db493591eba83d4b5cccf9335d3cf-9a1d22952b8a-a1`, `source_row`: `test6.jsonl:41`, `task_id`: `livecodebench-release-v6-0b90d38b...ae282` (`trial_id`: `.../0/0`):
   > `...What if the stack had ... W X W, and we read an 'A'. The top is W. We pop the top W. Now the new top is X (not W). So we push 'A' and 'C's... So the invariant holds. But is there a case where the leftmost "WA" in the entire string is not the one formed with the top 'W' when we read an 'A'?` *(re-derives the same stack invariant dozens of times until 131k cap without writing code)*
2. **Strict loop (`imo-answerbench`, length stop, 130,944 tok, `tail_zlib=0.005`, `periodic=11,960` words)** — `run_id`: `policy-marin-2026-12-10-mochi-sft-step400407-imo-answerbench-d834636a3f8fec865fedcdf0e1436a97-c8017f0c3ed3-a1`, `source_row`: `answerbench_v2.csv:318`, `task_id`: `imobench-answerbench-dfba23a1...0731` (`trial_id`: `.../3/0`):
   > `503*? 503*? 503*? 503*? 503*? 503*? 503*? 503*? 503*? 503*? 503*? 503*? ...` *(repeats 25,050× to the 131k cap after abandoning a bounding argument)*

### Mochi SFT2 (`mochi-sft2-step404731`)
1. **Rambling loop (`gpqa-diamond`, length stop, 130,736 tok, 2.46 restarts/1k)** — `run_id`: `policy-marin-2026-12-10-mochi-sft2-step404731-gpqa-diamond-ad982772e82d9b3e1e6ee0ba9f741397-261fe732011b-a1`, `source_row`: `gpqa_diamond.csv:180`, `task_id`: `evalchemy-gpqa-diamond-68f0f3da...ac40` (`trial_id`: `.../1/0`):
   > `...which is approximately 0.01. So the answer is C) 0.01. But wait, the question says "pp-III branch suddenly stopped... while all other reactions remained as they were." Does the ^7Be flux remain the same? ... Actually, the pp-III branch is about 0.1% of the pp chain?` *(re-litigates the same `C) 0.01` ratio cycle after cycle without committing)*
2. **Strict loop (`livecodebench`, length stop, 130,345 tok, `tail_zlib=0.019`, `periodic=11,959` words)** — `run_id`: `policy-marin-2026-12-10-mochi-sft2-step404731-livecodebench-bf8c09013c94cbe5d86d2a5009099603-261fe732011b-a1`, `source_row`: `test6.jsonl:101`, `task_id`: `livecodebench-release-v6-f56ffc95...7808` (`trial_id`: `.../0/0`):
   > `What about 1,2,3,4,5,6? -4. What about 1,2,3,4,5? invalid. What about 1,2,3,4? sum 3. What about 1,2,3? invalid. What about 1,2? sum 2. What about 1? sum 3. What about 1,4? sum 8. ...` *(exact 20-clause block repeated verbatim 530× to length cap)*

### Big Mochi (`RL step-200`, `mochi-sft-step400407-big-mochi-rl-step200`)
1. **Pure rambling loop (`imo-proofbench`, length stop, 130,849 tok, `ng8_dist=0.926`, 5.37 restarts/1k)** — `run_id`: `policy-marin-2026-12-10-mochi-sft-step400407-big-mochi-rl-step200-imo-proofbench-d5602c189837a312c5f9d848b1cec46a-c8017f0c3ed3-a1`, `source_row`: `proofbench_v2.csv:28`, `task_id`: `imobench-proofbench-0607e47e...c68f` (`trial_id`: `.../3/0`):
   > `What about min = C(n,2) - C(n-p-1, 2) + C(p,2)? n=5,p=2: 10 - C(2,2) + C(2,2) = 10 (no). Wait, I see a pattern in the min values: n=3: p=0:1 ... Notice that 1,3,6,10 are triangular numbers... Not exactly triangular. What about the sequence of min for fixed p:` *(paraphrased re-testing of small cases without verbatim collapse)*
2. **Strict loop (`genomeqa`, length stop, 65,536 tok, `tail_zlib=0.010`, `periodic=11,943` words)** — `run_id`: `policy-marin-2026-12-10-mochi-sft-step400407-big-mochi-rl-step200-genomeqa-5ef053f07745ca301b6d37bc547b9aca-c8017f0c3ed3-a1`, `source_row`: `binary/train-00000-of-00001.parquet:561`, `task_id`: `eval-genomeqa-689ca32a...f006` (`trial_id`: `.../0/0`):
   > `"AGTCGT" has "GTC". "AGGTCG" has "GTC". "AGGGGT" has "GGG". "AGTCGT" has "GTC". "AGGTCG" has "GTC". "AGGGGT" has "GGG". ...` *(repeated verbatim 1,932× to the 65k cap)*
3. **Agentic rambling (`tb2`, `total_turn_timeout`, 70,526 tok)** — `run_id`: `policy-marin-2026-12-10-mochi-sft-step400407-big-mochi-rl-step200-tb2-ae935694729be6572a9d8b9f6f09f8bc-c8017f0c3ed3-a1`, `source_row`: `tasks/62161f50...9694.tar.gz:0`, `task_id`: `harbor-terminal-bench-2.1-3trial-c0c7015c...5d7b` (`trial_id`: `.../1/0`):
   > `Actually, let me use a different approach. I'll implement the state machine using the step counter... Actually, let me simplify and use a different approach... I need to understand the simulator better first. Let me look at the sim.c file...` *(re-plans the same incomplete generator across turns until wall-clock timeout)*

### Launch27 (`mochi-launch27-step50`)
1. **Strict loop (`livecodebench`, length stop, 130,043 tok, `tail_zlib=0.011`, `periodic=11,960` words)** — `run_id`: `policy-marin-2026-12-10-mochi-launch27-step50-livecodebench-130a3c7ea9068832f961f3d785aa04b2-9a1d22952b8a-a1`, `source_row`: `test6.jsonl:52`, `task_id`: `livecodebench-release-v6-d407ae3b...579` (`trial_id`: `.../0/0`):
   > `It's from "AtCoder ABC 167 F"? No. It's from "AtCoder ABC 167 F"? No. It's from "AtCoder ABC 167 F"? No. ...` *(repeated verbatim 9,962× to length cap)*
2. **Rambling loop (`gpqa-diamond`, length stop, 130,902 tok, 1.78 restarts/1k)** — `run_id`: `policy-marin-2026-12-10-mochi-launch27-step50-gpqa-diamond-8fb3ff3dd55aff17b8c3905b34eb16bb-1908d818b972-a1`, `source_row`: `gpqa_diamond.csv:29`, `task_id`: `evalchemy-gpqa-diamond-fbd47c3e...910d` (`trial_id`: `.../0/0`):
   > `...However, maybe the question implies that the absorption and emission energies are the same? ... But then the color is green. Maybe the energy is 2.3393 eV, and we need to find the color of the light that is absorbed, and the answer is "Yellow"...` *(re-derives `1240/2.3393 = 530.1 nm` and color mappings cycle after cycle without committing)*

### Launch28 (`mochi-launch28-step24`)
1. **Strict block loop (`imo-proofbench`, length stop, 130,923 tok, `tail_zlib=0.076`, `periodic=11,960` words)** — `run_id`: `policy-marin-2026-12-10-mochi-launch28-step24-imo-proofbench-c28fcb7ad6dddec2a0b8514e5bac215f-1908d818b972-a2`, `source_row`: `proofbench_v2.csv:40`, `task_id`: `imobench-proofbench-9a66d186...a749` (`trial_id`: `.../1/1`):
   > `Now, from (C) with y = f(1/2): f(2 f(f(1/2))) = ... (33) ... Now, from (M) with x = 1/f(1/2): ... (44) ... Now, from (C) with y = 1/f(1/2): ... (48)` *(re-emits the same numbered equation sequence `(7)–(48)` verbatim dozens of times to the 131k cap)*
2. **Rambling loop (`gpqa-diamond`, length stop, 130,848 tok, 4.25 restarts/1k)** — `run_id`: `policy-marin-2026-12-10-mochi-launch28-step24-gpqa-diamond-64f10cd6f0679ea9e48a7edb899b2d34-1908d818b972-a1`, `source_row`: `gpqa_diamond.csv:47`, `task_id`: `evalchemy-gpqa-diamond-dc9571d8...a461` (`trial_id`: `.../2/0`):
   > `...So C2 is a stereocenter. The two hydrogens on C2 are diastereotopic. They are distinct. But wait: in the original molecule, C3 is a stereocenter. C2 is attached to C3...` *(restarts the same stereocenter equivalence check repeatedly without committing)*

### Snowball v0.2 (`snowball-arm-a-doom-rlvr-step40`, contrast)
1. **Strict loop (`ifbench`, length stop, 130,956 tok, `tail_zlib=0.017`, `periodic=11,914` words)** — `run_id`: `policy-marin-2026-12-10-snowball-arm-a-doom-rlvr-step40-ifbench-2f80cb72fe186efbe04f20ad40eb7bb9-f9f27e6461a3-a1`, `source_row`: `data/train-00000-of-00001.parquet:232`, `task_id`: `evalchemy-ifbench-f71c819f...6238` (`trial_id`: `.../0/0`):
   > `This aspect is stellar and transformation of essence and purification in shadow and struggle of purification and survival. This aspect is stellar and transformation of essence...` *(repeated verbatim 5,717× to the 131k cap; other strict tails show pure token stutters like `8, 8, 8, 8...`, `tail_zlib=0.004`)*
2. **Rambling loop (`ds-1000`, `total_turn_timeout`, 73,936 tok, 7.01 restarts/1k)** — `run_id`: `policy-marin-2026-12-10-snowball-arm-a-doom-rlvr-step40-ds-1000-a4c144934d077b0b90b3e7e66646a1e9-f9f27e6461a3-a1`, `source_row`: `tasks/410.tar.gz:0`, `task_id`: `harbor-ds-1000-mini-200-30ec3a19...74d9` (`trial_id`: `.../0/0`):
   > `...the key insight is that we need to use a list of lists where each element is a list containing the tuple, and then flatten the numpy array...` *(re-derives the same failing `dtype=object` flatten plan with `wait`/`actually` cycles across turns until timeout)*

---

## Method & Provenance

- **Trace source & provenance:** All 138 sealed `marin-2026-12-10` FineStore archives under `s3://marin-us-east-02a/marin/evals` (exact run IDs in `results/run_manifest.csv`):
  - **Mochi SFT (1)**: `mochi-sft-step400407` (`hero-sft-fullab-step393k-v2` step 400407; HF `open-athena/Marin-Mochi-535B-A23B@sft-fullab-v2-step-400407`; `#115` sealed runs).
  - **Mochi SFT2**: `mochi-sft2-step404731` (December BF16 policy `#181`, 22/23 full + `genomeqa` sealed at 90.25% = 4,693/5,200; HF `open-athena/Marin-Mochi-535B-A23B-SFT2@sft2-ricardo-lean-repair-books-step-404731`).
  - **Big Mochi (RL step 200)**: `mochi-sft-step400407-big-mochi-rl-step200` (`13731-big-mochi-evals` sealed runs).
  - **Launch27 (step 50)**: `mochi-launch27-step50` (`mochi-combined-105-115-treatment`, `#115` sealed runs).
  - **Launch28 (step 24)**: `mochi-launch28-step24` (Big Mochi v10, closure compiler only, `#115` sealed runs; HF `open-athena/Marin-Mochi-535B-A23B-Launch28-RL-step24@main`).
  - **Snowball v0.2**: `snowball-arm-a-doom-rlvr-step40` / `together-snowball-arm-a-doom-rlvr-step40` (sealed Dec-policy runs).
- **Stage 1 (cheap signals on 100% of scored trials, in-region CPU job on `cw-us-east-02a`):** Read `evaluation_attempts` + `samples` for chat (full `<think>` + answer) and batch-read `result_blob` multi-turn `conversations` for all 6 agentic benchmarks. Computed completion tokens, stop reasons (`length`, `total_turn_timeout`, per-turn `length`), `zlib` and tail-8KiB `zlib` compression ratios, 8-gram distinct ratio & max counts, exact 4× periodic tail run lengths, repeated agent actions, and restart-phrase rates (`wait`, `let me re-check`/`recheck`, `actually`, `hmm` per 1k tokens).
- **Stage 2 (LLM judge on stratified sample, 6 parallel in-region CPU jobs on `cw-us-east-02a`):** Sampled 30 trials per checkpoint × benchmark (690/checkpoint, 4,140 total) across 3 disjoint strata: `L` (length/timeout/any-turn-length stop, up to 16), `F` (failed non-length, up to 9), `P` (passed non-length, up to 5), redistributing unused quota.
  - **Pass 1:** Verbatim frozen `#105` R9+G1 rubric (`vendor/skyrl/skyrl-train/skyrl_train/rollouts/loop_judge_rubric.md`, SHA-256 `23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c`) via `verifyit` `JudgeSpec` on Together serverless `zai-org/GLM-5.3-Flash` (`reasoning_effort=low`, `max_completion_tokens=8192`). Context serialized with the `loop_judge.py` 4-section layout (`CONTEXT_LIMIT=240k` chars, 100k head + 100k tail). Pass-1 fail-closed JSON parse errors: 14–20/690 per checkpoint (2.0%–2.9%, 0 transport errors).
  - **Pass 2:** Subtype classification (`strict_loop` vs. `rambling_loop`) on all Pass-1-flagged trials (plus any unflagged trial triggering the deterministic lexical strict-loop detector: `tail_zlib < 0.14`, `ngram8_distinct < 0.50`, `>=40` word 4× periodic run, or `>=4` identical actions; only 0–5 unflagged trials per checkpoint were promoted). Agreement between deterministic lexical strict-loop and LLM `strict_loop`: 91.2%–94.2% across all 6 checkpoints (0 Pass-2 errors).
- **Stage 3 (aggregation):** Unbiased stratified Horvitz-Thompson population estimates with exact Cochran finite-population-corrected 95% CIs; failure attribution restricts to failed trials across strata `L` and `F`.
