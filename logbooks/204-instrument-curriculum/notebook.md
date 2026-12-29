---
title: "Can single-skill transfer predict a better post-training order?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/204"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/172"
  - "https://github.com/marin-community/marin-logbooks/issues/158"
  - "https://github.com/marin-community/marin-logbooks/issues/170"
research_branch: "codex/204-instrument-curriculum"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: complete
---

# Can single-skill transfer predict a better post-training order?

**Decision.** We stopped before training Snowball. Neither study supports a reliable prerequisite graph. The predicted order underperformed uniform mixing in the first study. In the second study it preserved the starting score at half budget while both independent controls regressed. The strongest candidate edge failed on new requests.

## Learning curves on unseen compositions

Each cell gives mean exact completion in percent across 12 training seeds, eight composition families and 256 prompts per family. Half and full correspond to 36,864 and 73,728 sampled output tokens per seed. The starting model scored 10.74% on instruments and 21.97% on studio tasks.

| Study | Order | Half | Full | Best mean across 12 checkpoints |
|---|---|---:|---:|---:|
| Instruments | Predicted | 5.89 | 7.74 | 12.83 |
| Instruments | Reverse | 10.56 | 10.69 | 12.00 |
| Instruments | Uniform | 12.10 | 12.50 | 12.50 |
| Studio | Predicted | 22.06 | 20.26 | 22.11 |
| Studio | Reverse | 18.39 | 19.44 | 20.43 |
| Studio | Uniform | 20.51 | 19.88 | 21.11 |

No seed crossed the fixed 50% target. The highest score on any seed at any checkpoint was 23.78%. Time to target and its ratio are undefined. Both studies required the predicted order to reach the target at no more than half the uniform rollout cost and beat the reverse order at matched cost. The two-point retention margin applies to every isolated skill and both independent checks.

| Predicted order minus uniform, percentage points | Half vs full | Full vs full |
|---|---:|---:|
| Instruments | −6.62 [−7.77, −5.45] | −4.76 [−5.90, −3.60] |
| Studio | +2.18 [+0.80, +3.55] | +0.38 [−0.66, +1.46] |

At matched half budget, predicted minus reverse was −4.67 points [−5.73, −3.62] for instruments and +3.67 [+2.34, +5.03] for studio.

Unless otherwise stated, 95% intervals use 5,000 paired bootstrap draws over training seeds and items within each fixed family. They condition on the particular templates. A sensitivity check resampling the eight composition families and seeds widened the half-versus-full intervals to [−14.54, −0.90] and [−0.33, +4.74] respectively. Studio's apparent half-budget gain came mostly from uniform losing 2.09 points against the starting model. The predicted order gained only 0.09 points against that same start.

## Transfer matrices on independent test families

Rows indicate the only skill trained. Columns indicate the skill tested after 32 updates. Entries are percentage-point changes from the same initial model averaged across the 12 confirmation seeds. Exact means exact instruction following, conflict means conflicting constraints, state means state tracking across turns, arguments means tool argument selection, result means interpreting tool results and steps means completing a two-step operation.

### Instruments

| Trained | Exact | Conflict | State | Arguments | Result | Steps |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 2.96 | 1.11 | −11.49 | 0.29 | 3.94 | 0.94 |
| Conflict | 2.18 | −2.73 | −18.75 | −6.64 | −1.04 | 0.46 |
| State | 1.46 | −0.23 | −1.20 | 10.71 | 11.39 | 0.13 |
| Arguments | 2.64 | 3.84 | −13.93 | 0.52 | 6.87 | 0.98 |
| Result | 2.38 | 3.19 | −17.94 | 8.20 | 10.61 | 2.12 |
| Steps | 2.15 | 10.55 | −10.58 | 2.83 | 3.22 | 4.75 |

### Studio

| Trained | Exact | Conflict | State | Arguments | Result | Steps |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 5.37 | −2.41 | 2.02 | 0.49 | 0.91 | −1.63 |
| Conflict | 6.18 | 1.69 | −1.53 | −6.84 | 0.88 | 1.04 |
| State | 0.68 | −2.31 | 14.13 | 0.16 | 3.26 | −1.27 |
| Arguments | −4.62 | −0.85 | 0.72 | −1.60 | −0.78 | −0.91 |
| Result | −6.35 | 1.79 | 2.15 | −1.82 | −4.30 | −1.20 |
| Steps | −0.39 | 2.05 | −2.54 | −4.10 | −3.26 | 2.47 |

All six studio interventions improved their own skill on new instances in the training format, by 46.52, 21.03, 36.23, 6.32, 11.04 and 14.39 points respectively. The negative diagonals on arguments and results above show that learning the training format did not guarantee generalization.

## Which predictions held up?

We used a separate transfer matrix on development templates, eight discovery seeds and a separate set of training instances. We scored all 720 orders by summing positive forward gains. A proposed edge had to follow the maximizing order, clear two points of gain and two points of asymmetry and win the asymmetry in at least six seeds. We saved the order before evaluating all 30 directed two-skill sequences. We scored an order by its final mean on the two skills using fresh validation instances. The validation templates match development. The matrices above and composition scores use different test templates.

* **Instruments** predicted state → exact → conflict → arguments → result → steps. Proposed edges were state to exact, conflict and result, plus exact and arguments each to result and steps. The order won 5 of 15 pairs, including 2 of the 7 proposals. State before conflict gained 10.66 points in pair accuracy, yet isolated state training changed test conflict accuracy by −0.23 points.
* **Studio** predicted exact → result → conflict → steps → state → arguments. Proposals were exact to conflict and state, result to conflict and steps to state. The order won 10 of 15 pairs, including 3 of 4 proposals. About 23% of all possible orders matched or beat its mean pair advantage. For instruments that fraction was 33%. These are descriptive rankings.

Only **result → conflict** had intervals above zero for all three studio measures. These were transfer to the new target (+1.79 points, nominal 95% interval +0.20 to +3.71), pair advantage (+5.14, adjusted interval +1.32 to +9.22) and faster acquisition (+9.86, adjusted interval +4.52 to +15.91). Acquisition compares eight target updates after 32 source updates to the average of the four other possible sources at matched cost. Pair and acquisition intervals use Bonferroni correction over four proposed edges.

The [selected follow-up](../../experiments/post_training/instrument_curriculum/replicate.py) trained with 12 fresh seeds, 940–951, on the same studio course. We evaluated 256 matched patch bay requests per condition, 1,536 cases in total. We varied which field a higher-priority instruction locked. The paired results show an early advantage of −0.23 points [−0.62, +0.20], pair advantage of −0.26 [−0.95, +0.42], and a difference on composed tasks of −1.25 [−2.43, −0.18]. The composition effect was −2.47 points [−4.46, −0.68] for a locked letter and −0.03 [−1.24, +1.14] for a locked digit. Early override differences were −0.53 and +0.07 points respectively. Both orders achieved over 98% on compatible requests and under 2% on each override variant. The floor limits sensitivity to ordering. The check failed to substantiate this edge as a general prerequisite.

## Retention

Changes from the starting model, in points, after the full course. The independent checks ask for a word relationship and a numerical comparison under the same response constraints.

| Study and order | Exact | Conflict | State | Arguments | Result | Steps | Language | Magnitude |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Instruments predicted | 2.70 | −1.92 | −13.64 | −6.32 | 6.80 | 3.19 | −9.28 | −15.30 |
| Instruments reverse | 2.02 | −1.40 | −3.12 | 2.90 | 7.78 | 2.77 | 1.14 | −5.31 |
| Instruments uniform | 2.12 | −2.31 | −4.39 | 6.38 | 10.06 | 3.45 | 1.79 | −4.98 |
| Studio predicted | 14.58 | −1.95 | 14.81 | −8.72 | −3.71 | −1.07 | −11.43 | −12.27 |
| Studio reverse | 17.38 | −1.56 | 12.27 | −7.19 | −2.96 | 0.85 | −9.73 | −14.29 |
| Studio uniform | 14.97 | −2.57 | 11.23 | −7.23 | −3.84 | 0.29 | −10.81 | −13.57 |

At half budget the predicted order lost 13.31 and 17.02 points on instrument controls and 11.00 and 12.17 points on studio controls. The [analysis](../../experiments/post_training/instrument_curriculum/analysis.py) also measures how far each skill declined from its peak.

## Scope and training setup

* The fixed starting policy used Llama 3.2 1B Instruct revision `9213176726f574b556790deb65791e0c5aa438b6` on one NVIDIA GB10. The transformer was frozen. Training updated an initially zero additive 2,048 × 8 output head. The two generated keys could each be any of ABCD1234. The second decision conditioned on the actual first key. Tasks include scripted dialogue histories, simulated tool outputs, positional arguments and ordered two-action plans. These tests say little about free-text answers, real tool execution or longer interactive episodes.
* Separate generators created 16,384 instrument and 17,920 studio requests, plus 1,536 patch bay cases. No datasets, model outputs or training records came from [#172](https://github.com/marin-community/marin-logbooks/issues/172), [#158](https://github.com/marin-community/marin-logbooks/issues/158) or [#170](https://github.com/marin-community/marin-logbooks/issues/170). No composition entered training. The 34,304 main prompts were unique across splits, and stripping console headers gave zero train-to-test matches. Symbol combinations recur. Some families contain as few as 32 distinct bodies after removing headers.
* Each study used 768 discovery and 768 separate course prompts per primitive. The discovery seeds were 310–317 and confirmation seeds 870–881. The three schedules used exactly the same course examples, within-skill permutations and per-example sampling noise. Ordered training used six blocks of 32 updates. Uniform used four examples of each skill in each batch. Each update used 24 prompts × eight sampled two-key commands with group-centered policy gradients. Reward was half exact completion and half fraction of keys correct. Evaluation required both keys. Each arm used the same 192 AdamW updates with the same tensor shapes, learning rate 0.001 and zero weight decay.
* Frozen states for each prompt and all eight possible second-key contexts were computed once and shared. The rollout budget counts sampled output tokens. It excludes the shared feature computation, evaluation and graph discovery. A [cache audit](../../experiments/post_training/instrument_curriculum/audit.py) found one differing greedy branch in 1,440 comparisons and zero changed complete commands in 160 instrument cases against standard causal passes. These matched costs do not measure end-to-end training speed.
* Four initial single-skill interventions lost accuracy on their own development families. Of [eight calibration settings](../../experiments/post_training/instrument_curriculum/calibrate.py), regularized whitening with ridge 0.05 at 0.001 gave the highest own-family mean, 27.14% versus 21.13% originally. Studio used that setting and new templates including partial overrides. Multiple changes prevent attributing the difference between studies to scaling alone.

## Experiment history and reproduction

These local experiments ran before publication on [Marin a9b155a](https://github.com/marin-community/marin/commit/a9b155a824d9ca51c035233256e2f77fb5c3c422) with uncommitted changes. The [archive source](https://github.com/marin-community/marin-logbooks/tree/b75333c355f23b3db73bff1c685313bffb26fab5/experiments/post_training/instrument_curriculum) consolidates the two studies and the follow-up. The dates below are in UTC.

* **2026-12-29 05:58** — The instrument order lost to uniform mixing. The conflict examples overrode both fields in training, while evaluation required preserving one. We checked eight optimizer and scaling settings on the discovery partition.
* **2026-12-29 06:06** — Studio introduced partial overrides, new templates, regularized whitening and checks on new prompts in each training format. The apparent half-budget benefit depended on the choice of task families. We selected the strongest pair for a separate test.
* **2026-12-29 06:10** — On patch bay requests the selected order failed to improve early conflict accuracy or pair accuracy. We did not advance a contrast to Snowball or propose a Marin code change. Whether full-model training on longer episodes yields transferable prerequisites remains open.

From this research branch, run the [reproduction script](reproduce.sh) on a CUDA host with Docker, the NVIDIA container runtime, uv and a local Hugging Face cache containing [the pinned checkpoint](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/tree/9213176726f574b556790deb65791e0c5aa438b6). The original run used `nvcr.io/nvidia/vllm:25.12.post1-py3` with PyTorch `2.10.0a0+b4e4ee81d3.nv25.12` and Transformers `4.57.1`. Transformers runs inference.

```bash
bash logbooks/204-instrument-curriculum/reproduce.sh
```

The script writes to `scratch/instrument-replay/` and prints the estimates. The archive also collects early pair scores for instruments. The original instrument run saved terminal pair scores only. Device reduction order can cause small run-to-run differences. We reran the archived analysis on the original per-item outcomes and reproduced both summaries. The archive contains the generators and summary tables. It omits model weights, cached features and individual responses.

The encoder prints a SHA-256 digest of tokenized prompts and target keys for each panel.

| Panel | Digest |
|---|---|
| Instruments | `cfa8a612c7387edeed285403522936d8d5aa9237b5c4ba2a47c096a3abc7bebd` |
| Studio | `07e2b9e1fd668fbb39a41794f4095ac03b2ffde36ea69eb96c299d6ff9dc3f13` |
| Patch bay | `a760c853e0c4e2e31dfa11bd18bd966e1d0f15447a108b5edc256ce61c684e68` |
