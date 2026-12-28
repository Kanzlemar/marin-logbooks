---
title: "Where do Mochi and Qwen use distant context?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/182"
related_issues: ["marin-community/marin-logbooks#169"]
research_branch: "codex/182-mochi-longppl"
marin_base_revision: "89f85850977656e822aa7c4cc4d9d006f56ba62e"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: complete
---

# Where do Mochi and Qwen use distant context?

[Coordinating issue](https://github.com/marin-community/marin-logbooks/issues/182)

## 26 December 2026 — Comparison plan

Start from the [Mochiko study](https://github.com/marin-community/marin-logbooks/commit/c8c5552d724900696b82387df945fdf2492cb48b), which includes the saved-model loaders, score format, and data checks used below. No new training. Use the same 96 book excerpts and 63 code projects as the earlier 159-document panel. The projects include one overlap with the training audit. Treat uncertainty as conditional on training and report sensitivity to that project.

Use the pretrained Mochi 535B-A23B model at step 393491 and Qwen3.5-35B-A3B-Base at 0f0813072d2358973511097385626f21fcb6d422. For each, select tokens with full negative log probability below two nats and local minus full loss above two nats, following the [LongPPL scaling study](https://arxiv.org/pdf/2610.29352#page=4). Use the existing 4K suffix, then 64K, paired against the entire prompt through 262K. This adapts the local context protocol. Restrict comparisons to identical token spans in target bytes. Report the counts lost to segmentation. Selectors are fixed across all smaller models. Each selector's own performance on its own selections is descriptive.

Estimate agreement, reasons for disagreement and the log LongPPL change from the 65K parent to the final four-save average on each group. The main contrast is Qwen-only change minus Mochi-only change in full loss, so positive means less improvement on Qwen-only. Average book and code measurements equally. Resample documents within domain, paired across models and conditions. Report valid draws and support. Test the result separately on each source and inspect contribution per byte of the entire target. A common tokenizer or shared training data could favor Mochi.

For the scaling test, transfer the average parent-to-endpoint change at D768, D1024 and D1536 to the D2048 parent. Repeat from D2048 update 512 and 1024, interpolating donor levels in log steps at the same fraction of their budgets. Compare with holding, and at the last origin with a line fit to log steps at 256, 512 and 1024. Score absolute errors in nats at 1833, alongside all aligned tokens. D2048 aggregate scores were known before this test. The split by the two selectors was unseen. Compare using only the smaller-width results before computing D2048 endpoint statistics for that split.

### Inputs and execution

All corpus and score objects use the regional store for the original run. The Qwen scores and the D2048 time series already include per-token losses. The smaller widths need the exact same forward passes again with per-token output. Use `measure` at the parent and `temporal_mean` at the other updates, in `logbooks.169-mochiko-context`, with `--stage ctx262k --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --token-losses --conditions 4k 64k full`. Run books and code separately. Check against the archived counts, hashes, checkpoint identity and losses. Each job uses one H100. Retain the original artifact names in the input record.

| Width | Direct 65K step | 262K updates at the end of each mean |
| --- | ---: | --- |
| D768 | 11676 | 16, 32, 64, 95 |
| D1024 | 31064 | 16, 32, 64, 128, 254 |
| D1536 | 92431 | 32, 64, 128, 256, 512, 754 |
| D2048 | 224884 | 64, 128, 256, 512, 1024, 1833 |

### 14:36 UTC — Run the two selectors

[Mochi's pre-SFT checkpoint selection](https://github.com/marin-community/marin-logbooks/issues/37#issuecomment-6751602983) identifies step 393491. Confirmed the permanent save and OCDBT manifest, including the FP32 embedding shape 128256 × 6144. Run `uv run --no-sync python -m logbooks.182-mochi-longppl.launch --attempt 1 --gpus 32 --submit` on the committed snapshot. This uses the native query and position scaling, CP4, eight four-GPU workers on the same GB200 fabric, and the existing Grug weight loader. Verify a single document at all three lengths before the full panels. A synthetic four-device CPU case compares sharded predictor losses against a dense causal reference. This leaves multi-host restore and GPU kernels to verify.

The smaller-width runs use [the initial archive](https://github.com/marin-community/marin-logbooks/commit/dcfff92718cff28bc640ab175eb221a6f136aa16). Each scores one source and checkpoint on the exact input paths in `launch.py`. For each short length use `paired --condition 4k --panel book BOOKS QWEN_B MOCHI_B --panel code CODE QWEN_C MOCHI_C --candidate parent BASE_B BASE_C --candidate final END_B END_C` and repeat for 64k. Four CPU tests cover exact matching, subset contributions and paired differences.

### 14:46 UTC — Freeze the transfer rule

The [32-device scorer](https://github.com/marin-community/marin-logbooks/commit/8ac7e1ad226c3b117d3ac141eb240dd927693d72) restored the checkpoint. The one-document check produced 0.7203, 0.7011 and 0.6888 bits per byte. Both corpora are still in progress. All 36 smaller evaluations queued behind full H100 occupancy. Try GB200 with the same code and one GPU per job. Check identity and loss agreement with previous runs.

Use `uv run --no-sync python -m logbooks.182-mochi-longppl.forecast --archive ARCHIVE --scores SCORES --books BOOKS.gz --code CODE.gz --attempt 1 --condition 4k` and repeat for 64k. ARCHIVE contains the original #169 Qwen and D2048 score objects. SCORES holds the smaller models and Mochi. The first pass omits D2048 update 1833. Save point forecasts, then add `--verify` to open the last checkpoint. Repeat with `--exclude-overlap` to drop the audited project. The log-line control fits a least-squares line to the last three pilot points. All reported intervals resample documents only.

### 14:52 UTC — Two models on the same continuations

The [Mochi pass and paired analysis](https://github.com/marin-community/marin-logbooks/commit/8ac7e1ad226c3b117d3ac141eb240dd927693d72) finished for all 96 books and 63 projects. Run the paired command above with Qwen score filenames `cg169-{crossbooks,project}262-q35-tok.jsonl`, Mochi `lp182-mochi-1-{b,c}.jsonl`, and D2048 parent, update 1024 and Qwen3.5-2B-Base as candidates. The corresponding #169 suffixes are `d2048-65dir-a`, `d2048-262x16dirmean-u1024-a` and `q2b-tok`. Both models see the same text. Their token counts and effective local lengths may differ. We aligned 35,204 tokens covering 145,776 of 154,015 target bytes (94.6%). Each loss below pools tokens within source, then averages the two sources equally. Counts sum across sources.

| 4K selection | Tokens | Books / projects with picks | Qwen 4K → full (nats) | Mochi 4K → full (nats) |
| --- | ---: | ---: | ---: | ---: |
| Both | 247 | 26 / 8 | 5.53 → 0.27 | 4.44 → 0.22 |
| Qwen only | 422 | 61 / 22 | 4.38 → 0.42 | 0.95 → 0.37 |
| Mochi only | 102 | 31 / 6 | 3.66 → 1.97 | 3.94 → 0.53 |
| Neither | 34,433 | 96 / 63 | 1.25 → 1.20 | 0.77 → 0.74 |

At 4K, 131 of 800 Qwen and 104 of 453 Mochi picks lacked a matching token. Among matches the two selectors agree on 247 of 771 union tokens (32.0% pooled, 29.1% equally weighted by source, 95% document interval 18.4–36.9%). At 64K the counts are 112 both, 160 Qwen only and 67 Mochi only. Unmatched picks account for 61 of 333 and 53 of 232 respectively.

On Qwen-only picks, Mochi cleared the full-loss cutoff but fell short of the gain threshold on 389/422 tokens (258/287 books, 131/135 code). The same explanation applies to Qwen on just 42/102 Mochi-only picks. The difference is strongest in books. Qwen ends at 3.40 nats on those 89 book tokens versus Mochi's 0.76. Code has only 13 such tokens on six projects and ends at 0.55 versus 0.31. At 64K the analogous counts for missing just the gain threshold are 139/160 and 28/67.

Across all target bytes the 4K-to-full gain is 0.0507 BPB for Qwen and 0.0273 for Mochi. Full loss is 0.4308 versus 0.2730 BPB. The smaller Qwen 2B has the largest gain (0.0693) and highest full loss (0.5439) of the three. The matched Qwen-only part contributes 0.0127 BPB of the 0.0234 gain difference but only 0.00016 of the 0.15779 full-loss difference. Tokens selected by neither contribute 0.14955 BPB of that full-loss difference. These are descriptive differences on selected subsets, confounded by model size, data and local prediction. The next analysis adds paired intervals for these gaps.

The D768 parent GB200 pilot reproduced the original code inputs and checkpoint. Mean document BPB differed by at most 0.000131 across the three settings, with individual differences up to 0.00173. Moved the other still-queued jobs to GB200 batch priority. Cross-hardware rescoring adds numerical uncertainty.

### 14:55 UTC — Check dependence on the 4K baseline

In the [paired comparison](https://github.com/marin-community/marin-logbooks/commit/f5ef54aca69ab13dfa61e4ed1589e213ae52565f), the 95% document interval for Qwen minus Mochi full BPB is [0.133, 0.185]. For gain it is [0.0176, 0.0301] from 4K and [0.0040, 0.0091] from 64K. On Qwen-only selections, the difference in full loss is 0.051 nats [−0.030, 0.139] at 4K and 0.017 [−0.086, 0.132] at 64K. On Mochi-only selections it is 1.439 [1.081, 1.802] and 1.505 [1.144, 1.945].

The 4K BPB distribution has a near-zero tail. At <0.05 BPB, counts are 10/96 books and 31/63 projects for Mochi versus 0/96 and 15/63 for Qwen. This could reflect familiar text, repeated code or other predictability. The observations alone cannot establish training overlap. The following checks are exploratory. Run `sensitivity SOURCE QWEN MOCHI` separately for book and code. Exclude continuations with either 4K loss below 0.05, then separately compare only documents within 0.1 BPB at 4K. Conditioning on the local score changes the population and can induce regression to the mean.

### Exploratory local difficulty check

Using [the fixed filters](https://github.com/marin-community/marin-logbooks/commit/bdcc63d419e96b67e06fe497dbf159f2337a3c94) leaves a positive Qwen gain advantage on each source. Here gaps are Qwen minus Mochi BPB. Positive full gap favors Mochi, positive gain gap favors Qwen. Each interval resamples the retained documents.

| Source and 4K filter | Documents | Local gap | Full gap | Gain gap [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Books, all | 96 | 0.2780 | 0.2500 | 0.0280 [0.0215, 0.0363] |
| Both ≥0.05 BPB | 86 | 0.2256 | 0.1967 | 0.0289 [0.0216, 0.0383] |
| Within 0.1 BPB | 17 | 0.0850 | 0.0694 | 0.0156 [0.0071, 0.0250] |
| Code, all | 63 | 0.0844 | 0.0656 | 0.0188 [0.0098, 0.0298] |
| Both ≥0.05 BPB | 32 | 0.0996 | 0.0630 | 0.0366 [0.0193, 0.0569] |
| Within 0.1 BPB | 39 | 0.0272 | 0.0188 | 0.0083 [0.0030, 0.0146] |

Removing nearly predictable targets does not erase the pattern. Narrowing the starting difference roughly halves the gain gap. Even in that subset the starting losses differ. This does not identify an intrinsic retrieval advantage.

### Frozen predictions for D2048 update 1833

Use the [forecast source](https://github.com/marin-community/marin-logbooks/commit/c4a66d639da6fefd5baee87a58c3bb715888cd68) on the [analysis revision](https://github.com/marin-community/marin-logbooks/commit/9357f6e1d53994525e89cee99d434facbe90b892) without the verification flag. All three smaller endpoints were checked separately. Qwen-only minus Mochi-only full loss changes were +0.056, −0.086 and +0.028 nats. Each 95% paired interval included zero. Their average is near zero. The transfer rule predicts similar changes on the two groups from the D2048 parent. This forecasts the newly defined split only. The earlier study already examined the aggregate endpoint.

Each cell gives a predicted full loss in nats per matched token. The three transfers start at the parent, 512 and 1024. The last two columns hold the last value or extrapolate a line in log steps from 256 through 1024.

| Suffix | Selection | From parent | From 512 | From 1024 | Hold 1024 | Log line |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | both | 0.5005 | 0.5257 | 0.5571 | 0.5852 | 0.5846 |
| 4K | qwen only | 0.9563 | 0.9336 | 0.9464 | 0.9677 | 0.9600 |
| 4K | mochi only | 1.7332 | 1.7132 | 1.7340 | 1.7482 | 1.7355 |
| 4K | qwen selected | 0.7909 | 0.7799 | 0.7979 | 0.8215 | 0.8159 |
| 4K | mochi selected | 0.8766 | 0.8896 | 0.9179 | 0.9422 | 0.9384 |
| 4K | union | 0.9442 | 0.9303 | 0.9478 | 0.9704 | 0.9638 |
| 4K | aligned | 1.2764 | 1.2794 | 1.2798 | 1.2826 | 1.2811 |
| 64K | both | 0.6348 | 0.6660 | 0.7049 | 0.7492 | 0.7460 |
| 64K | qwen only | 1.2461 | 1.2128 | 1.2227 | 1.2573 | 1.2314 |
| 64K | mochi only | 2.0389 | 2.0376 | 2.0744 | 2.0848 | 2.0809 |
| 64K | qwen selected | 0.9900 | 0.9833 | 1.0050 | 1.0439 | 1.0274 |
| 64K | mochi selected | 1.1731 | 1.1871 | 1.2213 | 1.2526 | 1.2480 |
| 64K | union | 1.2104 | 1.2006 | 1.2220 | 1.2552 | 1.2405 |
| 64K | aligned | 1.2764 | 1.2794 | 1.2798 | 1.2826 | 1.2811 |

SHA256 of the complete pre-verification analyses including the gain forecasts and document intervals

- 4K `d0d75f670f8fe642bcdf9a12490c329c560215eef30332361e281cb04a725313`
- 64K `1fe36a1abac5f369be0cd46c5c9c5e7030327ad975b768be8f3225bdbfe21140`

### Results at D2048 update 1833

**Decision.** Keep both selectors for diagnosis. Report full loss, local loss and their difference together. There is no reliable evidence that the extension learns the Qwen-only subset more slowly. The late forecasts are useful on this panel. There is insufficient evidence to rank new recipes by transferring these curves.

We [recorded forecasts](https://github.com/marin-community/marin-logbooks/commit/f4a7e964188e29efd1c954d7a75026fa1cf07d93) before opening the D2048 endpoint by selector. Adding `--verify` reproduced all forecasts and interval endpoints to within 1e-10. The 4K results follow. LongPPL is exp(mean full loss in nats) on each fixed subset. Each domain has half the weight.

| Matched tokens | LongPPL parent → final | Full loss change, nats [95%] | Predicted from 1024 | Actual loss |
| --- | ---: | ---: | ---: | ---: |
| Both | 1.896 → 1.766 | −0.071 [−0.174, −0.017] | 0.5571 | 0.5690 |
| Qwen only | 2.827 → 2.600 | −0.083 [−0.133, −0.040] | 0.9464 | 0.9557 |
| Mochi only | 6.143 → 5.639 | −0.086 [−0.170, −0.018] | 1.7340 | 1.7297 |
| All Qwen picks | 2.432 → 2.243 | −0.081 [−0.124, −0.047] | 0.7979 | 0.8078 |
| All Mochi picks | 2.717 → 2.523 | −0.074 [−0.150, −0.028] | 0.9179 | 0.9256 |
| Either | 2.821 → 2.602 | −0.081 [−0.122, −0.049] | 0.9478 | 0.9562 |
| All aligned | 3.641 → 3.597 | −0.012 [−0.015, −0.009] | 1.2798 | 1.2802 |

Qwen-only minus Mochi-only change is +0.002 nats [−0.086, 0.096] with 3,991 of 4,000 valid draws. Books give −0.002 [−0.159, 0.148] and code +0.006 [−0.075, 0.118]. At 64K the estimate is −0.102 [−0.246, 0.040], with 3,980 valid draws. Actual losses there are 0.7145 both, 1.2292 Qwen only, 2.0628 Mochi only, 1.0125 Qwen selected, 1.2247 Mochi selected and 1.2267 either. Adding `--exclude-overlap` removes one project and leaves both contrast estimates unchanged. The 4K all-byte gain gap moves from 0.0234 to 0.0235. Shared pretraining exposure remains unknown.

The 771 tokens selected by either model at 4K comprise 2.2% of aligned tokens. They account for 0.000681 of the 0.004598 BPB decline across all bytes (15%). Full loss fell much faster on those tokens, but most of the aggregate improvement came from elsewhere.

#### How much did the forecasts help?

These are descriptive mean absolute errors in nats per token. Give equal weight to the three disjoint selected groups (both, Qwen only, Mochi only). The first number transfers changes from the smaller widths, the second holds the latest D2048 measurement. The line fits D2048 updates 256, 512 and 1024 against log steps.

| Target | Parent transfer / hold | 512 transfer / hold | 1024 transfer / hold | Log line |
| --- | ---: | ---: | ---: | ---: |
| 4K selection, full loss | 0.0242 / 0.0800 | 0.0273 / 0.0141 | 0.0085 / 0.0156 | 0.0086 |
| 64K selection, full loss | 0.0401 / 0.0895 | 0.0300 / 0.0270 | 0.0092 / 0.0283 | 0.0173 |
| 4K selection, gain | 0.0242 / 0.0777 | 0.0226 / 0.0322 | 0.0244 / 0.0225 | 0.0269 |
| 64K selection, gain | 0.0505 / 0.1013 | 0.0196 / 0.0362 | 0.0152 / 0.0352 | 0.0168 |

From the parent, the transfer misses Qwen-only and Mochi-only full loss at 4K by only 0.0006 and 0.0035. That precision is fragile. The three smaller models differ sharply and the same method misses the shared group by 0.0685. D1536 improves by 0.388 nats there versus 0.071 at D2048. At 512 the transfer loses to holding for full loss at both distances. At 1024 it beats holding for full loss on all six groups, but each paired 95% interval for the difference in absolute errors includes zero. On all aligned tokens at 1024 the absolute error for full loss is 0.0004 versus 0.0024 holding. The corresponding 4K gain errors are 0.0010 versus 0.0006. This is one width, recipe and training history. The bootstrap represents document sampling, with no estimate of run variance.

#### Execution and reproducibility

All 37 evaluations completed. The original 36 single-H100 requests were withdrawn while queued and replaced one for one with single-GB200 batch jobs using the same inputs. Mochi used 32 GB200s. Run the commands above from [this source snapshot](https://github.com/marin-community/marin-logbooks/tree/9357f6e1d53994525e89cee99d434facbe90b892/logbooks/182-mochi-longppl) in the Marin uv environment. For the comparison figure run `uv run --no-sync python -m logbooks.182-mochi-longppl.figure VERIFIED_4K.json mochi-qwen.png`.

The regional score prefix is `PREFIX/experiments/lp182/scores/` with PREFIX defined in `launch.py`. It contains `lp182-mochi-1-{b,c}.jsonl` and `lp182-d{width}-u{update}-{b,c}.jsonl`. The prior inputs use `PREFIX/experiments/cg169/` and the pinned corpus names in `launch.py`. They require authorized storage access. Checked 9,063 rows for token sums and matched archived corpus, checkpoint, prompt and target identities. Against #169, the largest absolute change in mean document BPB within any rescored source, checkpoint and condition was 0.000221. The largest individual change was 0.00554. No fresh training or GPU work remains.

### 26 December 2026 — Can the two fixed selectors predict which training recipe wins?

Continue the [selector study](https://github.com/marin-community/marin-logbooks/commit/bd71e5bb0881b576d8ea28d9642ba1f16319610a) with the five matched treatments defined in [progress_recipes.py](https://github.com/marin-community/marin-logbooks/blob/bd71e5bb0881b576d8ea28d9642ba1f16319610a/logbooks/169-mochiko-context/progress_recipes.py). Use the same Mochi and Qwen scores and byte alignment, without tuning the selector. The extension budget scales with width. Compare at approximately 7% of each budget (7, 18, 53 and 128 updates). This tests cross-width recipe choice at a common training fraction. It cannot identify the best recipe at 1833 updates.

Use ordinary 16× long sampling odds, 8×, 32×, and ordinary with 1.5× or 2× global attention learning rate. Start at the same direct 65K checkpoint within each width and measure a four-save average. Reuse the fifteen smaller runs and the ordinary D2048 control. Only the other four D2048 pilots need training. The smaller runs' aggregate losses were previously examined in #169. No alternative D2048 endpoint exists for this recipe grid. Use the published recipe and checkpoint IDs, keeping training separate from blinded evaluation.

**Primary prediction.** On the 4K union, compute each arm's full loss change in nats from ordinary within each width, then average the three effects. Weight books and code equally. Rank by lowest predicted loss, with ordinary included at zero and first in ties. Compare the ranking and regret to ordinary, copying D1536, selecting by full BPB, and selecting by context gain in BPB. Report the cost to aggregate local and full BPB. Also check 64K selection, intersections, one-sided groups, individual sources and dropping the audit overlap. Repeat the entire paired comparison on 4000 document bootstrap draws. Report point winner, sign agreement, uncertainty and regret even if results are indistinguishable. Freeze the prediction before analyzing the alternative D2048 scores. No adaptive retraining. One shuffle per arm limits claims about small effects.

**Commands.** From the archived Marin tree use `python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size d2048 --phase 262k --updates 128 --at-update 16 --at-update 32 --at-update 64 --long-weight 8 --wandb-mode offline --accelerator GB200 --from-direct-65k --attention inherit --run`. Repeat for 32, and twice at 16 with `--global-attention-lr-multiplier` 1.5 or 2. Use one 64 GB200 training group at a time, 536,870,912 tokens each. The 8× dry run reproduced the registered ID and parent, with saves at 224900, 224916, 224948 and 225012.

Use the same `temporal_mean` options above on each cohort, checkpointing at the four offsets in WINDOWS added to the direct 65K steps above. Score books and code separately on one GPU at batch priority. Save score files under `PREFIX/experiments/lp182/recipes/lp182-r-d{width}-{arm}-{b,c}.jsonl`. All training and scoring code is unchanged from [the previous snapshot](https://github.com/marin-community/marin-logbooks/tree/bd71e5bb0881b576d8ea28d9642ba1f16319610a/logbooks/169-mochiko-context).

### Correction before any selector effects were measured

The #169 cleanup inventory included the pre-deletion list. The deletion plan removed the first three saves of every smaller matched pilot. The original 30 smaller score jobs stopped before measurement with missing checkpoints. Verified metadata and OCDBT manifests for all 15 smaller final saves and the D2048 ordinary save against storage directly. Use the final single checkpoint consistently at all four widths for the primary analysis, with identical prediction and ranking rules. Replace `temporal_mean` by `measure`, omit `--steps`, use the last step in each window, and save files with `lp182-raw-` in place of `lp182-r-`. Keep the D2048 four-save means as a secondary check of whether the training choice is sensitive to averaging. No changes to training or the fixed selectors. The archived #169 score files allow a smaller-width comparison of raw versus mean aggregate loss. They do not contain the per-token outputs required by this experiment.

### Forecast and verification procedure

The training and evaluation jobs use [the registered source](https://github.com/marin-community/marin-logbooks/commit/432a2df1a9db2b977eadb997c35ed39598a07adb) with the [final-checkpoint correction](https://github.com/marin-community/marin-logbooks/commit/9e0a30e213188cbcc7a85da5279dc5effe012d41). Training uses the CPU Iris driver with the same XLA shard autotuning setting as the ordinary 128-update control. The output folder names retain the #169 pilot IDs to match the archived training code. The #182 job names end with the arm in progress_recipes.py. The four training drivers are sequential and the evaluations run at batch priority. No changes to the 65K parent.

Run `uv run --no-sync python -m logbooks.182-mochi-longppl.recipes --archive ARCHIVE --selectors SELECTORS --scores RECIPES --books BOOKS.gz --code CODE.gz --condition 4k` and repeat with 64k. Use the Qwen and Mochi files from the first experiment and the score filenames above. Omitting `--verify` opens only the smaller pilots and the ordinary D2048 final checkpoint. Compare against `--verify raw` on the full grid. Repeat with `--exclude-overlap` and separately with `--verify mean`, keeping the smaller inputs fixed. The latter estimates whether a decision made with single-save pilots also works after averaging the recipient. Project resampling is joint across widths and arms. Regret is the selected arm's loss minus the lowest observed loss. The best arm on this panel is chosen from noisy estimates. Bootstrap winner frequencies reflect document variation only.

### 15:55 UTC — Frozen D2048 recipe forecast

Ran the [blinded analysis](https://github.com/marin-community/marin-logbooks/commit/d83811ee7930342877ee0779914dcd1c880362c6) on the 30 smaller single-save panels and the two ordinary D2048 single-save panels. No alternative D2048 scores were loaded. All seven checks passed. Values below are changes in mean full loss (nats per token in the union) versus the ordinary 16× sampling rate and unmodified optimizer. Lower is better.

| Arm | D768 | D1024 | D1536 | Predicted D2048 [95%] | 4K forecast level | 64K forecast level |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0 | 0 | 0 | 1.0018 | 1.3076 |
| 8× odds | −0.0080 | −0.0274 | +0.0384 | +0.00098 [−0.01555, 0.01821] | 1.0027 | 1.3217 |
| 32× odds | −0.0031 | −0.0012 | +0.0533 | +0.01632 [0.00265, 0.03182] | 1.0181 | 1.3261 |
| 1.5× global rate | +0.0005 | +0.0061 | −0.0022 | +0.00146 [−0.00136, 0.00585] | 1.0032 | 1.3075 |
| 2× global rate | −0.0014 | −0.0001 | −0.0006 | −0.00069 [−0.00417, 0.00434] | 1.0011 | 1.3065 |

**Choice before verification.** Choose 2× global rate under the registered rule. The 4K order is 2× rate, ordinary, 8× odds, 1.5× rate, 32× odds. The 64K selection also favors 2× rate. Transferred full BPB and both transferred gain BPBs choose the same optimizer change. Copying D1536 alone selects 1.5×. The predicted 4K advantage over ordinary is only 0.07% in LongPPL. The bootstrap selects 8× sampling in 41.3% of draws and 2× rate in 36.9%. This instability and disagreement between widths are material. The intervals here describe resampling the donor documents, without training or extrapolation uncertainty.

The 8× pilot had reached its last save by the freeze. The code held its scores out. The two blinded SHA256 digests are `a7838c0a2d262d5ecd1c78d84e619dd54488362c166ca65ee798b9a2c75fea55` (4K) and `17e4cf243685ed3770661374f6e5b26458486a437bd3313f9f68c425cc0d8c9a` (64K).

### 16:49 UTC — Both sampling pilots have finished

The [frozen ranking](https://github.com/marin-community/marin-logbooks/commit/c6bf0690940d88190556d9adc0e93bfa9a732db6) put 32× sampling last. On the same 4K union at D2048 the raw 32× checkpoint scores 0.00591 nats lower than ordinary [−0.02153, 0.00864]. The expected change was +0.01632. Book losses rise 0.00258 nats and code losses fall 0.01440. The 8× change was −0.00189 [−0.02184, 0.01783] against +0.00098 predicted. These are the paired results using `paired --candidate ordinary ... --candidate odds32 ...` and likewise for odds8. Both intervals include zero. D1536 reversed the smaller widths' sampling effects, and the sign flipped back at D2048. Keep the registered ranking and both learning-rate checks unchanged.

### Averaging and retention

After each recipe's training succeeds, evaluate the last checkpoint and the four-save average independently on both sources. Require valid matching score files in storage, matching checkpoint metadata digests, and terminal success of the four evaluations. Then remove the three intermediate checkpoints and verify the retained endpoint's object inventory. The four final saves remain available for follow-up. Reproducing the averages from weights will require retraining. Use their stored per-token scores for reanalysis.

Plot the primary verification with `uv run --no-sync python -m logbooks.182-mochi-longppl.recipe_figure RAW_4K.json recipe-comparison.png`. Each change is relative to the ordinary run at that width. The bootstrap covers document variation conditional on the runs.

### D2048 recipe verification

**Keep the 16× baseline.** The [frozen transfer rule](https://github.com/marin-community/marin-logbooks/commit/c6bf0690940d88190556d9adc0e93bfa9a732db6) forecast 2× global attention learning rate first and 32× long sampling odds last. The lowest observed loss came from 32× odds on both the 4K and 64K selections. None of the four changes was distinguishable from zero on the primary panel. The data do not justify switching recipes.

The primary result uses the 771 tokens selected by at least one model at 4K, matched exactly across tokenizers. Compare final checkpoints after 7, 18, 53 and 128 extension updates. Changes from ordinary are in nats per selected token. Lower is better. Intervals are paired 95% document bootstrap intervals. Both sources receive equal weight. Forecasts and intervals matched the blinded run to within 1e−10.

| Recipe | Forecast | Measured [95%] | Books | Code | Fraction ranked first across draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0 | 0 | 0 | 1.9% |
| 8× odds | +0.00098 | −0.00189 [−0.02184, 0.01783] | −0.00348 | −0.00030 | 15.3% |
| 32× odds | +0.01632 | −0.00591 [−0.02153, 0.00864] | +0.00258 | −0.01440 | 42.7% |
| 1.5× rate | +0.00146 | −0.00481 [−0.01218, 0.00367] | −0.00481 | −0.00481 | 31.4% |
| 2× rate | −0.00069 | −0.00269 [−0.01067, 0.00733] | −0.01025 | +0.00487 | 8.7% |

The selected 2× rate came third. Its gap to 32× odds was 0.00322 nats [−0.01342, 0.02204]. Choosing by transferred full BPB or context gain also picked 2× rate. Copying D1536 would have picked 1.5× rate, 0.00110 nats behind the best observed loss. Keeping ordinary costs 0.00591 nats against that same estimate. Choosing the best observed arm after the fact biases these shortfalls upward.

| Mean absolute effect error across four alternatives | 4K selection | 64K selection |
| --- | ---: | ---: |
| Three-width average | 0.00834 | 0.01569 |
| D1536 alone | 0.02604 | 0.04602 |
| Predict no change | 0.00382 | 0.00789 |

The average got 1/4 directions right at 4K and 2/4 at 64K. D1536 alone got 2/4 and 1/4. At 4K, 32× odds improved selected-token loss by 0.0031 and 0.0012 at D768 and D1024. Its 0.0533 regression at D1536 dominated the forecast. The effect reversed again at D2048. Copying the nearest width made that error worse.

#### Robustness

| Recipe | Full BPB change | 4K BPB change | 4K gain change | Raw 64K union | Averaged 4K union | Averaged 64K union |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8× odds | −0.000196 | −0.000335 | −0.000139 | −0.00504 | +0.00281 | +0.00837 |
| 32× odds | −0.000154 | +0.000071 | +0.000225 | −0.01772 | −0.00075 | +0.00338 |
| 1.5× rate | −0.000048 | −0.000113 | −0.000066 | −0.00493 | +0.00039 | +0.00902 |
| 2× rate | −0.000097 | −0.000082 | +0.000015 | −0.00386 | +0.00025 | +0.01248 |

The first three columns use all bytes at the last save. Positive gain means greater improvement from extra history. The last three columns use nats per selected token from the indicated suffix. The 32× point advantage shrank from 0.59% lower LongPPL to 0.075% when averaging the four D2048 saves. The ordinary average scored best at 64K. Removing the project flagged for overlap left the primary point estimates unchanged.

At 4K, 32× changes full loss by −0.01393 on shared selections, −0.00763 on Qwen-only and +0.01453 on Mochi-only. The 1.5× rate improved each group's point estimate slightly. One shuffle and few documents with Mochi-only tokens limit interpretation. On raw full BPB, 8× ranked first and every paired 95% interval crossed zero. Rescoring the raw D2048 control versus #169 moved full BPB by +0.000053 on books and −0.000012 on code. Differences on this scale call for repeated scoring and independent training seeds before selecting a winner. This pilot tests recipe effects early in extension. There is no measured full-budget speedup or reliable basis for extrapolating a winner to 1,833 updates.

#### Cost and cleanup

All four 64-GB200 training runs and 50 score jobs succeeded on the corrected grid. There were 30 failed reads of removed intermediate saves before the correction. For 8×, 32×, 1.5× and 2× respectively the training workers' Iris job durations were 1594, 1603, 1648 and 1614 seconds (roughly 115 GB200 hours combined, excluding evaluation). Each run used 536,870,912 tokens. The ordinary control was reused. Scores from all 50 files passed the row and token-sum checks. All 34 rescored reference files matched archived identities and target counts. The largest source-by-condition aggregate BPB change versus the prior archive was 0.000292.

After verifying the four evaluations for each new recipe against the stored score files and the original metadata digests, removed steps 224900, 224916 and 224948 of those four runs. Deleted 15,711 objects totaling 3,355,364,748,878 bytes. All objects in the four retained final checkpoints at step 225012 matched their original sizes and ETags, totaling 1,118,456,521,539 bytes. Shared parents, previous control runs and the score files were untouched. No GPU work remains.

### 27 December 2026 UTC — Weight tokens continuously

Can weighting reduce uncertainty without losing the signal needed to choose a recipe? Use the [same frozen selectors, panel, four widths and five arms](https://github.com/marin-community/marin-logbooks/commit/39077abc1390df449b6de0494787956f3e370cc1). This is a retrospective test. D2048 hard-selection results are known. Use the existing per-token files only, without additional training or scoring.

For a selector, let g be recent minus full loss and l the full loss, both in nats. Compute the following per-token weights. Take the maximum of the two selectors' weights after computing each independently. Average token losses with normalized weights within each source, then average the two sources equally. Reuse the weights across all models, widths and recipes.

- Hard union of g > 2 and l < 2 within each selector, as before.
- Product of sigmoids at (g − 2)/T and (2 − l)/T for T = 0.1, 0.25, 0.5, 1 and 2 nats.
- Gain clipped to [0,5], also multiplied by exp(−l) as a separate variant.
- Uniform weighting on all aligned tokens as a dilution control.

Report effective sample size (inverse sum of squared normalized token weights), analogous concentration by document, and weight mass on the original picks. Give the paired 95% interval for each D2048 recipe change and average interval width over the four alternatives. Resample documents within source jointly across all methods, widths and recipes, 4000 draws.

**Prediction.** Average smaller-width changes from ordinary. Measure signed effects, mean absolute error (MAE) over the four alternatives, the corresponding zero-change error, Pearson correlation across the four effects, Spearman rank correlation including ordinary and decision regret. Also compare every pair of widths. Raw MAEs on different weighted targets have different scales, so compare to zero and always evaluate each method's choice against the same original hard-union target. Lower regret is better. To pick a method before calculating D2048 weighted outcomes, leave one smaller width out at a time and choose the lowest average hard-target regret across these three predictions from the other two. Ties prefer hard, then lower temperatures in order, linear, confidence, uniform. Primary condition is the 4K suffix with single-save pilots. Keep the chosen method fixed for 64K, project exclusion and D2048 four-save sensitivity checks. No claim of statistical independence across arms, methods or widths.

Run `HF_HUB_OFFLINE=1 uv run --no-sync python -m logbooks.182-mochi-longppl.weighting --archive ARCHIVE --selectors SELECTORS --scores RECIPES --books BOOKS.gz --code CODE.gz --condition 4k` with the previously scored panels and pinned cached tokenizers. Save the donor-only selection, then add `--verify` to include D2048. Repeat at 64k. Read only the equal-domain 4K selection for model choice.

### 04:35 UTC — Smaller-width choice before D2048 reanalysis

[Analysis source](https://github.com/marin-community/marin-logbooks/commit/2f0b8ea66acaddfe12fb693b4c91f87e04246903). Eleven focused CPU tests passed. The 4K donor-only output has SHA256 `cab3f3831f49459cfec5ac7266e71b2ce3dadf325e450c80ab78ab92ae944898`. At 64K it is `d85ba41673476dfa966b9852947d21a0dc1772e3df7b5edfba6919c0dc76b485`.

The unweighted control wins on the three donor folds with mean hard-target regret 0.01454 nats per selected token. Hard and T=0.1 tie at 0.02485, T=0.25 and linear at 0.02690, T=0.5, T=1 and confidence at 0.02737, and T=2 at 0.02754. Keep uniform as the donor-selected control. The best alternative to hard among the context-weighted variants is T=0.1 by this criterion. The hard, uniform, linear and T≤0.5 choices all predict the 2× global rate on the 4K task. At T=0.5 it is nearly tied with ordinary. Confidence and T=1 choose ordinary, and T=2 chooses 1.5× rate. None select higher long sampling odds. These observations are conditional on the known original D2048 hard result. No D2048 files enter this selection pass.

### Post hoc check of the single-save comparisons

One marginal interval for 32× sampling missed zero. Check the 72 equal-domain single-save comparisons together (two suffixes, nine weightings, four alternatives). Standardize the centered paired bootstrap deviations by their respective bootstrap standard deviations. Take the 95th percentile of each draw's largest absolute standardized deviation to construct simultaneous bands. The same sorted documents and seeded draws preserve dependence between conditions, including identical uniform controls. Run `weighting --condition joint --verify` with the same paths. This checks multiplicity across this sweep only.

### Weighting results

**Keep the 16× recipe.** Continuous weighting produced narrower intervals, yet none of the nine methods beat predicting zero change or picked its own best single-save recipe at D2048 under either suffix. This retrospective comparison uses the same 159 documents, 35,204 matched token spans and short pilots. The [smaller-width choice](https://github.com/marin-community/marin-logbooks/commit/da0958abf6cea2026819d1b6742f56a66b5fbfa9) was frozen before evaluating the new weighted D2048 outcomes. The known original outcome limits what this can establish.

The table shows 4K single-save results. Effective counts measure weight concentration after giving books and code equal weight. They do not count independent observations. Mass is the fraction of weight on the 771 hard picks. Width is mean paired 95% interval width for the four changes in full-context loss versus ordinary. Width and mean absolute errors are in thousandths of a nat per weighted token. Ratio divides forecast error by the error from predicting zero. Pearson r compares the four signed changes, and Spearman ρ ranks all five arms. The last column repeats the error ratio at 64K (339 hard picks).

| Method | Eff. tokens | Eff. docs | Mass | Width | Error | Zero | Ratio | r | ρ | 64K ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard | 579 | 22.4 | 100% | 25.93 | 8.34 | 3.82 | 2.18 | −.78 | −.7 | 1.99 |
| T=0.1 | 610 | 22.3 | 96.3% | 24.19 | 9.24 | 4.22 | 2.19 | −.96 | −.9 | 2.13 |
| T=0.25 | 731 | 24.1 | 86.4% | 21.86 | 9.19 | 4.29 | 2.14 | −.97 | −.8 | 2.02 |
| T=0.5 | 3,162 | 64.3 | 42.4% | 11.43 | 5.73 | 2.39 | 2.40 | −.87 | −.9 | 2.12 |
| T=1 | 20,479 | 137.5 | 12.1% | 4.31 | 2.18 | 0.86 | 2.53 | −.44 | −.8 | 2.26 |
| T=2 | 30,138 | 149.0 | 5.4% | 2.96 | 1.30 | 0.55 | 2.34 | −.43 | −.8 | 2.29 |
| Linear | 2,561 | 56.7 | 35.5% | 15.42 | 7.80 | 4.92 | 1.58 | −.98 | −.7 | 1.54 |
| Confidence | 1,404 | 31.5 | 54.0% | 13.02 | 6.45 | 2.57 | 2.51 | −.53 | −.8 | 3.36 |
| Uniform | 33,287 | 151.0 | 2.0% | 2.66 | 0.97 | 0.50 | 1.93 | −.64 | −.6 | 1.93 |

At T=0.5 the mean interval narrowed 56%, while the magnitude of the typical change shrank 37%. At T=2 results approach the uniform control. Linear weighting had the lowest observed error ratio, with a paired excess error over zero of 2.88 [−0.03, 6.60] in the same units. For hard selection that difference was 4.52 [−0.28, 11.26]. Four effects sharing a control are too few to infer a general reversal from negative correlations. Neither dropping the flagged project nor averaging four D2048 saves yielded any ratio below one at either suffix.

**Recipe choice.** Uniform, selected on the smaller widths, picked the same 2× global attention learning rate as hard selection. They both incurred 3.22 thousandths of a nat per hard-selected token above the lowest D2048 point estimate. Linear and T=0.5 made the same choice. The 32× sampling arm had the lowest single-save loss for hard, linear and T≤0.5. The other four methods favored 8× on their own targets.

| Linear weights, 4K | D768 | D1024 | D1536 | Forecast | D2048 [paired 95% interval] |
|---|---:|---:|---:|---:|---:|
| 8× sampling | −2.01 | −8.35 | 16.03 | 1.89 | −4.42 [−15.49, 6.54] |
| 32× sampling | 0.90 | 3.13 | 27.23 | 10.42 | −10.87 [−21.20, −0.56] |
| 1.5× global rate | −0.25 | 2.02 | −2.29 | −0.17 | −3.24 [−7.82, 1.86] |
| 2× global rate | −1.41 | −0.54 | 0.04 | −0.64 | −1.16 [−5.60, 3.73] |

The 32× effect had the opposite sign at every smaller width. Pearson correlations of the linear effects with D2048 were −.75, −.33 and −.90 in order. Only the linear 4K 32× marginal interval excluded zero among 72 comparisons. The [joint check](https://github.com/marin-community/marin-logbooks/commit/7f2392de496a19dbd111cf95ab66ecf229f79c31) gave a critical value of 3.258 and a simultaneous interval of [−28.04, 6.31] for that change. All bands included zero. The four-save estimate was +3.05 [−3.63, 9.37]. The bootstrap covers document variation conditional on the trained checkpoints. It cannot estimate variation across training seeds.

**Verification.** Twelve CPU tests passed. All 54 input fingerprints matched, the hard results and paired endpoints reproduced to 1e−10, and the three-width forecasts matched the donor-only pass. No new model runs or checkpoints. The verification files have SHA256 `98a2d3959bdbf71e71b723be0238d7b5b559fd7389736fbb2d2beca36c763637` (4K), `6300209eb806680e1e99f9cc7d0397e89f60f589db0a89aa4c88977fce345a48` (64K) and `4b186fd76bccb79fddb27e28258a9037218cb791a5da6f5208f951a8eb3cb1bf` (joint).

### 27 December UTC — Size, initial difficulty and evidence

The 35B selector has about 3B active parameters versus about 23B for Mochi. Across 422 Qwen-only 4K marks, Mochi already had suffix loss below two nats on 354, versus 29 of 102 in the other direction. Compare the raw continuation losses of [Qwen3.5 397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), 35B-A3B-Base and Mochi. The public 397B checkpoint is post-trained. Use raw text without a chat template and retain the 35B base control. Differences can include training stage, data, tokenization, attention and model size.

1. Use the original two natural panels. Select exact token matches with both suffix losses at least 2 nats and absolute gap at most 0.5. Compare gain, starting loss, ending loss and recovery below 2. Repeat at 0.25 and 1 and inspect both models' difficulty bins. Primary 4K, sensitivity 64K. Report equal-source differences with paired 4,000-draw document intervals, also omitting the known overlap. Matching on suffix loss makes the gain and ending loss gaps mechanically related. No selection on full loss.
2. Hold inference settings fixed to measure the change from the merged 65K parent to extended Mochi. The parent's 262K result measures extrapolation. Compare with the earlier Mochiko trajectories, retaining checkpoint averaging differences.
3. Use teacher-forced official MRCR answers (66 cases, 2/4/8 needles at 16K) and 64 random 12-digit lookups. Contrast removing the answer-bearing turn with full context. Compare swapping the requested key against swapping irrelevant keys in the lookup, with exact greedy success as an extra readout. These measure reliance on distant information under controlled perturbations.

Use `difficulty --panel book BOOKS QBOOK MBOOK --panel code CODE QCODE MCODE --audit-overlap` offline on the earlier score files. Use the same selection for the larger comparator. Keep raw texts and per-token outputs out of Git. Stop after measuring the available checkpoints. No new model training.

### Controlled panel

Build with `controlled build --mrcr /tmp/m169-oracle16-v1.jsonl.gz --lookup /tmp/m169-eval16-v1.jsonl.gz --out /tmp/lp182-controls.jsonl.gz` from the frozen #169 inputs. Their respective SHA256 values are `bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682` and `2ed8f9a04f6a055adeafe586a88df5c48ee513e25a4758282f0424a69138bb7e`. Use all prompts per example. Compare the five views of each official MRCR and synthetic lookup answer with `controlled analyze --corpus PANEL.gz REF.jsonl OTHER.jsonl`. Require matching prompts, targets and scores. The swap changes which distant value answers the query, the placebo changes unrequested keys. Compare teacher-forced loss on the original answer. The greedy exact metric is for synthetic lookup only.

### Matched difficulty results on the 35B base model

[Offline analysis](https://github.com/marin-community/marin-logbooks/commit/4476d2c6af3890468fc67562f131de391be15423) on the original scores reproduced the 35,204 matched spans and the earlier aggregate differences. SHA256 of output `8c9c0019d35eff01e339a33ce0d56239f95ac22ce45174665909fd971be5021f`. On all aligned tokens, Qwen minus Mochi gain was +0.0678 nats [0.0500, 0.0881] for 4K. On tokens hard for both models with starting loss within half a nat, the direction reversed.

| Suffix | Tokens / documents | Qwen gain | Mochi gain | Gain gap [95%] | Qwen minus Mochi full loss [95%] |
|---|---:|---:|---:|---:|---:|
| 4K | 1,829 / 120 | .2246 | .2877 | −.0631 [−.1040, −.0243] | .0885 [.0484, .1316] |
| 64K | 1,720 / 118 | .2194 | .2578 | −.0383 [−.0764, .0004] | .0451 [.0049, .0854] |

At 4K Qwen went from 4.1362 to 3.9116 and Mochi from 4.1108 to 3.8231. Books account for the advantage (gap −.1267 [−.1818, −.0797]). Code was unresolved (+.0005 [−.0607, .0616]). Tight and loose matching give −.0600 and −.0676. Omitting the overlap gives −.0631. Without matching, the both-hard gain gap was +.0923 and the initial gap +.6203. The model starting with more loss usually has more to gain. Matching is descriptive and does not remove all model differences.

### Pre-extension and endpoint measurements

The [controlled build](https://github.com/marin-community/marin-logbooks/commit/694ecc7253829ff52b5202e5e07025d14969f21a) produced uncompressed SHA256 `eed53ffd71abec1edfc43e6e69fc2236486d89386397bce342bc509991f510f1`. Run `launch --gpus 32 --attempt 1 --checkpoint parent --controls CONTROLS --submit` and repeat with `--checkpoint end`. CONTROLS is the East 2A experiment object `lp182/corpus/controls-eed53ffd.jsonl.gz`. The parent is the 11-checkpoint merge at step 390251. Use the deployed 262K attention settings for both. Reuse step 393491 natural scores. Each run uses one 32 GB200 gang on the East 08A compute cluster sharing the East 02A bucket. Also run the pinned Qwen3.5-35B-A3B-Base with the original #169 `measure --stage qwen --size 35B-A3B --sources mrcr lookup --batch-tokens 16384 --token-losses` on the control panel using four East 2A H100s, FLA 0.6.2 and Accelerate 1.12.0.

### Extend the earlier Mochiko comparison

Use `extension --archive ARCHIVE --scores SCORES --books BOOKS.gz --code CODE.gz` then add `--parent-attempt 1` for the new Mochi results. Report changes from the parents using all continuation bytes and paired resampling, with each source contributing half. Show change in short and full loss alongside the change in gain to distinguish improvements with context from degradation on the suffix. Pilot score filenames and averaging conventions follow the previous forecast.

### Ladder and 397B comparison

[Extension analysis](https://github.com/marin-community/marin-logbooks/commit/ec29751cd7c7ab5202b7b84a9d12d7113d077968), output SHA256 `a16674ddd1476854eac6c3cc819f6cfd0ecd343925ecad959eeea16c3f88c705`. Endpoint minus parent in thousandths of a bit per byte. The endpoint averages four saves. The parent is a single checkpoint at each width. Negative changes in loss and positive changes in gain are improvements.

| Width | Full loss | 4K loss | 4K gain [95%] | 64K loss | 64K gain [95%] |
|---|---:|---:|---:|---:|---:|
| 768 | −4.85 | −2.43 | 2.42 [1.76, 3.15] | −2.89 | 1.95 [1.38, 2.52] |
| 1024 | −4.66 | −1.01 | 3.64 [2.85, 4.49] | −2.19 | 2.47 [1.85, 3.14] |
| 1536 | −7.91 | −0.22 | 7.69 [6.11, 9.40] | −1.09 | 6.82 [5.40, 8.42] |
| 2048 | −4.60 | −0.81 | 3.79 [2.96, 4.72] | −1.04 | 3.56 [2.79, 4.34] |

The 4K gains after extension were .05001, .04934, .04631 and .04667 BPB. D1536 started at just .03862 versus .04288 at D2048. The jump in D1536 improvement comes in part from the starting point. The data support improving loss with extension at every width but do not show monotone growth in the benefit.

Launched the [parent, endpoint and 35B control](https://github.com/marin-community/marin-logbooks/commit/ccdd1be93895309e1f1725caa4b5e3bc269a113b) as `lp182-mochi-parent-1`, `lp182-mochi-end-1` and `lp182-q35-controls-1`. The controlled panel matched its compressed checksum after upload.

**Larger comparator.** Use the [official 397B-A17B FP8 weights](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/tree/ea5b4f81096f3901c91dea97f81324302495781d), a post-trained, quantized model. No public base variant at this size was found. The two Qwen tokenizer fingerprints matched after disabling normalization. Score raw continuation token IDs, one temporary East 02A node (8 H100s, 64 CPU, 1100 GB RAM and 1200 GB disk, six-hour limit). Create an isolated Python 3.12 environment with vLLM 0.34.0 and run `large_qwen --worker-python /tmp/lp182-vllm/bin/python --controls CONTROLS --job lp182-q397-1` from the GPU environment. TP8, chunked prefill, compilation and graphs enabled. Some natural sequences fill 262,144 positions, so score the last label from its requested decode log probability. Check the shortcut against ordinary prompt log probabilities on a short prefix first. No permanent model replica. Both precision and post-training can influence comparison with the smaller control.

### Common-target sensitivity

Pairwise matching can compare different tokens for different Qwen sizes. In addition to the original primary analysis, check one common set selected only when all three suffix losses are at least 2 nats with range at most 0.5. Report sample support, include an exploratory range of 1, and keep equal-source all-byte results as the unconditional comparison. Use the same paired resampling as before. This is a sensitivity analysis defined after seeing the 35B comparison, before seeing any 397B results. The two local normalized Qwen tokenizer fingerprints both equal `421ff9f3e90bed4a2698a5a59a7e9064ad0c57307058934466438b4f9e937092`. In the dry run the initial one-spare-position guard rejected full-length examples. The published 397B launch uses the final label as the decode target and allows length 262144. All 159 natural full views fill this length with the Qwen vocabulary.

Run `common --panel book BOOKS BIG_B MOCHI_B SMALL_B --panel code CODE BIG_C MOCHI_C SMALL_C` for the common set, where BIG uses `lp182-q397-1-{b,c}.jsonl`, MOCHI uses the step 393491 panels and SMALL is the original 35B reference. The [397B scoring job](https://github.com/marin-community/marin-logbooks/commit/46c9f0d2b25b4b786e4b968eb4d0836a3aebfcae) is `lp182-q397-1`. The CPU suite for the three-way comparison, scorer, controls, difficulty and trajectory analysis passed 11 tests.

### Mochi extension results

Both [Mochi runs](https://github.com/marin-community/marin-logbooks/commit/ccdd1be93895309e1f1725caa4b5e3bc269a113b) succeeded with eight tasks each. Checked 288 book rows, 189 code rows and 650 controls per checkpoint (natural endpoint scores reused). Prompt and target identities matched the frozen corpora. All lookup interventions preserve full prompt token counts. Output SHA256 for `extension --parent-attempt 1` is `f2e9f064f1740739b4e75e3be204c2e5bbded7b62aad91c3cb73d7137a0052b8`. SHA256 for `controlled analyze` with parent first is `76e273959822bb416953c4b5e42f8dc8fdcabaf547faf7ea12c71ce4ac71c656`.

**Net effect on the same natural continuations.** Equal domain results in bits per byte, with paired document intervals. The parent is the merged step 390251 checkpoint evaluated beyond its training length under the deployed endpoint attention settings. The endpoint is step 393491. Any change can also reflect continued training, checkpoint averaging, or distribution differences.

| Measure | Parent | Endpoint | Change [95%] |
|---|---:|---:|---:|
| 4K loss | .30120 | .30030 | −.00089 [−.00418, .00118] |
| 64K loss | .28750 | .28657 | −.00093 [−.00417, .00120] |
| Full loss | .30325 | .27299 | −.03027 [−.03664, −.02484] |
| Gain vs 4K | −.00206 | .02732 | .02937 [.02446, .03484] |
| Gain vs 64K | −.01576 | .01359 | .02934 [.02448, .03482] |

For history beyond 64K, the parent lost .01576 BPB by taking the extra history. The endpoint gained .01359. Thus about 54% of the measured improvement removed the initial penalty, with the remaining 46% representing a net advantage over the endpoint's own 64K loss. Books improved .04982 [.04085, .06020] and code .00886 [.00613, .01235]. Excluding the overlap changes the balanced estimate from .02934 to .02939. A forecast based solely on extension gains can mislead when starting penalties differ by this much.

**Controls around 16K.** Both checkpoints nearly saturated recovery on real MRCR. Full answer perplexity changed from 1.03102 to 1.02954, with oracle-normalized recovery .98159 to .98164 (change .00005 [−.00203, .00200]). Removing the requested answer increased loss by .29230 and .29262 BPB. Both models recovered all 64 random answers with intact or placebo evidence and none with short, decoy or swapped evidence. Full lookup loss fell .01398 [.00952, .01827] BPB. Swapping the queried key versus irrelevant keys raised original-answer loss by .82763 and .84760 respectively. Failure to reproduce the original under a swap does not establish what alternative the model generated.

### Distant controls after observing saturation

Use both Mochi checkpoints for a follow-up beyond the parent's training length. Keep the 24 original 131K–262K MRCR cases including eight per needle count. Eleven have answer distance above 65,536. Add 32 novel two-step lookups with random warehouse-to-parcel mappings at the end and parcel-to-tracking-number mappings separated by about 128K tokens of book text. Balance queried positions in the first table. Permute parcel IDs in that table, either changing the requested binding or preserving it while changing two others. Compare the original answer under full, decoy, swap, placebo and 4K suffix prompts. Keep the earlier primary metrics. Do not compare these difficulty-adjusted tasks directly to the single-step 16K rate as a distance effect.

Build with `distant_controls --books BOOKS.gz --oracle /tmp/m169-oracle262-v1.jsonl.gz --out /tmp/lp182-distant.jsonl.gz`. Repeat the 32 GB200 command for each checkpoint with `--controls-only --attempt 2` and the new panel. Analyze as above with the original parent first. Three tests passed, including a direct check of the requested relationship under all interventions.

### Long MRCR and two-step lookup results

The [distant panel](https://github.com/marin-community/marin-logbooks/commit/4382b3a15b53220e360f3196e2f2cc18dc91d05c) has uncompressed SHA256 `d5d244196cec030600b00fa94aab6b8cbf100e56fbb8896f0b00fa434e9d8cfa` and compressed SHA256 `52dd14c239480d84c5f9c339603dbf662b93f6501183fe15244feef79e0d4093`. The East 02A experiment object is `lp182/corpus/distant-d5d24419.jsonl.gz`. Both runs `lp182-mochi-parent-2` and `lp182-mochi-end-2` completed, eight tasks each. Both output files had exactly 280 rows with consistent per-token totals, prompt and target hashes and matched intervention token counts. Run `controlled analyze --corpus /tmp/lp182-distant.jsonl.gz lp182-mochi-parent-2-controls.jsonl lp182-mochi-end-2-controls.jsonl` from the score directory. Output SHA256 `558e08d4edfe5a391b3904dee6e0ab24ad9dbd98ec534e6018cda8ad254de7e5`.

| Measure | Merged parent | Endpoint | Paired change [95%] |
|---|---:|---:|---:|
| MRCR full answer loss (BPB) | .01056 | .00593 | −.00463 [−.00622, −.00317] |
| MRCR removal penalty (BPB) | .30224 | .30228 | +.00004 [−.00216, .00200] |
| MRCR oracle-normalized recovery | .98135 | .97837 | −.00297 [−.00949, .00449] |
| Two-step full loss (BPB) | .11315 | .05227 | −.06087 [−.08831, −.03672] |
| Two-step swap minus placebo loss (BPB) | .33814 | .46842 | +.13027 [.08982, .17482] |

**Real MRCR.** Perplexity on the 24 full answers fell from 1.03493 to 1.01947. Loss also fell when the requested turn was removed. The removal penalty barely moved. In an exploratory split, perplexity moved from 1.02889 to 1.02190 on the 11 cases with answer distance beyond 65,536 and from 1.04164 to 1.01679 on the other 13. These results support better answer prediction. The evidence for improved retrieval on MRCR alone is weak.

**Two-step binding.** The requested parcel facts were 119,616 to 129,381 Marin tokens from the query. Full exact matches increased from 25 to 29 out of 32. Four successes were new and none were lost. A two-sided exact sign test on those four changes gives p=.125, so this small accuracy comparison remains tentative. Placebo matches rose from 27 to 30. Both checkpoints reproduced the original answer just once after swapping the relevant key and never after substituting the number or truncating the history. The stronger swap penalty means the endpoint was more sensitive to which parcel was requested. Scoring the original answer cannot establish that the model produced the newly correct number.

**Natural-text spread.** Comparing each document's 64K loss minus full loss before and after extension, gain increased in 94 of 96 books and 57 of 63 code projects. The count with positive gain rose from 14 to 65 books and 16 to 35 projects. The remaining 59 documents had no net benefit from history beyond 64K on their scored continuation. All uncertainty reported here is over examples, conditional on these checkpoints.

### Qwen evaluation placement in Reno

On 2026-12-27 at 21:34 UTC, Iris canceled `lp182-q397-1` and `lp182-q35-controls-1` before either reached an East 2A worker. They had waited for capacity for about 16 hours. The one-for-one replacements use `--target-cluster cw-rno2a` on the Marin hub.

| Job | H100s | Source snapshot | Expected score files and rows |
|---|---:|---|---|
| `lp182-q397-rno-1` | 8 | [397B](https://github.com/marin-community/marin-logbooks/commit/46c9f0d2b25b4b786e4b968eb4d0836a3aebfcae) | `lp182-q397-rno-1-{controls,b,c}.jsonl` with 650, 288 and 189 rows |
| `lp182-q35-controls-rno-1` | 4 | [35B](https://github.com/marin-community/marin-logbooks/commit/ccdd1be93895309e1f1725caa4b5e3bc269a113b) | `lp182-q35-controls-rno-1.jsonl` with 650 rows |

Verified the saved launch arguments against the originals. Only the cluster, job names and output names changed. Inputs and score storage remain in the same East 2A bucket. Use these filenames for the controlled, difficulty and common-target comparisons above.

### Qwen 35B and Mochi on the same controls

On 2026-12-27, `lp182-q35-controls-rno-1` completed all 650 trials. The score file `lp182-q35-controls-rno-1.jsonl` has SHA256 `bf3bb29e937c2ba2adf0c40eaf6f75a807d6f948bc0a5479ad8209caedaec318`. Verified the pinned Qwen3.5-35B-A3B-Base revision `0f0813072d2358973511097385626f21fcb6d422`, unique trial keys, finite token losses and their sums. Every prompt hash, target hash, target byte count and corpus digest matched both Mochi files. The worker logged a Torch fallback during initialization.

**Real MRCR.** On 66 examples (22 each with two, four and eight needles), 0.04806 of Qwen’s 0.04878 BPB gain advantage came from its higher loss with only 4K context. Full-answer perplexity was 1.02954 for Mochi and 1.02660 for Qwen. Perplexity uses each model’s own tokens. The table compares matched answer bytes. Differences are Qwen minus endpoint Mochi with paired 95% bootstrap intervals from 10,000 resamples.

| Metric | Mochi | Qwen 35B | Difference [95% interval] |
|---|---:|---:|---:|
| 4K loss (BPB) | 0.30389 | 0.35195 | +0.04806 [0.04202, 0.05478] |
| Full loss (BPB) | 0.00861 | 0.00789 | −0.00072 [−0.00173, 0.00031] |
| 4K minus full (BPB) | 0.29528 | 0.34406 | +0.04878 [0.04259, 0.05558] |
| Removed turn minus full (BPB) | 0.29262 | 0.33908 | +0.04646 [0.04039, 0.05324] |
| Oracle-normalized recovery | 98.16% | 98.65% | +0.49 pp [−0.02, 0.99] |

The removal penalty also depends on how well the model can predict the answer without the requested turn. Dividing that penalty by query-only minus oracle loss puts both models near the same ceiling. The interval includes zero for both recovery and full loss.

**Random lookup.** On 64 tracking-number questions, both models exactly recovered 64/64 intact and 64/64 placebo answers under teacher forcing. Both matched the original answer on 0/64 after a relevant swap. The 4K loss difference was +0.00055 BPB [−0.01224, 0.01309]. Qwen gave the correct answer more probability with full context (0.01540 versus 0.05215 BPB, difference −0.03675 [−0.04172, −0.03207]). Swapping the requested key instead of unrelated keys raised original-answer loss by 1.08843 BPB for Qwen and 0.84760 for Mochi, a difference of +0.24083 [0.20664, 0.27683]. This measures sensitivity to the remote binding. The score does not test whether the model produced the newly assigned number.

Reproduce with the frozen controls and the downloaded scores in `$s` using the [published analysis](https://github.com/marin-community/marin-logbooks/tree/6f3c1ecaa19fae679ba3ab9d9dce4a4950600d55/logbooks/182-mochi-longppl).

```bash
uv run --no-sync python -m logbooks.182-mochi-longppl.controlled analyze \
  --corpus /tmp/lp182-controls.jsonl.gz \
  "$s/lp182-mochi-end-1-controls.jsonl" "$s/lp182-q35-controls-rno-1.jsonl" \
  "$s/lp182-mochi-parent-1-controls.jsonl" > comparison.json
```

The analysis output has SHA256 `e5d67e9396f4d2f988c9a72bdd164a8fc0cb2be3fd5f1fe6acdb38dab0f706d6`.

**397B failure.** `lp182-q397-rno-1` prepared 650 controls, 288 book trials and 189 code trials and downloaded the pinned weights. The isolated environment installed `vllm==0.34.0` with `torch==2.14.0+cpu`. Importing the vLLM CUDA extension failed with `ImportError: libcudart.so.13: cannot open shared object file` before scoring. The score prefix contained no 397B outputs. The 397B difficulty comparison and three-model common-target analysis remain unmeasured. No retry was launched. A future attempt should pin a compatible CUDA build of PyTorch and verify the vLLM import and CUDA availability before downloading weights.

### Corrected CUDA worker for the 397B evaluation

The original isolated install selected CPU PyTorch. For `lp182-q397-rno-2`, the scorer builds its own Python 3.12 environment with the cu130 PyTorch index, `torch==2.14.0+cu130`, upstream `vllm==0.34.0`, Marin’s CUDA 13.0 compiler bootstrap and FlashInfer Python and cubin packages at 0.7.3. A separate process imports the vLLM CUDA backend and runs a small reduction on each of eight visible devices before the parent fetches the model. The model revision, prompts, per-token scoring, graph capture and compilation settings are unchanged.

The Linux x86-64 resolution selected the expected CUDA runtime. On a local ARM GB10, the same isolated setup imported vLLM and completed a GPU reduction. The eight-device check then correctly refused to continue with only one GPU visible. All 22 offline #182 tests passed. These checks leave the H100 execution and short scoring parity check to the run.

From a clean checkout of this revision, with `root` pointing at the local Marin CLI checkout and `prefix` set to the same East 2A Marin store as `launch.PREFIX`, the one authorized 397B attempt uses

```bash
uv run --project "$root" --no-sync iris --cluster=marin job run --no-wait --enable-extra-resources \
  --target-cluster cw-rno2a --tracking-category evaluation \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/182 \
  --description "Compare Qwen3.5 397B FP8 with Mochi on exact continuations and evidence controls" \
  --secret-behavior isolate -e MARIN_PREFIX "$prefix" --job-name lp182-q397-rno-2 \
  --cpu 64 --memory 1100GB --disk 1200GB --gpu H100x8 --extra gpu --timeout 21600 \
  -e TOKENIZERS_PARALLELISM false -e PYTHONUNBUFFERED 1 -e TRITON_CACHE_DIR /tmp/lp182-triton \
  -e TRITON_HOME /tmp/lp182-cg-triton -e HF_HOME /tmp/lp182-hf -e HF_HUB_DOWNLOAD_TIMEOUT 300 \
  -e HF_HUB_ETAG_TIMEOUT 60 -e VLLM_WORKER_MULTIPROC_METHOD spawn \
  -- python -m logbooks.182-mochi-longppl.large_qwen \
  --controls "$prefix/experiments/lp182/corpus/controls-eed53ffd.jsonl.gz" --job lp182-q397-rno-2
```

Expect `lp182-q397-rno-2-{controls,b,c}.jsonl` in the original score directory. The verified 35B and Mochi files remain fixed.

### 397B retry stopped during FP8 weight processing

Iris ran `lp182-q397-rno-2` in Reno on 2026-12-28 UTC from [the corrected configuration and source](https://github.com/marin-community/marin-logbooks/blob/24bd5a57e6fff1d92d81e1399e645d500ec8c0e8/logbooks/182-mochi-longppl/notebook.md#corrected-cuda-worker-for-the-397b-evaluation). The eight-device check passed at 00:23:09 with vLLM 0.34.0 and Torch 2.14.0+cu130. The worker prepared 650 control, 288 book and 189 code trials. It loaded the pinned snapshot and the loader reported 24.43 seconds to read the weights.

At 00:28:20, all eight ranks failed during FP8 postprocessing before the scoring parity probe. The FlashInfer linear layer called `deepgemm_post_process_fp8_weight_block` and `requant_weight_ue8m0_inplace`. TorchInductor tried to initialize Triton's NVIDIA driver and raised `Could not create or locate cache dir`. In Triton 3.8.0, `runtime/cache.py:57` raises this error when `knobs.cache.dir` is empty, before it attempts to create the directory. The launch specified `TRITON_CACHE_DIR=/tmp/lp182-triton`. The logs do not establish why the effective setting was empty inside the workers. A focused check would inspect the setting inside the spawned processes and compile a small GPU kernel before weight loading.

Iris reported one failed task and no preemptions. A listing with `fsutil` confirmed zero files for this attempt under the original score prefix. There is no 397B estimate for the controlled, difficulty-matched or common-target comparisons. The earlier 35B and Mochi results stand. Monitoring stopped without another submission.

### FP8 cache repair and 397B trial

The preceding run failed inside Triton's cache manager during vLLM FP8 weight conversion. In the isolated vLLM 0.34.0 environment on a local GB10, a spawned process with an empty `TRITON_CACHE_DIR` reproduced the same `InductorError` at `triton/runtime/cache.py:57` on a 256 by 256 FP8 tensor. The upstream operation succeeded with a valid directory. This establishes a reproducer, although the original source of the empty setting on Reno remains unknown.

The worker now sets both `TRITON_CACHE_DIR` and `triton.knobs.cache.dir` under the temporary environment in every tensor-parallel rank before calling the standard vLLM weight loader. The preflight also spawns a process and runs `requant_weight_ue8m0_inplace` before fetching weights. Starting from the same empty setting, all four scales changed and every reconstructed value equaled 1.5 exactly. The 22 offline tests passed. Compilation and CUDA graphs remain enabled.

Use the [previous command](https://github.com/marin-community/marin-logbooks/blob/24bd5a57e6fff1d92d81e1399e645d500ec8c0e8/logbooks/182-mochi-longppl/notebook.md#corrected-cuda-worker-for-the-397b-evaluation) unchanged except for replacing both occurrences of `lp182-q397-rno-2` with `lp182-q397-rno-3`. This keeps one Reno worker with eight H100s, a six-hour timeout, the same pinned weights and the original 650 control, 288 book and 189 code trials. The three score filenames share the new job prefix.

### FlashInfer sampling preflight

[The third Reno launch](https://github.com/marin-community/marin-logbooks/blob/303ca3c2ac512df1cf97452ba8d903cf86405242/logbooks/182-mochi-longppl/notebook.md#fp8-cache-repair-and-397b-trial) passed the FP8 test and loaded the model on all eight ranks (46.67 GiB per rank). During the sampler warmup at 01:02 UTC on 2026-12-28, FlashInfer failed to start `ninja`. Iris reported a failed task. An `fsutil` listing showed no score panels. The environment had installed Ninja 1.13.2, but launching Python by absolute path left the isolated environment's executables off the search path.

The next launch prepends the environment's bin directory to `PATH`, sets `VIRTUAL_ENV` for both subprocesses and pins Ninja. Before fetching weights, the spawned probe now invokes the same top-k and top-p FlashInfer sampler used in engine initialization. From a cold local GB10 cache, Ninja compiled the kernel and both rows returned the intended token (17). The compiled FP8 probe and 22 offline tests passed.

For `lp182-q397-rno-4`, use the [recorded command](https://github.com/marin-community/marin-logbooks/blob/24bd5a57e6fff1d92d81e1399e645d500ec8c0e8/logbooks/182-mochi-longppl/notebook.md#corrected-cuda-worker-for-the-397b-evaluation) with both occurrences of `lp182-q397-rno-2` replaced by `lp182-q397-rno-4`. Keep the 8 H100s in Reno, six-hour cap, tensor parallelism, CUDA graphs, scoring code and all three panels unchanged.

### Qwen 397B results on the frozen panels

**Mochi had the lowest full-context loss. Qwen 397B and Mochi gained about the same on tokens they both found hard at 4K.** In the three-way check, both gained more than Qwen 35B on the same tokens. Ranking the models by average gain over all bytes puts 35B first, the opposite of its position on the matched sample.

The evaluation `lp182-q397-rno-4` used [revision f3d916ed](https://github.com/marin-community/marin-logbooks/blob/f3d916ed953377e69d075fb2192912d31652173a/logbooks/182-mochi-longppl/notebook.md#flashinfer-sampling-preflight) and the command in that entry. It ran for 47m28s on eight Reno H100s on 2026-12-28 UTC. CUDA, FP8 conversion and FlashInfer sampling passed. The first 16 target log probabilities agreed exactly with ordinary prompt scoring on the short probe. That check does not establish parity with a second engine at 262K. This was one scoring pass with the post-trained Qwen3.5-397B-A17B-FP8 release. The smaller Qwen is a 35B-A3B base model. Architecture, training stage, quantization, inference implementation and active parameter counts differ. These data cannot isolate a model-size effect.

#### Natural continuations

Gain is the reduction in loss on a fixed continuation from giving the model more history. Books (96 documents) and code (63 projects) each get half the weight. We resampled whole documents within each source 4,000 times, paired across checkpoints. Brackets show 95% intervals. Correction to the dry run above. For 397B, 157 of 159 full sequences filled 262,144 positions. Two code prompts plus targets used 262,130 and 262,142 positions. All covered the full input text.

| Model | 4K BPB | 64K BPB | Full BPB | Gain from 4K | Gain from 64K |
|---|---:|---:|---:|---:|---:|
| Mochi endpoint | .30030 | .28657 | .27299 | .02732 | .01359 |
| Qwen 397B | .39365 | .37199 | .35437 | .03929 | .01763 |
| Qwen 35B | .48149 | .45081 | .43078 | .05072 | .02004 |

Relative to Mochi, 397B started .09335 BPB worse at 4K and ended .08138 worse. It closed .01197 [.00896, .01528] BPB of that gap. Relative to 35B, 397B started .08784 better and ended .07641 better. Its measured gain was .01143 [.00724, .01607] BPB smaller. A higher starting loss gives a model more room to improve.

**Primary pairwise test.** Of 35,204 aligned target tokens, keep those with suffix loss ≥2 nats for both models and a gap ≤.5 nat. The selection uses only suffix losses. Each row below uses its own selected tokens. Values are nats per token. Crossing means ending below 2 nats.

| Suffix | Tokens / documents | 397B start → full | Mochi start → full | 397B gain | Mochi gain | Difference | Crossing 397B / Mochi |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 1,990 / 122 | 4.0468 → 3.7086 | 4.0300 → 3.6952 | .3381 | .3348 | +.0033 [−.0319, .0398] | 12.83% / 13.12% |
| 64K | 1,886 / 115 | 4.1217 → 3.9156 | 4.1020 → 3.8890 | .2061 | .2131 | −.0070 [−.0472, .0286] | 9.00% / 9.15% |

At 4K, books favored Mochi (397B minus Mochi −.0443 [−.0773, −.0115] on 1,730 tokens). Code leaned toward 397B (+.0509 [−.0115, .1137] on 260). The equal-domain estimate masks that split. Dropping the known overlapping project gave +.0010 [−.0351, .0364]. Tightening the gap to .25 gave −.0089 [−.0585, .0403] and widening to 1 gave −.0081 [−.0402, .0275]. Among all aligned tokens the 4K gap was +.0320 [.0233, .0415]. In the 4K starting loss bins, 397B gained .378 more where it started at 2–4 nats and Mochi below .5, versus .019 less where both started at 2–4. This dependence on starting loss is partly mechanical because gain includes the starting loss.

**Three-way sensitivity test.** Require all three suffix losses ≥2 nats and a range ≤.5 nat, again matching whole token byte spans. This fixes the comparison set across models. Support is thin in code. Matching leaves uncertainty about the size and direction of the 397B versus Mochi difference.

| Suffix | Book / code tokens | Mochi gain | 397B gain | 35B gain | 397B − Mochi | 397B − 35B |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 682 / 89 | .2066 | .2049 | .1281 | −.0017 [−.0547, .0513] | +.0768 [.0290, .1319] |
| 64K | 615 / 90 | .1560 | .1810 | .1113 | +.0251 [−.0171, .0677] | +.0697 [.0071, .1408] |

On those 771 tokens at 4K, 397B and 35B started within .001 nat of each other. The larger model ended .0775 nat better. Widening the range to 1 nat retained 2,016 tokens and gave +.0752 [.0387, .1184] for 397B minus 35B. The 64K difference was less robust at the wider range (+.0273 [−.0079, .0655]).

#### Evidence controls at 16K

The 66 official MRCR answers include 22 each with 2, 4 and 8 needles. We scored answer perplexity under teacher forcing. BPB gives a common byte denominator across tokenizers. The lookup task uses 64 random 12-digit values. Each task has five conditions and 10,000 paired bootstrap draws.

| Metric | Mochi | 397B | 35B |
|---|---:|---:|---:|
| MRCR full answer PPL | 1.0295 | 1.1629 | 1.0266 |
| MRCR full BPB | .00861 | .04537 | .00789 |
| MRCR 4K to full gain, BPB | .29528 | .30526 | .34406 |
| MRCR removing the requested turn minus full, BPB | .29262 | .32442 | .33908 |
| MRCR oracle-normalized recovery | .9816 | 1.0041 | .9866 |
| Lookup full BPB | .05215 | .02012 | .01540 |
| Lookup queried swap minus placebo swap, BPB | .84760 | .88868 | 1.08843 |

397B assigned lower probability to the full MRCR answer than Mochi (+.03676 [.02802, .04643] BPB). Only 4% of its full-answer loss came from the final token scored via decode. Its gain advantage was uncertain (+.00999 [−.00111, .02086]). Recovery divides the removal penalty by the query-to-oracle loss difference. For 397B those were .32442 and .32309 BPB, so the ratio slightly exceeds one. It is not accuracy. All three recovered 64/64 intact and placebo lookup values and 0/64 original values under 4K, decoy or relevant swap. The 397B relevant-swap penalty exceeded Mochi’s by .04108 [.01509, .06688] BPB. A penalty on the original answer alone cannot tell us which alternative the model would generate.

#### Tokenizer correction and sensitivity

The earlier fingerprint check loaded both tokenizers with `PreTrainedTokenizerFast`. That is how the 397B worker loaded its tokenizer. The 35B scorer used `AutoTokenizer`, which selected `Qwen2Tokenizer`. With normalization disabled, the actual backend fingerprints begin `421ff9f3` and `9689c218` respectively. Re-encoding every prompt and target using the scorers’ respective loaders and pinned revisions reproduced both sets of token counts. The byte strings matched throughout. All natural target IDs matched, so the natural target alignments used above remain valid.

As a post hoc check, omit a whole document if either Qwen tokenizer returned different IDs for any scored prompt or target. Recompute `common_draws` on the retained documents and `controlled._report` with fresh paired draws on the retained MRCR cases.

- No books or random lookups differed. Three prompts in two code projects differed. Excluding both projects left 754 matched tokens at 4K. The gain differences were +.0004 [−.0618, .0590] versus Mochi and +.0857 [.0331, .1398] versus 35B. At 64K the differences were +.0278 [−.0234, .0729] and +.0787 [.0009, .1566].
- On MRCR, 78 prompts and two distinct answers differed in tokenization across 30 cases. On the remaining 36, full loss was .04191 BPB for 397B, .00853 for Mochi and .00827 for 35B. The 397B minus Mochi difference was +.03338 [.02383, .04327] BPB.

**Implication for scaling.** Keep short loss, full loss and their paired change together. Compare recipes on a fixed sample chosen independently of their full-context scores. Report matched difficulty as a diagnostic alongside unconditional BPB, with separate book and code estimates. The ranking reversal shows why a scaling curve for raw gain alone can reward weaker short-context prediction. This comparison does not validate extrapolation to a larger training run.

#### Verification and reproduction

Retrieved the three files from `PREFIX/experiments/lp182/scores/` using fsutil, with the original East 2A prefix from `launch.py`. Storage requires project access. Confirmed all 1,127 unique rows, checkpoint revision, finite per-token scores, sums, byte counts and corpus, prompt and target hashes against the frozen data and earlier scores.

| File | Rows | SHA256 |
|---|---:|---|
| `lp182-q397-rno-4-controls.jsonl` | 650 | `062018d791ad7d3858e05b5ba0bab1359209683c26152ddd3b86a67392c4eb8a` |
| `lp182-q397-rno-4-b.jsonl` | 288 | `bae75988a6232c490caf8d30a34fbec2936a522b6cbc51463ddebba4ce31abb9` |
| `lp182-q397-rno-4-c.jsonl` | 189 | `26dacf8a16947aa128c7575aeb032049632cbcac87c53df8324566ec5b675cd0` |

Use the evaluation revision and local copies of the frozen data. Set `s` to the #182 score directory, `a` to the #169 score directory, `b` and `c` to the crossbooks262 and project262 v1 compressed corpora and `controls` to the eed53ffd controls. Use the pinned tokenizers in the local Hugging Face cache.

```bash
pre=logbooks.182-mochi-longppl
uv run --no-sync python -m "$pre.controlled" analyze --corpus "$controls" "$s"/lp182-mochi-end-1-controls.jsonl "$s"/lp182-q35-controls-rno-1.jsonl "$s"/lp182-q397-rno-4-controls.jsonl > "comparison397.json"
uv run --no-sync python -m "$pre.difficulty" \
  --panel book "$b" "$s"/lp182-q397-rno-4-b.jsonl "$s"/lp182-mochi-1-b.jsonl \
  --panel code "$c" "$s"/lp182-q397-rno-4-c.jsonl "$s"/lp182-mochi-1-c.jsonl --audit-overlap > "difficulty-q397.json"
uv run --no-sync python -m "$pre.common" \
  --panel book "$b" "$s"/lp182-q397-rno-4-b.jsonl "$s"/lp182-mochi-1-b.jsonl "$a"/cg169-crossbooks262-q35-tok.jsonl \
  --panel code "$c" "$s"/lp182-q397-rno-4-c.jsonl "$s"/lp182-mochi-1-c.jsonl "$a"/cg169-project262-q35-tok.jsonl > "common.json"
```

Analysis SHA256 in command order

- `comparison397.json` — `6cf6fd96973c810706fe538ede03481dfedc062af9e35199021c1e4690bae67b`
- `difficulty-q397.json` — `81919158866018d8e0c5057856b5c9c3d7585afcb29a2516b81361c613c02af7`
- `common.json` — `fccba3ac3b220ae263ec5a1e70b8e8312a4bdebc8e8d2aedda8aad0d2d8aa5ac`

### Forecast short loss and context gain together

**Decision.** Can smaller widths tell us how much 262K training to buy or which recipe reaches a gain target faster? This is a retrospective check. We have seen these checkpoints and inspected the ordinary curves. Hold out larger widths in the fit. Use individual saves throughout because the averaging schedule changes with width. Earlier four-save endpoint estimates answer a different question.

Use the 34 positive ordinary checkpoints and four 65K parents in #169 `horizon_262.GRID`, the two cross panels, and #182 raw 7% pilots. The budgets are 95, 254, 754 and 1,833 updates. At 4,194,304 tokens per update, fractional progress x equals extension tokens divided by that width’s budget. Represent model scale by width, which also varies with depth on this ladder.

Fit 4K BPB and the two gains G4 and G64 against f(x) = (1 − (x/.07)^−β)/β, using log(x/.07) at β = 0. Center each positive trajectory separately. For each outcome, allow slope a + b log₂(width/1024). Select a shared β from 0, .05, .125, .25, .5 and 1 by pooled donor residuals. Compute full BPB as 4K loss minus G4, then 64K loss as full plus G64. For fixed β these linear fits are equivalent to fitting full directly. This tests the shared time and scale structure.

With just the parent, add the average smaller-width change through 7% and forecast from there. With a pilot, anchor to three measured points through 64 updates for D1536 or 128 for D2048. Compare against holding the last save, transferring average changes at equal progress, and extrapolating the pilot’s own log slope. Reuse donor slopes on #169’s second panel, with only a parent or a 64-update anchor. The second panel measures document sensitivity on the same training runs.

Only one budget per alternative is available. Estimate a local shift in log tokens for each recipe and gain by regressing the paired donor effects on the fitted ordinary slopes through zero. Transfer that shift to D2048 and compare with zero change and simple averaging. Invert observed D2048 gain on the adjacent 64/128/256 ordinary saves by log interpolation only on rising, bracketing segments. This estimates token equivalence at 128 updates. It cannot measure an alternative plateau, wall time or first passage between saves. Bootstrap 4,000 whole-document draws jointly across models on each panel, conditional on the fitted power and these training runs.

```bash
uv run --no-sync python -m logbooks.182-mochi-longppl.joint --scores scratch/scores --recipes scratch/lp182/recipes/scores --corpus /tmp > scratch/lp182/joint.json
```

### Same checkpoint, different score passes

The first run stopped because re-scoring ordinary D2048 at 128 updates differed from the #169 score by more than .00001 BPB. Manual comparison confirmed the same checkpoint, prompt hashes, target hashes, bytes and target counts. Keep the recipe effects paired within #182 and the ordinary time increments paired within #169. Check the identity directly, record the repeat difference and also invert after substituting the #182 center. The latter mixes two scoring passes and is a sensitivity check. Use the same command.

### What transferred to D2048

**Use a short pilot to forecast the ordinary curve. Keep 16× sampling.** Three smaller widths predicted most of the remaining 4K gain at D2048. Their recipe effects missed the direction for two of four alternatives and the magnitude errors were larger than predicting no change.

![Measured versus predicted gain and loss, with estimated token speedups](joint.png)

[Reproduction source](https://github.com/marin-community/marin-logbooks/tree/c53e0f2f044e87198c865c1d0ece6245f1700ade/logbooks/182-mochi-longppl) and [command](#forecast-short-loss-and-context-gain-together). The local result SHA256 was `1eade2b05ba17e33d54350a4cb36411b52add8a1ac51d833a69b86e6a3bdcf6c`. Use `uv run --no-sync python -m logbooks.182-mochi-longppl.joint_figure scratch/lp182/joint.json joint.png` for the plot. Verified the original checkpoint identities and matched prompts, targets and corpora. All 24 offline tests passed. No new training or inference.

#### Ordinary training

Training on D768, D1024 and D1536 selected the log curve (β = 0). The smaller-width fit predicted +.000608 BPB of G4, +.000407 of G64 and −.000562 of full loss per doubling of extension tokens at D2048. Fitting D2048’s complete raw series afterward gave +.000639, +.000439 and −.000585. β = .05 was close on the smaller widths (residual RMS .000337 versus .000330). There is no well-identified asymptote here. Do not extrapolate logarithmic improvement indefinitely.

The direct fitted G4 slopes per doubling rose from .000466 at D768 to .000553, .000562 and .000639. At the same time, final raw G4 fell overall from .05066 to .04779. A lower final gain at a larger width can coexist with a steeper response to more extension tokens. This ladder varies depth and token budget as well as width. Four widths cannot establish a universal exponent.

The primary D2048 pilot uses 32, 64 and 128 updates, ending at 537 million tokens. The last forecast is at 1,833 updates (7.69 billion tokens). All loss and gain values below are BPB, equally weighting 96 books and 63 code projects after pooling bytes within each domain.

| Updates | Predicted G4 | Observed G4 | Predicted G64 | Observed G64 | Predicted full | Observed full |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | .04581 | .04635 | .01807 | .01868 | .47211 | .47154 |
| 512 | .04641 | .04668 | .01848 | .01891 | .47155 | .47118 |
| 1,024 | .04702 | .04724 | .01889 | .01938 | .47099 | .46991 |
| 1,833 | .04753 | .04779 | .01923 | .01988 | .47051 | .46976 |

The endpoint G4 miss was .55% of the level but 10% of the remaining gain (.002352 predicted versus .002613 measured). G64 missed 35% of the remaining gain. Full loss fell .003053 against .002305 predicted. The model expected 4K loss to rise .000047 and it fell .000441. The endpoint G4 forecast error was −.000261 [−.001354, .000823] over document resamples.

| Mean absolute forecast error in thousandths of a BPB | 4K loss | G4 | G64 | Full loss |
|---|---:|---:|---:|---:|
| Last pilot save | .382 | 1.837 | 1.196 | 2.220 |
| Average equal-progress change | .825 | .522 | .698 | 1.347 |
| Pilot’s own log slope | .274 | .548 | .444 | .409 |
| Joint width fit | .367 | .324 | .544 | .691 |

For G4, joint minus last-save error averaged −1.513 [−2.100, −.635] in this table’s units. The pilot-only line did better for full loss and G64. We have evidence that forecasting the ordinary trajectory helps, but no single best predictor for all quantities.

**Controls for extrapolation.** At D1536 the first two widths selected β = .05. With just the parent the final G4 prediction was .04281 versus .04710 actual. With the 16/32/64 pilot it was .04687. The D2048 parent-only prediction was closer (.04824 versus .04779). On a second panel of 96 books and 96 projects, transfer the same first-panel slopes with one D2048 measurement at update 64. The final G4 prediction was .04042 versus .04018 actual. Over updates 512 and 1,833 the joint G4 error averaged .000130 versus .002268 for holding and .000108 for equal-progress transfer. The second panel shares the training trajectories. Neither check was prospective.

#### Recipe effects at 128 updates

Speed is ordinary tokens needed to match alternative gain divided by the tokens used by the alternative. A 1.14× ratio means that roughly 146 ordinary updates would match the gain of 128 alternative updates. Observed ratios interpolate ordinary gains. All intervals below condition on the 91–98% of document draws with rising, bracketing segments. Direct paired gain differences include every draw.

| Relative to 16× | Predicted G4 speed | Measured G4 equivalent [95%] | Predicted G64 speed | Measured G64 equivalent [95%] |
|---|---:|---:|---:|---:|
| 8× odds | .47× | .87× [.55, 1.34] | .51× | 1.25× [.83, 1.85] |
| 32× odds | .91× | 1.14× [.74, 1.60] | .98× | 1.21× [.80, 1.85] |
| 1.5× global rate | 1.04× | .94× [.63, 1.16] | 1.27× | 1.00× [.77, 1.40] |
| 2× global rate | 1.08× | 1.01× [.71, 1.25] | 1.34× | 1.16× [.88, 1.74] |

The G4 effect error averaged .000245 BPB against .000214 for donor averaging and .000111 for zero. G64 errors were .000244, .000203 and .000137 respectively. No paired 95% interval for gain or full loss excluded zero. The largest G4 estimate, 32×, was +.000225 [−.000374, .000857]. Of that, .000071 came from higher 4K loss and .000154 from lower full loss. For 8× odds the 4K and 64K rankings disagree. These are metric-specific estimates and do not measure throughput.

The ordinary repeat shifted G4 by +.000072 and G64 by −.000096 BPB. Substituting its center moved G4 ratios by at most .012× and G64 by .036×. Document intervals omit training variation and model-selection uncertainty. To distinguish a lasting speedup from a change in the plateau, the next informative test would measure the same alternatives at several later budgets and on paired training seeds.

### Paired learning curves at D1024

**Question.** Does 32× long-document sampling or a 2× learning rate on global attention give an early advantage that fades, or an advantage that persists through the scheduled budget? A finite run can only establish persistence within this budget. We chose D1024 because all three ordinary full-length runs still have the final four checkpoints and the 65K parent is intact. This is a within-width study. A new width would be needed for another scale test.

**Design.** Use the same D1024 65K parent at step 31,064, attention, optimizer clock, model seed and data shuffle seeds 262144, 262145 and 262146. Sampled rows can change with the odds. Reuse the #169 ordinary 16× controls from `repeat_pilots.interleave_pilot(seed, "full")`. Train exactly two alternatives for each seed on the #182 research branch. Each run has two eight-H100 replicas, 254 updates, 4,194,304 tokens per update. Total new training is 6,392,119,296 tokens. Keep training at or below 96 H100s and combined evaluations plus training at or below 104 H100s.

Use the same eight saves as the original training schedule. Measure all three seeds at updates 32, 64, 128 and 254. Include the shared parent and show earlier saves at 2, 4, 8 and 16 on seed 262144 as a descriptive check since the repeat controls no longer have those checkpoints. Use the original 96 books and 63 code projects with the original inherited QK and 4K, 64K and full views. Score every matched save on H100s, using the same scorer and raw checkpoints. Use the original initial baseline scores if needed. Average bytes within domain, then give each domain half weight. Preserve per-document scores and verify alignment before deleting this experiment’s redundant intermediates. Leave all parents, archived controls and other experiments untouched.

**Readout fixed before training.** Primary contrast is paired change in G4 (4K BPB minus full BPB) versus ordinary at update 254. Show full, short and G64 changes and inspect both domains for regressions. Report the three individual seed effects and their mean, paired document intervals conditional on seeds, and how many seeds agree. Contrast the mean early effect (32 and 64) with the late effect (128 and 254). A fixed shift in log training tokens predicts a constant gain advantage on a log curve. Test how well fitting this shift on early saves predicts later changes against zero. To quantify speed, interpolate ordinary gain versus log updates only within rising segments that bracket the measured treatment gain. Do not claim wall-clock savings. Treat a gain accompanied by higher full loss as a tradeoff. With only three seeds, do not use document intervals as training uncertainty or infer an asymptote from a parallel shift.

**Commands.** From the clean task revision with `root` the Marin CLI checkout and `prefix` the original East 2A prefix in `launch.PREFIX`, use this loop once. Reno can access the same CoreWeave storage. Output identifiers include the data seed and recipe in the fingerprint. The #182 branch extends the old repeat guard only for the two specified alternatives on the complete D1024 direct grid. Local materialization reproduced all three control IDs and six distinct treatment IDs. Eighteen focused trainer tests passed.

```bash
for seed in 262144 262145 262146; do
  for arm in odds32 global20; do
    flags=(--long-weight 32)
    if [ "$arm" = global20 ]; then flags=(--long-weight 16 --global-attention-lr-multiplier 2); fi
    uv run --project "$root" --no-sync iris --cluster=marin job run --no-wait --enable-extra-resources \
      --target-cluster cw-rno2a --priority batch --tracking-category pre-training \
      --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/182 \
      --description "Paired D1024 long context curve $arm seed $seed" \
      --secret-behavior isolate -e MARIN_PREFIX "$prefix" --job-name "lp182-pc-$arm-$seed" \
      --cpu 4 --memory 14GB --disk 40GB --timeout 14400 --extra cpu -- \
      python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size d1024 --phase 262k \
      --updates 254 --at-update 2 --at-update 4 --at-update 8 --at-update 16 \
      --at-update 32 --at-update 64 --at-update 128 --data-seed "$seed" "${flags[@]}" \
      --wandb-mode offline --from-direct-65k --attention inherit --run
  done
done
```

### Scoring the paired curves

All six training requests were submitted to Reno using [revision 32d34a30](https://github.com/marin-community/marin-logbooks/tree/32d34a30fb6d47fd1a05dbf658497241cb7956b1/logbooks/182-mochi-longppl). This same clean snapshot contains the scorer. For each entry below run one H100 task per source in Reno under the #182 evaluation tag. Each task runs one process per save in ascending order. Include 2, 4, 8 and 16 only for 262144, then 32, 64, 128 and 254 for all seeds. The two panels are `crossbooks262-3158ebe1` (book, b) and `project262-43940ef8` (code, c). Re-score every ordinary save on the same accelerator type as both treatments.

| Seed | Ordinary | 32× odds | 2× global LR |
|---|---|---|---|
| 262144 | fc00ac45 | afb116cb | 2c090804 |
| 262145 | 27719854 | 594b0a2f | dfda5da3 |
| 262146 | 804e7246 | 5d2a08cf | 91523821 |

For `key` equal to `ordinary-SEED`, `odds32-SEED` or `global20-SEED`, the checkpoint run names are `cg169-d1024-262k-x16-254-direct65-inherit-HASH`, `cg169-d1024-262k-x32-254-direct65-inherit-HASH` and `cg169-d1024-262k-x16-254-direct65-inherit-gattn2-HASH`, respectively. Each job is named `lp182-pc-e-KEY-TAG`, using eight CPUs, 170 GB RAM, 128 GB disk, a three-hour cap and the GPU extra with tokenizer parallelism off. From inside each job, apply the following command per update.

```bash
python -m logbooks.169-mochiko-context.measure \
  --corpus "$prefix/experiments/cg169/corpus/$corpus.jsonl.gz" --size d1024 --stage ctx262k \
  --out "$prefix/experiments/lp182/paired/$key-$tag-u$t.jsonl" \
  --checkpoint "$prefix/grug/$run/2026.12.23/checkpoints/step-$((31064+t))" \
  --qk 1.48 --log-scale 16384 .20 1 --sources "$source" --batch-tokens 16384 \
  --token-losses --conditions 4k 64k full
```

### Paired analysis procedure

Run from the research branch after fetching all 96 score files into the score directory and the two #169 65K parent score files into the previous directory. The parent enters the descriptive trajectory only. It is shared by every seed. The first seed contributes the four early checkpoints separately. The primary comparisons use only the common checkpoints and matched data seeds.

```bash
uv run --no-sync python -m logbooks.182-mochi-longppl.seed_curves --scores scratch/lp182/paired/scores --corpus /tmp --previous scratch/scores > scratch/lp182/paired/results.json
```

For each seed take the paired treatment difference at each measured update, then average the three differences. Estimate the early log-token shift as mean treatment gain advantage at 32 and 64 divided by the ordinary change over that doubling. If the ordinary slope is positive, report 2 raised to this shift. Score the fixed-shift prediction by taking the mean absolute error of this constant gain difference at 128 and 254, compared with zero. For observed equivalents only interpolate between adjacent ordinary saves with rising gains, returning no estimate outside that bracket. A positive advantage at the last measurement will therefore have no measured speed estimate. Check each sample’s per-token sums, model, context settings and identity against the frozen source. All 26 offline #182 tests passed.

### D1024 paired results

**Keep 16× sampling and the original global attention learning rate for the full budget.** Both alternatives increased the measured gain over 4K at the end in all three shuffles. Neither improved mean full-context loss there. The clearest opportunity was at half budget. At 128 updates, 32× sampling reduced full-context loss on all three seeds. That edge disappeared at 254. A follow-up could return to 16× after 128 updates and compare against both fixed recipes on new shuffles.

![Three-seed gains and full-context loss with paired differences and early forecasts](curves.png)

#### What the gap measures

One mBPB is 0.001 bits per byte. G4 equals 4K loss minus full loss. G64 uses 64K in place of 4K. A larger gain can come from better full-context predictions, worse short-context predictions, or both. All figures below give books and code equal weight. The shared parent scored 45.695 mBPB on G4 and 595.864 mBPB on full loss.

| Updates | Tokens (M) | G4, 16× | G4, 32× | G4, 2× LR | Full, 16× | Full, 32× | Full, 2× LR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 134 | 48.654 | 48.635 | 48.709 | 594.783 | 595.523 | 594.824 |
| 64 | 268 | 48.756 | 49.262 | 48.754 | 594.524 | 594.683 | 594.658 |
| 128 | 537 | 49.544 | 49.780 | 49.620 | 594.315 | 593.431 | 594.372 |
| 254 | 1,065 | 50.065 | 50.507 | 50.178 | 593.001 | 593.547 | 593.097 |

At 128 updates 32× reduced full loss by 0.884 mBPB (95% interval for the change −1.440 to −0.314, individual changes −0.103, −1.203 and −1.345). At 254 the short-context loss rose by 0.988 and full loss rose by 0.546 relative to 16×. Subtracting those changes gave a positive G4 difference despite worse predictions on average under both views. The higher learning rate showed the same issue on G64. Its 64K loss rose by 0.274 and full loss rose by 0.096.

| Endpoint change vs 16× in mBPB | 32× sampling | 2× global attention LR |
| --- | ---: | ---: |
| G4, primary | +0.442 [+0.013, +0.884] | +0.113 [−0.056, +0.271] |
| G4 on seeds 262144, 262145, 262146 | +0.541, +0.302, +0.483 | +0.199, +0.098, +0.043 |
| G64 | +0.064 [−0.294, +0.426] | +0.178 [+0.025, +0.327] |
| 4K loss | +0.988 [+0.283, +1.659] | +0.209 [+0.074, +0.341] |
| Full loss | +0.546 [−0.212, +1.238] | +0.096 [−0.035, +0.225] |
| Full loss on books | +1.167 [+0.329, +1.967] | +0.165 [−0.036, +0.364] |
| Full loss on code | −0.075 [−1.285, +1.044] | +0.027 [−0.148, +0.197] |

Intervals are paired 95% percentiles over 4,000 document draws conditional on these three shuffles and one parent. The same draws cover both views, all updates and all recipes within a domain. The two domains have independent draws. Only the endpoint G4 contrasts were primary. Treat the midpoint and domain breakdowns as exploratory. Neither endpoint full-loss interval rules out a modest improvement.

#### Can early gains predict later savings?

![Single-shuffle learning curves and token equivalents for each paired recipe](equivalents.png)

| G4 versus 16× | Early advantage | Late advantage | Late minus early, 95% interval | Late MAE using early fit | Late MAE predicting zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32× sampling | +0.244 | +0.339 | +0.095 [−0.360, +0.548] | 0.103 | 0.339 |
| 2× global attention LR | +0.027 | +0.095 | +0.068 [−0.061, +0.199] | 0.068 | 0.095 |

The early fit predicted extra G4 in mBPB better than zero on the two late saves by point estimate. The differences in mean absolute error had intervals of [−0.409, +0.194] and [−0.100, +0.064]. The gain advantages persisted in the point estimates. These data leave both fading and growth plausible. The curves do not identify a plateau.

| Recipe | Early implied ratio | 32 | 64 | 128 | 254 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32× sampling | 5.22× | — | 1.56× | 1.36× | — |
| 2× global attention LR | 1.20× | 1.46× | 0.99× | 1.11× | — |

The 16× baseline gained only 0.102 mBPB from 32 to 64 updates (−0.268 to +0.474) and 0.788 from 64 to 128. Dividing by that small early slope inflated predicted savings. Only 70.3% of document resamples had a positive early slope. At 128, interpolation puts the matching ordinary run at about 175 and 141 updates respectively. A rising adjacent bracket existed for 86.7% and 97.5% of resamples. These extra diagnostics measure how often a ratio can be estimated. A dash means no such point estimate. Both final gains exceeded the measured ordinary range. The ratios measure tokens to match G4 only. They cannot establish wall-clock or full-loss savings.

**Verification and retention.** Six training jobs and 18 scoring jobs on Reno exited successfully. All trainers logged the last update at 31,317 and saved step 31,318. All 96 source files under [paired scores](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Flp182%2Fpaired%2F) (`s3://marin-us-east-02a/marin/experiments/lp182/paired/`) passed the model, corpus and token checks above, covering 22,896 rows. The report includes per-file SHA-256 hashes. Its SHA-256 is `d308b539db028521174231a2b582c2750ccf6bf3ad1ee3cc97a5c0a1b7b54599`. After verification, removed 42 intermediate saves from these six new runs (9,241 objects, 1,716,671,460,899 bytes). A second inventory confirmed unchanged metadata, object counts and byte totals for all six finals. Parents and 16× controls remain untouched. Reproduce both figures from the report above with

```bash
uv run --no-sync python -m logbooks.182-mochi-longppl.curve_figure scratch/lp182/paired/results.json logbooks/182-mochi-longppl/curves.png
```
