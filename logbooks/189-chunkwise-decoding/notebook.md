---
title: "Can a blockwise writer improve batch-one autoregressive decoding?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/189"
related_issues: []
research_branch: "codex/189-chunkwise-decoding"
marin_base_revision: "b1d64c1c4fcc86ded15023b13c55ba42af9a4c01"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: completed
---

# Can a blockwise writer improve batch-one autoregressive decoding?

**Decision.** Stop scaling this design. On one H100, the best hybrid (no feedback) generated 808 tokens/s at 4.106 nats/token. A decoder the same size as the reader, with a global final layer and no writer, generated 911 tokens/s at 3.805 and used 64% less optimizer time. Even when we matched speeds by interpolation, the smallest gap was 0.267. [Recompute the comparison](#reproduce-the-comparison) from the published measurements.

## Question and decision criteria

A large **writer** processes a completed block in parallel. A smaller **reader** predicts each new token autoregressively and cross-attends to the writer's output. At batch one this can amortize reads of writer weights and attention history. The reader still pays for its own weights, the memory read and every periodic writer refresh.

Compare held-out negative log likelihood (NLL, nats per token, lower is better) at the same estimated training FLOPs and measured batch-one generation speed. Include full causal transformers and narrower decoders with one global attention layer. For the final screen we would consider another training budget if a hybrid came within 0.10 nats/token of dense at matched speed.

This is a retrospective archive. The public branch starts from the [Marin base](https://github.com/marin-community/marin/commit/b1d64c1c4fcc86ded15023b13c55ba42af9a4c01) and includes the [experimental source](../../experiments/chunkwise_decoder). The original checkout also had unrelated upload tooling changes, which are excluded here. The final training and inference modules were checked byte for byte against the staged execution files. For the earlier retrofit, set `CHUNKWISE_RETROFIT_STORE` to a compatible cache root. The original training caches, run dashboards and weights have restricted access.

## What led to the final screen

The following December 2026 trials motivated the final comparison. They use different training data, sizes or evaluation protocols. Only the December 27 screen shares all four dense controls and the same timing replay. The [archived source revision](https://github.com/marin-community/marin-logbooks/tree/46646b03798096cc566bf8c27d76bc21f4d2fc0c/experiments/chunkwise_decoder) captures the final code and the retained earlier variants. Earlier numbers are summaries of the original experiments. The source commit was assembled after those runs.

### December 1–2 · Can pretrained weights carry the reader?

The [retrofit](../../experiments/chunkwise_decoder/retrofit.py) froze [Marin 8B](https://huggingface.co/marin-community/marin-8b-base) and trained a Delphi 998M reader with access to the latest 128 writer states every 64 tokens. After 1,000,007,680 scored targets, its held-out NLL had fallen from 3.6786 at 29.36M targets to 2.9319. On the same 114,688 held-out Harrier targets, standalone Delphi scored 3.1163 and dense Marin scored 2.0304. The retrofit delivered 70.2 tokens/s against Marin’s 20.6 in a separate eager batch-one test on one H100 with a 512-token prompt and 256 generated tokens. That speed gain came with a substantial quality gap. Disabling the memory read raised the reader's NLL to 3.7579. The reader used the memory but still failed all 16 exact-code retrieval prompts. A small [paired optimizer trial](../../experiments/chunkwise_decoder/optimizer_pilot.py) at 29.36M targets gave 3.6722 with AdamH and 3.6788 with AdamW. Neither retrieved a code.

We next trained the top two writer layers and the reader's cross-attention. One data slice supplied only 6,801 of the required 8,192 windows, so we discarded the failed launch and staged a disjoint, validated pool before retrying. After 29.36M additional targets, a causal [writer](../../experiments/chunkwise_decoder/memory_writer.py) scored 2.8896 and the blockwise variant scored 2.9246. Allowing bidirectional attention within completed blocks changed the pretrained attention pattern. Its initial deficit of 0.0989 narrowed to 0.0351.

We then let the trunk predict the boundary token and tested whether the reader should keep its local cache across 256-token intervals. Both arms resumed the same checkpoint and trained on 25.17M more targets. Keeping the cache reduced later-block NLL from 2.9252 to 2.8894. For the first eight positions of those blocks it fell from 2.9897 to 2.7457. We kept a rolling reader for the scratch comparison. The writer and reader could now learn their interface together.

### December 10 · How often should the writer refresh?

We trained causal writers from scratch on shuffled Hero tokens and scored the mean of per-domain [Paloma](https://arxiv.org/abs/2312.10523) losses. The reader retained 256 local tokens and could read the latest 128 writer states. At 2 × 10¹⁷ training FLOPs, we crossed refresh intervals of 16, 64 and 256 with reader widths of 256 and 384 at writer width 512. The two lowest gaps at matched speed came from the wider reader, at intervals 256 and 64. The first timing attempt failed during cuDNN attention planning. We timed all models again with the same allowed attention backends.

We carried both intervals through four compute budgets and varied writer width at each. Entries below give the best measured hybrid at each budget by excess NLL over interpolated dense controls.

| Training FLOPs | Writer width | Interval | Excess NLL |
| ---: | ---: | ---: | ---: |
| 5 × 10¹⁶ | 384 | 256 | +0.5155 |
| 2 × 10¹⁷ | 384 | 256 | +0.3469 |
| 8 × 10¹⁷ | 512 | 64 | +0.2977 |
| 3.2 × 10¹⁸ | 768 | 256 | +0.3046 |

The gap stopped shrinking at the largest tested budget. At that budget, repeating the selected hybrid and the nearest measured dense control with seed 71 yielded a direct gap of 0.3307, compared with 0.3229 at seed 43. These direct comparisons use two actual models at different speeds. The seed-71 pair had no separate timing replay.

A useful control emerged when we removed the writer entirely. At 2 × 10¹⁷ FLOPs, making one attention head global in layer 4 of the four-layer rolling reader improved NLL from 3.9248 to 3.8066. Placing it in layer 2 gave 3.9260. A decoder with all heads global in its final layer and shorter preceding windows scored 3.8054. We retained that simpler, fast control.

### December 27 · Can better memory close the gap?

The [Memor paper](https://facebookresearch.github.io/memor/assets/memor_paper.pdf) suggested revisiting what gets stored and what the reader can access. Our [implementation](../../experiments/chunkwise_decoder/belay_model.py) processes each completed 256-token block bidirectionally inside each document. Every writer layer can attend to earlier blocks in the same document. No reader query can see an unfinished writer block. The four-layer writer has width 512. The four-layer reader has width 384, a rolling window of 256 and one rotary cross-attention read in the last layer.

- **Feedback** projects the final representation of each completed block into keys and values for each writer layer. Without it, each layer retains its ordinary history.
- **Archive** gives the reader every completed same-document row. Otherwise the reader gets the most recent block. Writer history stays available in both cases.
- **Blending** learns one sigmoid gate per head to mix the newest writer block's keys and values with the corresponding final-layer reader keys and values. Older writer rows stay unchanged.

The recent reference disables all three changes. It exposes 256 rows, twice as many as the earlier causal sweep. The full model enables all three. Each remaining variant removes one change from the full model. This design measures conditional effects, with too few combinations to identify every interaction. It retains projected key/value caches per writer layer and omits readout forcing. It does not reproduce the paper's storage costs.

## Final measurements

Each model trained from scratch with seed 43 on four H100s to 2 × 10¹⁷ estimated FLOPs. The [trainer](../../experiments/chunkwise_decoder/belay_train.py) uses 32 sequences of 4,096 tokens per update, bfloat16 autocast and AdamW with peak learning rate 0.001, betas 0.9 and 0.95, weight decay 0.1 and gradient clipping at 1. The schedule warms up over 5% of updates and decays to about 10% of peak over the final 20%. The [estimator](../../experiments/chunkwise_decoder/belay_model.py#L662) counts three times the forward matrix work assuming unbroken documents and ideal attention masks. At equal nominal compute, narrow d512 saw 2.125B scored training targets versus 0.889B for the best hybrid. The result includes the cost of processing fewer tokens and cannot isolate capacity from sample efficiency. Optimizer H100-hours equal four times elapsed training hours and exclude evaluation, queueing and prefill.

The [measurements](measurements.json) include execution names, step counts, scored targets, input checksums and timing trials. We scored 1,886 held-out rows across 16 domains, with 128 per domain except PTB (23) and WikiText-103 (71). Each domain contributes equally. For first-eight NLL we select offsets 0–7 modulo 256 and exclude the unscored initial position. The dense training logs used 64-token intervals. We [replayed dense checkpoints](replay.py) at the hybrid offsets and checked each domain's overall loss against its training endpoint within 0.001 nats/token.

The [batch-one benchmark](../../experiments/chunkwise_decoder/belay_cached_frontier.py) used PyTorch 2.11.0+cu128 on one H100 80 GB. We rotated checkpoint order, excluded one warmup and took the median of three timed runs. Each run greedily generated 512 tokens with EOS suppressed after a synthetic 4,096-token single-document prompt. Timing includes refreshes and excludes prefill. Each decoder layer in the narrow control uses a 64-token window except the fully global last layer. Recipe width names a size configuration. The table gives actual decoder widths.

| Dense control | Decoder width × layers | Tokens/s | NLL | First eight | H100-hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full d512 | 512 × 6 | 615.88 | 3.92461 | 3.98560 | 0.459 |
| Full d384 | 384 × 5 | 733.40 | 3.86331 | 3.93144 | 0.612 |
| Narrow d512 | 384 × 4 | 911.47 | 3.80542 | 3.87158 | 0.913 |
| Narrow d384 | 256 × 3 | 1195.08 | 3.93991 | 4.01372 | 1.471 |

All hybrids fell between full d384 and narrow d512. For each hybrid speed we interpolated NLL linearly between these two measured controls. The gap is hybrid NLL minus that estimate. The same calculation applies to first-eight NLL.

| Hybrid | Tokens/s | NLL | Dense estimate | Gap | First eight | First-eight gap | H100-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No feedback | 808.16 | 4.10589 | 3.83901 | +0.26689 | 4.19918 | +0.29288 | 2.509 |
| Full | 806.49 | 4.11884 | 3.83955 | +0.27928 | 4.21867 | +0.31180 | 2.994 |
| No archive | 812.19 | 4.11744 | 3.83770 | +0.27974 | 4.21620 | +0.31125 | 3.055 |
| Recent | 813.44 | 4.13496 | 3.83729 | +0.29766 | 4.19937 | +0.29484 | 2.421 |
| No blending | 807.63 | 4.16662 | 3.83918 | +0.32744 | 4.23471 | +0.32823 | 2.743 |

Blending reduced overall loss by 0.0478 with feedback and archive enabled, at identical training length. Removing feedback improved loss by 0.0129. Removing archive access changed it by only 0.0014. The last two comparisons also change the number of training tokens. We have one seed for each variant.

**How much do boundaries explain?** Of 4,095 scored positions, 127 fall in the first eight and 3,968 fall outside them. Subtracting the weighted first-eight contribution gives a gap of 0.26605 on those remaining positions for the best hybrid. Even if it exactly matched dense in the first eight positions, its overall gap would still be about 0.258.

## Final decision

Stop scaling this configuration. The narrow d512 control is directly measured to be 12.8% faster than the lowest-loss hybrid and scores 0.30047 nats/token lower. It uses fewer optimizer hours than every hybrid. This conclusion holds independently of the interpolation. No implementation was selected for a Marin PR.

The final screen covers 11M–43M parameters on one GPU type at one context length. The earlier larger trials used different memory rules. A different cache representation, optimized kernels or a larger writer could change throughput. This screen cannot establish a crossover on consumer hardware or rule out other hierarchical architectures.

## Reproduce the comparison

From the repository root, run the following with Python 3.12. The [analysis](compare.py) uses the standard library and the archived aggregate measurements. It rejects speeds outside the measured range.

```bash
uv run --no-project logbooks/189-chunkwise-decoding/compare.py
```

For a fresh run, install the Marin GPU environment with PyTorch, Levanter and Rigging. Supply a compatible 16,384-token Hero vocabulary with EOS 1. The [staging script](../../experiments/chunkwise_decoder/belay_data.py) writes a manifest and 4,096-token uint16 arrays from TreeCache inputs. Use the same shuffled training prefix and identical holdout for every model. The original runs staged 786,432 rows for d512 and 1,835,008 for d384. Stage up to **256** rows per validation domain for the recorded hashes, then evaluate up to **128** from each. Compare the input hashes in `measurements.json` before interpreting a rerun as an exact repeat. Replacing the restricted data changes the experiment.

Set `DATA512` and `DATA384` to the staged directories and `OUT` to a fresh writable directory, using absolute paths. Each training invocation uses four H100s. The training command includes checkpointing so the benchmark can read the recipe and optimizer checkpoint. Run the timing and replay commands on one H100.

```bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/checkpoints" "$OUT/metrics"
train_group() {
    local width="$1" data="$2"
    shift 2
    python -m torch.distributed.run --standalone --nproc-per-node=4 \
        -m experiments.chunkwise_decoder.belay_train \
        --data "$data" --output "$OUT/metrics" --eos 1 --width "$width" \
        --variants "$@" --seed 43 --microbatch 2 --accumulation 4 \
        --eval-rows 128 --eval-fraction 0.5 --flops 2e17 \
        --checkpoint-uri "$OUT/checkpoints"
}
train_group 512 "$DATA512" dense dense-narrow-global-last
train_group 384 "$DATA384" dense dense-narrow-global-last
train_group 512 "$DATA512" memor-recent memor-no-feedback
train_group 512 "$DATA512" memor-full memor-no-blend
train_group 512 "$DATA512" memor-no-archive
files=()
for name in dense-d512 dense-narrow-global-last-d512 dense-d384 dense-narrow-global-last-d384 \
            memor-recent-d512 memor-no-feedback-d512 memor-full-d512 memor-no-blend-d512 memor-no-archive-d512
do
    files+=("$OUT/checkpoints/$name-s43.checkpoint.pt")
done
python -m experiments.chunkwise_decoder.belay_cached_frontier "${files[@]}"
python logbooks/189-chunkwise-decoding/replay.py "$DATA512" "${files[@]:0:4}"
```

The archived tests cover packed-document isolation, causality, rolling caches and agreement between cached and training logits. Run `python -m pytest experiments/chunkwise_decoder` in a compatible environment.
