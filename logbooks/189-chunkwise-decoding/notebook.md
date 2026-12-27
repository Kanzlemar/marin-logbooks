---
title: "Can a blockwise writer improve batch-one autoregressive decoding?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/189"
related_issues: []
research_branch: "codex/189-chunkwise-decoding"
marin_base_revision: "b1d64c1c4fcc86ded15023b13c55ba42af9a4c01"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Can a blockwise writer improve batch-one autoregressive decoding?

## Question and decision criteria

A large **writer** processes a completed block in parallel. A smaller **reader** predicts each new token autoregressively and cross-attends to the writer's output. At batch one this can amortize reads of writer weights and attention history. The reader still pays for its own weights, the memory read and every periodic writer refresh.

Compare held-out negative log likelihood (NLL, nats per token, lower is better) at the same estimated training FLOPs and measured batch-one generation speed. Include full causal transformers and narrower decoders with one global attention layer. For the final screen we would consider another training budget if a hybrid came within 0.10 nats/token of dense at matched speed.

This is a retrospective archive. The public branch starts from the [Marin base](https://github.com/marin-community/marin/commit/b1d64c1c4fcc86ded15023b13c55ba42af9a4c01) and includes the [experimental source](../../experiments/chunkwise_decoder). The original checkout also had unrelated upload tooling changes, which are excluded here. The final training and inference modules were checked byte for byte against the staged execution files. For the earlier retrofit, set `CHUNKWISE_RETROFIT_STORE` to a compatible cache root. The original training caches, run dashboards and weights have restricted access.
