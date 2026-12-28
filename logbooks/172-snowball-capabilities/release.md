# Snowball compact release study

[Study notebook](notebook.md) · [Task #172](https://github.com/marin-community/marin-logbooks/issues/172)

## 2026-12-28 A release target for a single compact checkpoint

The 544-question result depended on routing and a high rate of cutoffs. Reopen the study with the [release post's Figure 2](https://marin.community/blog/2026/10/29/post-training-in-the-open/) as the accuracy target. A candidate must match or beat **8.126357078552246** (lower is better) against the same 13 peers. The [published comparison](https://gist.github.com/penfever/b7deea3a2eaec1642a56c0d67ba1e41a/191228e26bc3c2ef1a3c2496a7fd192d10f3c1d8) fixes the peer cells, order and uncertainties. Figure 1 picked a checkpoint within the family. Figure 3 adjusts for compute. Neither answers the comparison with shipped models at observed accuracy.

1. Replay all 14 published mean ranks exactly using the original campaign routine. Then substitute the candidate for Snowball, keeping the draw positions fixed. Use full-precision scores and SEMs adjusted by division by √0.9, 100,000 draws (seed 20260924), clipping to [0, 1], within-task midranks and equal task weights. Report task deltas too. A rank tie meets the numerical target but cannot establish statistical equivalence.
2. Use the [release policy](https://github.com/marin-community/marin/issues/10197) and the [sampling correction](https://github.com/marin-community/marin/issues/10283#issuecomment-6659903935). Match the original deployed defaults (temperature 1, top-p 1) and task overrides. Check effective request logs. Keep the original grader and reasoning parser behavior. Check coverage, exclusions, retries, recovered rewards and length control before scoring. A partial suite can only screen a candidate.
3. Use one deployable checkpoint with the same interface for every task. Start with the earlier ratio checkpoint without routing or task-specific instructions. Compare short samples against the identical release setup before a full evaluation. If needed, continue development on disjoint practice data. Keep release answers and traces out of training. Freeze the checkpoint, tokenizer, chat template and generation configuration before confirmation.
4. Measure reasoning and all generated tokens separately against matched release requests, including unsuccessful attempts, tool turns and cutoffs. Count model output only for the model under test. Retain the threefold thresholds for both totals, report joint successes and per-task regressions, and audit missing or malformed traces. If token coverage is incomplete, leave the cost claim open. Passing the rank calculator alone cannot qualify an artifact. Keep private records outside Git.

Use a clean checkout of [75a5690b](https://github.com/marin-community/marin/tree/75a5690b0ff2e1510d73e576649e3e059f06da9a) except for SWE-bench Verified, which needs [eed79cc7](https://github.com/marin-community/marin/tree/eed79cc7c616e4f77db19ac62270c04435cd2b1b). Select 15 Evalchemy and eight Harbor tasks explicitly. The default suite also runs PIQA, FinanceBench and TriviaQA, which the release omitted from the ranking. Launch τ³ and SWE-bench separately so their context overrides apply. Run the following previews in those two isolated checkouts with the pinned lockfiles. Omit the first three invocations in the SWE-bench checkout and the last invocation in the main checkout.

```bash
unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
uv sync --frozen
export PATH="$PWD/.venv/bin:$PATH" UV_FROZEN=1 PRIORITY=batch
# Offline previews only
export HF_TOKEN=offline-dry-run TOGETHER_API_KEY=offline-dry-run HF_HUB_OFFLINE=1
campaign=experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled
model=open-athena-Snowball-Smartie-RL-2026.10.15.32-step14
preview=(bash "$campaign/launch-campaign.sh" --model "$model" --version ih172-release28)
"${preview[@]}" --suite nonagentic --evalchemy math500 --evalchemy humanevalplus \
  --evalchemy mbppplus --evalchemy olympiadbench --evalchemy gsm8k-0shot \
  --evalchemy winogrande --evalchemy boolq --evalchemy truthfulqa --evalchemy aime24 \
  --evalchemy mmlu-pro --evalchemy gpqa-diamond --evalchemy cruxeval --evalchemy ifbench \
  --evalchemy mrcr --evalchemy nupa
"${preview[@]}" --suite agentic --harbor ot-tblite-recovery --harbor tb2-recovery \
  --harbor ds-1000-local --harbor bfclparity-pi --harbor bixbench-pi --harbor sotopia-hard
"${preview[@]}" --suite agentic --harbor tau3-pi
# In the SWE-bench checkout only
"${preview[@]}" --suite agentic --harbor swebench-verified
```
