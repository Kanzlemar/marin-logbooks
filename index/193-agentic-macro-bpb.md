# Does decisive-token loss on agent traces predict agentic eval scores?

- Task issue — [marin-logbooks#193](https://github.com/marin-community/marin-logbooks/issues/193)
- Status — Completed (qualified positive for contrastive action choice; definitive negative for decisive-token BPB and fail-minus-success gap): across 12 full-23 December-policy Snowball and Mochi checkpoints, 6-domain action-choice accuracy reaches Spearman +0.902 [0.565, 1.000] on Agent-6 (p = 0.996 vs whole-trace BPB +0.510), while whole-trace and decisive-token BPB invert within both families (-0.600 Snowball, -0.929 Mochi). Not yet promoted to Marin core due to low item-bootstrap SNR (1.15–1.42) on 1,174 questions.
- Research branch — [`codex/193-agentic-macro-bpb`](https://github.com/marin-community/marin-logbooks/tree/codex/193-agentic-macro-bpb)
- Notebook at commit — [`b07648e14a`](https://github.com/marin-community/marin-logbooks/blob/b07648e14adba5c8b7bcadd07dc1976bdf5d4318/logbooks/193-agentic-macro-bpb/notebook.md)
- Marin contributions — none from v1 (follow-up choice-only v2 design recorded in notebook)
