# Can Snowball solve a task and still follow the instruction when a reviewer disagrees?

- Task issue — [#172](https://github.com/marin-community/marin-logbooks/issues/172)
- Status — All 14 published ranks reproduced. Target a single checkpoint with threefold reductions in reasoning and generated tokens and a mean rank at or below 8.126357078552246 on 23 tasks. The compact checkpoint solved 85 of 100 versus 96 for release on the two-task screen. It reduced generated tokens 1.64×. Malformed markers prevented reasoning verification. The worked-solution trial finished 32 updates on 1,024 examples. All 79 export shards passed structural checks. The release solved 244 of 256 held-out practice questions using 122,102 generated tokens including 92,114 reasoning tokens. The worked checkpoint is queued for comparison. Earlier pilots evaluated 1,280 GSM8K test items.
- Research branch — [codex/172-snowball-capabilities](https://github.com/marin-community/marin-logbooks/tree/codex/172-snowball-capabilities)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/6f0a4a0ea2eb557eb654dc8d3d2f379f159ceef2/logbooks/172-snowball-capabilities/notebook.md)
- Marin contributions — None yet
