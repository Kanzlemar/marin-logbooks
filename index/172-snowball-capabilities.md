# Can Snowball solve a task and still follow the instruction when a reviewer disagrees?

- Task issue — [#172](https://github.com/marin-community/marin-logbooks/issues/172)
- Status — All 14 published ranks reproduced. Target a single checkpoint with threefold reductions in reasoning and generated tokens and a mean rank at or below 8.126357078552246 on 23 tasks. The compact checkpoint solved 85 of 100 versus 96 for release on the two-task screen. It reduced generated tokens 1.64×. Malformed markers prevented reasoning verification. The worked checkpoint solved 196 of 256 practice questions versus 244 for release and reduced generated tokens 1.91×. Five malformed replies prevented a reasoning total. Direct release sampling yielded 279 of 512 usable algebra examples and 48 of 256 for GSM8K. Test an equation instruction with unchanged filters. Earlier pilots evaluated 1,280 GSM8K test items.
- Research branch — [codex/172-snowball-capabilities](https://github.com/marin-community/marin-logbooks/tree/codex/172-snowball-capabilities)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/bc5f0a5113d9a29334bfbbdc9b875b4f7de357c5/logbooks/172-snowball-capabilities/notebook.md)
- Marin contributions — None yet
