# Teach long-context ordinal binding with synthetic RL on #162 documents

- Task issue — [#195](https://github.com/marin-community/marin-logbooks/issues/195)
- Status — Active; Step 1 Snowball v0.1/v0.2 December MRCR per-ordinal analysis complete (v0.1 0.2135, v0.2 0.2842); Step 2 `2026.12.28-v2` built & verified (8,000 train + 600 doc-disjoint eval, 0/8,600 grader/integrity failures); Step 2b 4-teacher solvability audit cleared (Mistral 5 Flash 96.8%, DeepSeek V4.1 Flash 95.5%, Muse Spark Open 93.0%, Inkling 2 Small 92.1%; 98.25% strong-teacher union); handed off to `atlasmgr` for Atlas RL source ingestion before Karan Sagar picks up RL
- Research branch — [codex/195-lc-ordinality](https://github.com/marin-community/marin-logbooks/tree/codex/195-lc-ordinality)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/61a05b5a880/logbooks/195-lc-ordinality/notebook.md)
- Dataset artifact (`2026.12.28-v2`, OpenMDW 1.1) — `s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v2/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Flc-ordinality%2F2026.12.28-v2%2F))
- Marin contributions — Pending Atlas ingestion confirmation (`atlasmgr`)
