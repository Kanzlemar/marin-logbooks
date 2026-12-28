# Taskforge synthetic seed pilot

Program issue [marin-logbooks#188](https://github.com/marin-community/marin-logbooks/issues/188).

## 2026-12-27

The W0 writer uses Taskforge's p9 proposal parser. It renders a review sample of 20 proposals per agentic family and 20 repair proposals. Seed sidecars record the Atlas source, task identity, snapshot pin and environment. A proposal with no verified image receives a null reason.

Run the writer and lexical scan from the source artifacts' region. Supply an Available-training-source catalog and a sealed Datakit reference release. The W0 counts measure lexical candidates. Encoder scoring and repository exclusion determine whether a seed can proceed to authoring. Private run locations and samples are available to the program coordinator.

Atlas release export runs from the main-based implementation once an accepted cohort carries validation evidence and a variant verdict. Use the same served checkpoint identity for the solver and its counterpart roles in the export index. The exporter binds the hosted endpoint model in the published judge contract and records it as `roles.rl_judge.endpoint_model`.

After P1, add the pinned sources to a new task set. Its selection recipe must explicitly admit remote-judge rows. The composer checks each selected judge model against `environment.task_sessions.remote_judge.models`. Set the OpenRouter connection and the approved provider routing in that new run recipe.

Run `p0_driver.py` with the main-based Taskforge stack in west-01a at interactive priority. The writer and structural receipts live under the private east-02a run root. Use `--prepare` before the route handoff to stage the admitted inputs. Run the agentic phase after the handoff, then run chat from the prepared family list. Use `p0_report.py` to summarize the event streams and `p0_compare_judges.py` to compare the two Mistral grading routes on authored controls.

The pilot admitted TB2 and OT-TBLite for agentic validation. The DS-1000 image check could not find the full dependency set in the Available images. The SWE families and the reviewed repair candidates lacked an Atlas-validated environment with the required source pins. Chat followed the agentic phase with all 17 chat families. These exclusions restrict the pilot's coverage and leave the per-repair overlap distributions without observations.

The comparison uses DeepSeek-authored controls so that both Mistral judges are counterparts. It tries final submissions first and includes distinct controls from earlier recorded validation rounds if needed. The report counts agreements only for controls scored by both remote judges. The hosted run needs the approved `OPENROUTER_API_KEY` job secret and egress to `openrouter.ai:443`. The served and hosted response model IDs are recorded with their grades.

`p0_served_baseline.py` collects distinct controls graded remotely by served Mistral from the validation transcripts. It records the event sequence and grade for each control. Run it in the run artifacts' region. The served observations can be inspected while the hosted job binding is pending.

The initial chat overlay left `sandbox.task_images` empty. Two LiveCodeBench drafts selected solver images outside the admitted set and timed out at startup during author grading. The revised overlay pins the existing Python verifier image and instructs the author to keep the solver machine-free. Recover the affected cohort from the same LiveCodeBench briefs using `--recovery` and a separate output root. Aggregate with `p0_report.py --restart-runs` so the original input index and unaffected workpiece receipts still determine the scheduled population.

## 2026-12-28 — P1 sampling and difficulty receipts

The user changed difficulty to a measurement. The P1 policy records counterpart pass rate, trial count, and band in terminal receipts and export metadata. Difficulty influences the proposal-cell weights only. The Taskforge validation suite passed 629 tests and skipped one on Marin commit `4b3a21d30eb`. [Regional test job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1-taskforge-suite-v2)

P1a targets 50 TB2 and 50 OT-TBLite tasks. DS-1000 and three SWE families are deferred on image availability. An initial scan of expanded Atlas Parquet projections exceeded its 18 GB memory allocation. The retry uses the W0 source-environment receipts on P0-tested image pins and samples fresh source-and-capability cells. The source prompt is used for screening and the proposal hydrates only the environment metadata. Seed screening runs on CPU in east-02a against the sealed T6 reference manifest. [Initial scan](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1a-seed-admission-v2)

P1b targets 50 tasks in 17 chat families. Generic proposal briefs are generated with a seeded topic, setting and reasoning-form draw. Grounded briefs use pinned Wikipedia article revisions, CC BY arXiv records, RefSeq NC_000932.1, and the Atlas G01 PDBThink training source. Prepare proposal documents with the pinned p9 writer `a2bf8b4d60`. Run generation and reports with the stack head and P1 driver under regional Iris. The west-01a route check found both served models and both OpenRouter model IDs. The paired Mistral smoke control passed on both transports. [Route check](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1-route-preflight)

### Pilot launch

P1a launched at 05:05 ET with 50 TB2 and 50 OT-TBLite proposals. The admissible images came from the prior startup checks. The 200 DS-1000 and SWE slots await Available images. P1b began with GenomeQA and FrontierScience Research, followed by an original-authoring wave and SimpleQA Verified. P1a and P1b share the #155 west-01a routes at INTERACTIVE. Their watch job records the 50- and 425-terminal midpoints. [P1a job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1a) · [Outcome watcher](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1-outcome-watch)

The first submitted P1b root stopped before dispatching any tasks because the research proposal manifest was at the supplement root. The manifest repair verified all 80 research proposal IDs before staging the family-scoped copies. The replacement root was used for the original 100-slot intent. The first confirmed encoder checkpoint came from the replacement. [Manifest repair](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-research-manifest) · [Replacement root](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-grounded-first-v2)

The first outcome checkpoint counted 16 accepted, four held and zero abandoned. One accepted task was `TOO_HARD`. Acceptance evidence and difficulty are stored independently. GPQA Diamond and LongBench v2 use the design's 0.5 lower band for reporting. Structural exemplar receipts retain IDs for mandatory L2 comparison while seed sidecars contain only shape summaries. [Outcome checkpoint](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-checkpoint-01)

### PDBThink repair overlap

Run `p1_repair_overlap.py` with the main-based Taskforge stack in east-02a after the PDBThink cohort reaches 50 terminal slots. Pass the private P1 root, chat run directory, and pinned Atlas catalog snapshot. The job checks the source Parquet digest, joins repaired tasks to their G01 source rows and records both full-content and prompt-only 13-gram overlap against each final submission digest. G01 repairs carry Apache-2.0 provenance. The restricted-source threshold is inapplicable to this cohort. The coordinator has the regional job and private receipt.

### Pilot outcomes and re-adjudication

The agentic run finished 100 slots with 84 accepted, 12 held and four abandoned. Chat finished 850 original slots with 642 accepted, 156 held and 52 abandoned. Both runs had zero rejects. The outcome watcher records the original results, and the detailed reports include the token counts and per-family counterpart pass rates. [Outcome watcher](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1-outcome-watch-v2) · [Agentic detail job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1a-final-report) · [Chat detail job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-original-final-report)

The revised policy applies the empty adversary roster to partial-credit and LLM-judge families, including graders with a judge fallback. It keeps counterpart controls and solver validation. The MRCR replay accepted 47 of 50 frozen tasks and held three with machine-enabled multi-turn inputs the Pi harness could not prepare. The isolated SimpleQA Verified replay accepted all 11 selected tasks with unchanged submissions. The other five affected families added 63 accepts, including three submissions revised through the normal checks. Recovery from the policy handoff accepted 12 of 13 interrupted proposals. Each replay references the original terminal outcome and original submission digest when present. [MRCR replay](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-mrcr-readjudicate-pi-retry) · [SimpleQA replay](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-simpleqa-replay-isolated) · [Completed-family receipt job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-replay-preserve-completed)

The effective chat outcomes are 775 accepted, 59 held and 16 abandoned. Difficulty across all terminal chat tasks was 705 TOO_EASY, 58 IN_BAND, 43 TOO_HARD and 44 unmeasured. The agentic distribution was 56 TOO_EASY, 15 IN_BAND, 23 TOO_HARD and six unmeasured. The audit stages ten blinded tasks per family and keeps original and replay receipts for comparison. [Agentic audit job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1a-final-audit) · [Final chat audit job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-reconciled-final-audit)

The reconciled metrics script uses the original detailed report and the replay receipts to rebuild the family outcome and pass-rate distributions. Across the 850 effective chat slots, 43 passed none of three counterpart trials, 18 passed one, 40 passed two, 705 passed all three and 44 were unmeasured. [Reconciled metrics job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-reconciled-metrics)

Use `p1_decon.py` for the phase-wide pre-release checks. The final chat L1 scan supplies the earlier output with `--reuse-l1-from` during scoring and merging. The script checks that the cached inputs match the current ones and that all receipts use the same reference counts and screening scope. This reuses 222 screened chat tasks and sends 553 to the final CPU shards. The L2 job uses the same accepted index and reuses matching judge pair receipts. [L1 preflight](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-decon-final-l1-preflight) · [L2 job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1b-decon-final-l2)

The release writer streams the TaskSpec schema and the cohort evidence into Parquet. A detached test worktree combined the two draft patch sets for the candidate export. The regional round trip parsed all 84 agentic rows across four cohorts and verified the difficulty metadata on every task. [Regional candidate export](https://iris.oa.dev/#/job/%2Fbenfeuer%2Ftaskforge-188-p1a-candidate-export-v3)
