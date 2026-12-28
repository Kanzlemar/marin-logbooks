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
