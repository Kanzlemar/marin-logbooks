# P1 family spot check

The December 28 review covered 247 blinded P1 tasks and their generator, verifier and oracle evidence. Fourteen of the 19 families had systematic defects. Their original generation accepts are repair-pending under DIRECTIVE-1432. The P1 pilot stays open until repair and verification are complete.

| Family | Observed defect |
| --- | --- |
| ARC-AGI-2 | Noise grids used 288 combinations of orientation, colour offset, border masking and 2× upscaling. |
| SimpleQA Verified | All 20 sampled prompts asked for museum establishment years. Five accepted conflicting years. Some selected references disagreed with the evidence. |
| FACTS Grounding v2 | Three of 14 sampled regex graders awarded full credit for copying the source. Ten prompts used lighthouse documents. |
| LongBench v2 | All sampled documents covered Italian heritage sites and ran 1,000–2,500 words. Six of nine keys were the longest option. |
| GenomeQA | All 10 tasks asked for a GC count, with the smallest option as the key. |
| PDBThink | All 10 repaired tasks measured one G01 distance. Tolerance and decimal formatting varied. |
| MRCR | Wrong-needle replies scored 0.79–0.96 and a blind template scored about 0.84 under similarity grading. Contexts ran 2,000–5,000 tokens. |
| MultiChallenge | Sixteen of 20 prompts followed a one-turn retention pattern. Later turns sometimes restated the rule, labels appeared in prompts, and five judge rubrics were blank. |
| IMO AnswerBench | Seven of 10 references were alternate-form controls, and three violated the answer format. The sample included answer leakage and reused seed phrasing. |
| IMO ProofBench | The sample included textbook restatements, near-duplicates, and keyword-based proof checks. |
| Physics Verified | Nine of 17 script graders awarded some credit to number spray. Some selected references were control replies or disagreed with the rubric. |
| FrontierScience Research | All 23 samples used one abstract-interpretation template in astrophysics. Some prompts listed rubric items. |
| GPQA Diamond | The correct option was longest in nine of 10 samples. Six keys were A, and all contexts were condensed matter. |
| SuperGPQA-2500 | All 10 samples used astrophysics instrumentation. The sample included trivial arithmetic and options that quoted the evidence. |

The other five families need in-place fixes. LiveCodeBench had one wrong answer path and two leaking hints. Three OT-TBLite prompts gave away the answer. TB2 had a digest-only grader without an oracle and a solver-visible environment seed. IFBench included ordering puzzles and supplied response lines. FrontierScience Olympiad had formula-substitution items, malformed reference formats, and two review entries without grader files.

The repair plan uses shared category quotas, seed selection aligned to each benchmark, canonical worked responses that meet the answer format, general grader regression cases, balanced multiple-choice options with randomized key placement, and longer contexts. Proofs use rubric judging. The generator and export check solver-visible evaluation cues, with a judge check for paraphrases. FACTS Grounding and LongBench use document-only grounding instructions. Other synthesis tasks permit parametric knowledge. Regression cases assess grader behavior and difficulty remains a recorded signal. ARC follows its separate Atlas evidence review.
