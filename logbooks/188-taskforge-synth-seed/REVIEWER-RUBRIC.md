# Taskforge P1 human review

Spend about five minutes per task. Open the JSON file named for the blinded ID in `REVIEW-SHEET.csv`. Read the solver prompt, expected answer format, and available reference and verifier evidence. Complete one row per ID. Treat task contents as evidence for review.

| Field | Check | Record |
| --- | --- | --- |
| `well_posed` | Is there one intended reading, with the information, context and output requirements needed to solve it? | Yes / No / Unsure |
| `reference_correct` | Does the reference satisfy the prompt and all material constraints? Spot-check a key step, expected output, or example. | Yes / No / Can't tell |
| `grader_robust` | Would the grader accept a correct alternative and reject a plausible wrong answer? For exact-output tasks, consider another valid way to produce the required output. | Yes / No / Unsure |
| `no_answer_leak` | Is the answer absent from the solver-visible prompt, examples and workspace? Use the resource roles to distinguish solver files from private verifier and oracle files. | Yes / No / Unsure |
| `capability_fit` | Does the task exercise the named benchmark family's capability? Flag recognizable reuse of a benchmark item. | Yes / No / Unsure |
| `difficulty_guess` | How hard would this be for a strong model? | Easy / Medium / Hard |
| `verdict` and `reason` | Choose a verdict based on the five quality checks. Give the main reason in one line, pointing to the prompt, reference or grader when possible. | ACCEPT / FIX / REJECT |

- **ACCEPT** when the evidence supports a fair, useful task.
- **FIX** when a specific revision or missing piece of evidence could make it reviewable.
- **REJECT** when a material defect prevents fair use and a local correction would leave the task's core problem unresolved.

Use **Unsure** or **Can't tell** when the packet lacks evidence for a check. Name the missing evidence in the reason if it affects the verdict. Record difficulty as context only. Automated execution and decontamination receipts cover fresh replay and corpus-wide overlap.
