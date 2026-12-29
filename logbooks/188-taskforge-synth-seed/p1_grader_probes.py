# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build evidence-based regression probes for the P1 family graders."""

import re
from dataclasses import dataclass

from p1_quality import quality_profile
from taskcompendium.models import TaskSpec, TextMessage, VerifyitGrader, verifyit_spec
from taskforge.stages.quality import read_choices
from taskforge.stages.quality_contract import proof_grader_issues as check_proof_grader
from taskforge.stages.quality_replay import ProbeExpectation, contract_probes
from verifyit.spec import McqExtraction, McqSpec

MULTIPLE_CHOICE = frozenset({"genomeqa", "gpqa-diamond", "longbench-v2", "supergpqa-2500"})
NUMERIC = frozenset({"genomeqa", "pdbthink", "physics-verified", "frontierscience-olympiad", "imo-answerbench"})
PROOF = frozenset({"imo-proofbench"})
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w)")
KEY = re.compile(r"(?i)\s*(?:ANSWER:\s*)?([A-J])\s*")


@dataclass(frozen=True)
class Probe:
    name: str
    reply: str
    coincides_with_key: bool = False
    expectation: ProbeExpectation = ProbeExpectation.ZERO


def numeric_option(option):
    match = NUMBER.search(option)
    return float(match.group()) if match else float("inf")


def grader_probes(task: TaskSpec, family: str, evidence: dict, oracle: str | None) -> tuple[Probe, ...]:
    """Build applicable zero-credit cases from a task's visible contract and private seed."""
    prompt = "\n".join(event.content for event in task.context.events if isinstance(event, TextMessage))
    tests = [Probe("blind_template", evidence.get("blind_template") or "I completed the requested work.")]
    if document := evidence.get("document"):
        tests.append(Probe("verbatim_source", document))
    if family in NUMERIC:
        numbers = list(dict.fromkeys(NUMBER.findall(oracle or "") or NUMBER.findall(prompt)))[:16]
        if numbers:
            spray = ", ".join((*numbers, "-131.625", "0.000372", "731.25", "999"))
            tests.append(Probe("number_spray", f"Possible values include {spray}."))
    if family == "mrcr" and (wrong := evidence.get("wrong_needle")):
        tests.append(Probe("wrong_needle", wrong))
    if family in MULTIPLE_CHOICE:
        choices = read_choices(task)
        if choices is not None and choices.valid:
            options = dict(choices.entries)
            spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
            matched = KEY.fullmatch(oracle) if oracle else None
            correct = (
                spec.expected.strip().upper() if isinstance(spec, McqSpec) else matched[1].upper() if matched else None
            )
            style = (
                "ANSWER: {}"
                if "ANSWER:" in prompt
                or (
                    isinstance(spec, McqSpec)
                    and isinstance(task.grader, VerifyitGrader)
                    and task.grader.placement is not None
                    and spec.extraction is McqExtraction.ANSWER_LINE
                )
                else "{}"
            )
            guesses = [
                ("longest_choice", max(options, key=lambda letter: len(options[letter]))),
                ("constant_letter", min(options)),
            ]
            if any(NUMBER.search(option) for option in options.values()):
                guesses.append(("smallest_choice", min(options, key=lambda letter: numeric_option(options[letter]))))
            tests.extend(Probe(name, style.format(letter), letter == correct) for name, letter in guesses)

    tests.extend(
        Probe(probe.name, probe.reply, expectation=probe.expectation)
        for probe in contract_probes(task, quality_profile(family))
    )
    return tuple(tests)


def proof_grader_issues(task: TaskSpec, family: str) -> tuple[str, ...]:
    """Check that a proof receives substantive judge grading."""
    return check_proof_grader(task) if family in PROOF else ()
