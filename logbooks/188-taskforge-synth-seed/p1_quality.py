# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared solver-facing checks and construction rules for #188 repair tasks."""

from collections.abc import Sequence
from random import Random

from taskcompendium.models import TaskSpec
from taskforge.model.quality import QualityFinding, QualityProfile
from taskforge.stages.quality import read_choices, visible_checks, visible_text
from taskforge.stages.quality import words as normalized_words

DOCUMENT_ONLY = frozenset({"facts-grounding-v2", "longbench-v2"})
MIN_RESTATEMENT_WORDS = 7
MAX_LENGTH_FRACTION = 2.0
AUTHORING_CHECKS = (
    "Write a natural request for the solver. Keep all evaluation, grading, exercise, control and label cues private. "
    "Avoid claims that the request is self-contained or contains everything needed. "
    "Do not restrict the solver's background knowledge except in FACTS Grounding and LongBench document work. "
    "For a reply task, embed the canonical worked reply in task.json as an inline resources.oracle file at "
    "solution/answer.txt. A file present only in your work directory is not part of the task. "
    "Put the exact same reply in a positive reply-only control and keep alternate-form and malformed probes separate. "
    "For multiple choice, use independently plausible options of comparable length, avoid copying the source into an "
    "option, and honor the supplied key position. Match proof grading to a substantive judge rubric. "
)


VERIFYIT_MODES = {
    "tb2": ("pytest",),
    "ot-tblite": ("pytest",),
    "ds-1000": ("pytest",),
    "swebench-multilingual": ("pytest", "gotest", "junit"),
    "swebench-pro-hard": ("pytest", "gotest", "junit"),
    "swebench-science": ("pytest",),
    "gpqa-diamond": ("mcq",),
    "arc-agi-2": ("structured_exact",),
    "simpleqa-verified": ("judge",),
    "facts-grounding-v2": ("judge",),
    "imo-answerbench": ("math", "judge"),
    "imo-proofbench": ("judge",),
    "genomeqa": ("mcq",),
    "physics-verified": ("judge", "math", "numeric"),
    "pdbthink": ("numeric",),
    "frontierscience-olympiad": ("math", "numeric", "judge"),
    "frontierscience-research": ("judge",),
    "ifbench": ("ifeval",),
    "livecodebench": ("stdio",),
    "mrcr": ("exact",),
    "longbench-v2": ("mcq",),
    "multichallenge": ("judge",),
    "supergpqa-2500": ("mcq",),
}


def verifier_instructions(family: str) -> str:
    allowed = VERIFYIT_MODES[family]
    modes = ", ".join(allowed)
    instructions = (
        f"Use a grader with kind verifyit and one of these registered modes: {modes}. "
        "Supply its parameters, expected answer or private reference, and placement if required. "
        "Never write a grader script, custom scoring hook, or direct judge call. For native test modes, "
        "use an existing pinned test suite. Keep tests, grading criteria and reference answers private."
    )
    if "math" in allowed:
        instructions += " For math, set reject_conflicting_boxes to true in the verifier parameters."
    return instructions


def quality_profile(family: str) -> QualityProfile:
    return {
        "imo-answerbench": QualityProfile.CLOSED_FORM,
        "imo-proofbench": QualityProfile.PROOF,
        "physics-verified": QualityProfile.PHYSICS,
    }.get(family, QualityProfile.DEFAULT)


def prompt_findings(task: TaskSpec, family: str) -> tuple[QualityFinding, ...]:
    """Use the same mechanical cue checks as Taskforge Validate."""
    checks = visible_checks(
        task, visible_text(task), document_only=family in DOCUMENT_ONLY, profile=quality_profile(family)
    )
    return tuple(finding for check in checks for finding in check.findings)


WITHIN_FAMILY_FAMILIES = frozenset({"imo-answerbench", "imo-proofbench", "physics-verified"})


def verify_export_entries(entries: list[dict], receipt: dict) -> None:
    selected = [row for row in entries if row["family"] in WITHIN_FAMILY_FAMILIES]
    actual = {row["workpiece"]: row["final_digest"] for row in selected}
    if len(actual) != len(selected) or any(receipt["retained"].get(path) != digest for path, digest in actual.items()):
        raise ValueError("Export includes unscreened, duplicate or over-cap task versions")


def restates_source(option: str, excerpt: str) -> bool:
    """Detect a substantial option that simply repeats continuous source words."""
    option_words = normalized_words(option)
    if len(option_words) < MIN_RESTATEMENT_WORDS:
        return False
    return f" {' '.join(option_words)} " in f" {' '.join(normalized_words(excerpt))} "


def balanced_choices(
    correct: str, distractors: Sequence[str], *, excerpt: str, rng: Random, key_index: int
) -> tuple[tuple[str, ...], str]:
    """Validate options and place the key in the assigned balanced position."""
    if not 2 <= len(distractors) <= 9 or not 0 <= key_index <= len(distractors):
        raise ValueError("A choice task requires three to ten choices and one valid key position")
    options = [correct, *distractors]
    normalized = [normalized_words(option) for option in options]
    if any(not words for words in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("Choices must be distinct and nonempty")
    lengths = [len(words) for words in normalized]
    if max(lengths) - min(lengths) > 2 and max(lengths) / min(lengths) > MAX_LENGTH_FRACTION:
        raise ValueError("Choice lengths would reveal the answer")
    if any(restates_source(option, excerpt) for option in options):
        raise ValueError("A choice directly restates the excerpt")
    shuffled = list(distractors)
    rng.shuffle(shuffled)
    shuffled.insert(key_index, correct)
    return tuple(shuffled), chr(ord("A") + key_index)


def choice_findings(task: TaskSpec, seed: dict) -> tuple[str, ...]:
    """Check that visible choices and grader honor the seed's assigned key."""
    position = seed.get("mc_key_position")
    if position is None:
        return ()
    observation = read_choices(task)
    if observation is None or observation.key != position:
        return ("choice_key_mismatch",)
    if not observation.valid or len(observation.entries) != seed["mc_option_count"]:
        return ("choice_count_mismatch",)
    choices = dict(observation.entries)
    excerpt = seed.get("excerpt") or seed.get("document") or seed.get("evidence") or ""
    try:
        balanced_choices(
            choices[position],
            [text for letter, text in choices.items() if letter != position],
            excerpt=excerpt,
            rng=Random(0),
            key_index=ord(position) - ord("A"),
        )
    except ValueError as error:
        return (str(error),)
    return ()
