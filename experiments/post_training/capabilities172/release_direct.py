# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit first direct solutions on Snowball training questions without printing any samples."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer
from verifyit.modes.extract import BOXED, brace_end, extract_boxed
from verifyit.modes.grade_math import grade_math_candidate
from verifyit.spec import MathSpec

from . import compact_sft, practice_report, release_practice, release_worked
from .release_meter import END_THINK, START_THINK

MINIMUM = {"algebra": 384, "gsm": 192}
MIN_WORK_CHARS = 40
GROUPS = 4


class Source(StrEnum):
    TEACHER = "teacher"
    EQUATIONS = "equations"
    GREEDY = "greedy"
    TERSE = "terse"


@dataclass(frozen=True)
class Assessment:
    question_length: int
    outcome: str
    row: dict | None = None
    generated: int = 0


def verify_receipt(directory: Path, source: Source) -> None:
    """Require the same files validated against the coordinator and server counters."""
    root = directory / source
    names = ["started.json", "algebra.json", "gsm.json"]
    names.extend(f"{i}.{ext}" for i in range(sum(release_practice.TRAIN_COUNTS.values())) for ext in ("claim", "json"))
    receipt = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    if digest != (directory / f"{source}.verified").read_text().strip():
        raise ValueError("Teacher files differ from the verified capture")


def target_for(family: str, reference: str) -> str:
    """Recover the final training label without including intermediate numbers."""
    if family == "algebra":
        target = extract_boxed(reference)
        if target:
            return target
    elif family == "gsm":
        match = re.search(r"\nThe answer is (-?\d+)\.\Z", reference)
        if match:
            return match[1]
    raise ValueError("Missing worked training reference")


def split_solution(text: str, target: str, family: str) -> tuple[str, dict | None]:
    """Separate the final answer from direct algebra work and retain native GSM8K replies."""
    if "<|" in text or text.count(r"\boxed") != 1 or BOXED not in text:
        return "format", None
    begin = text.index(BOXED)
    end = brace_end(text, begin + len(BOXED))
    if end < 0 or text[end + 1 :].strip(" \n\t.$*") not in ("", r"\]", r"\)"):
        return "format", None
    box = text[begin : end + 1]
    value = extract_boxed(box)
    if not value or grade_math_candidate(MathSpec(expected=target), value).reward != 1:
        return "incorrect", None
    reply = {"role": "assistant", "content": text}
    if family == "algebra":
        # Remove display delimiters and a standalone answer heading, preserving earlier equalities.
        work = re.sub(r"(?:\${1,2}|\\\[|\\\()\s*$", "", text[:begin]).rstrip()
        work = re.sub(r"(?im)^\s*\**(?:the )?(?:final )?answer(?: is)?[:\s*]*\Z", "", work).strip()
        if len(work) < MIN_WORK_CHARS:
            return "short_prefix", None
        if work.endswith("="):
            work += " " + value
        reply = {"role": "assistant", "reasoning_content": work, "content": box}
    return "usable", reply


def assess(item: dict, target: str, response: dict, tokenizer) -> Assessment:
    """Keep one terminal box and a separate derivation for thinking-mode supervision."""
    question = item["question"]
    length = len(tokenizer.encode(question, add_special_tokens=False))
    usage = release_practice.usage(response)
    ids = response["choices"][0]["token_ids"]
    if usage.cutoffs:
        return Assessment(length, "cutoff")
    if START_THINK in ids or END_THINK in ids:
        return Assessment(length, "marker")
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    outcome, reply = split_solution(text, target, item["family"])
    if reply is None:
        return Assessment(length, outcome)
    thinking = item["family"] == "algebra"
    messages = [{"role": "user", "content": question}, reply]
    kwargs = {"enable_thinking": thinking}
    rendered = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    if len(rendered) > release_worked.SEQUENCE_LENGTH:
        return Assessment(length, "overlength")
    return Assessment(length, "usable", {"messages": messages, "chat_template_kwargs": kwargs}, usage.generated)


def audit(directory: Path, tokenizer, source: Source) -> dict[str, list[Assessment]]:
    """Bind generated solutions to the ordered training questions and original references."""
    verify_receipt(directory, source)
    options = {
        Source.TEACHER: release_practice.teacher_options,
        Source.EQUATIONS: release_practice.equation_options,
        Source.GREEDY: release_practice.greedy_options,
        Source.TERSE: release_practice.terse_options,
    }[source]
    raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
    items = release_practice.training_questions(raw)
    refs = {row["messages"][0]["content"]: row["messages"][-1]["content"] for row in map(json.loads, raw.splitlines())}
    groups: dict[str, list[Assessment]] = {family: [] for family in MINIMUM}
    for index, item in enumerate(items):
        record = json.loads((directory / source / f"{index}.json").read_bytes())
        if record["index"] != index or record["request"] != release_practice.request_hash(options(item, index)):
            raise ValueError(f"Teacher request mismatch at {index}")
        family = item["family"]
        target = target_for(family, refs[item["question"]])
        groups[family].append(assess(item, target, record["response"], tokenizer))
    return groups


def coverage(rows: list[Assessment]) -> dict:
    """Summarize equal-size bins in order of increasing tokenized question length."""
    ordered = sorted(rows, key=lambda row: row.question_length)
    size = len(ordered) // GROUPS
    bins = []
    for start in range(0, len(ordered), size):
        part = ordered[start : start + size]
        bins.append((part[0].question_length, part[-1].question_length, sum(r.row is not None for r in part), len(part)))
    return {"outcomes": dict(Counter(r.outcome for r in rows)), "by_length": bins}


def paired_coverage(before: list[Assessment], after: list[Assessment]) -> dict[str, int]:
    """Count changes in usability across the same verified ordered training questions."""
    pairs = list(zip(before, after, strict=True))
    if any(left.question_length != right.question_length for left, right in pairs):
        raise ValueError("Question lengths changed across sampling arms")
    joint = [(a.generated, b.generated) for a, b in pairs if a.row is not None and b.row is not None]
    return {
        "joint": len(joint),
        "joint_before_tokens": sum(a for a, _ in joint),
        "joint_after_tokens": sum(b for _, b in joint),
        "gained": sum(left.row is None and right.row is not None for left, right in pairs),
        "lost": sum(left.row is not None and right.row is None for left, right in pairs),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True))
@click.option("--tokenizer", type=click.Path(path_type=Path, exists=True), default="scratch/tokenizer")
@click.option("--source", type=click.Choice([s.value for s in Source]), default=Source.TEACHER.value)
@click.option("--compare", type=click.Choice([s.value for s in Source]))
def report(directory: Path, tokenizer: Path, source: str, compare: str | None):
    if hashlib.sha256((tokenizer / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    tok = load_tokenizer(str(tokenizer))
    groups = audit(directory, tok, Source(source))
    summary = {family: coverage(rows) for family, rows in groups.items()}
    if compare:
        baseline = audit(directory, tok, Source(compare))
        for family, rows in groups.items():
            summary[family]["paired"] = paired_coverage(baseline[family], rows)
    click.echo(json.dumps(summary))
    if any(sum(row.row is not None for row in rows) < MINIMUM[family] for family, rows in groups.items()):
        raise click.ClickException("Direct solutions fell below the minimum coverage")


if __name__ == "__main__":
    report()
