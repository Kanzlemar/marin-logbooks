# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen the math-only checkpoint's own private training replies."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer

from . import compact_sft, practice_report, release_direct, release_distill, release_practice, release_worked
from .release_meter import END_THINK, START_THINK

MATH_ONLY_SHA = "945cb0f557f646765a4f3aa23ffa8b497b1d05951c50a0784af2c5d9570e8606"
PER_QUARTILE = {"algebra": 48, "gsm": 24}
MAX_MEAN = 158
TURN_END = 128009


class Collection(StrEnum):
    NATIVE = "native"
    EXAMPLES = "examples"


@dataclass(frozen=True)
class Sample:
    question_length: int
    seen: bool
    generated: int
    reasoning: int
    outcome: str
    row: dict | None


def spans(tokens: list[int], family: str) -> tuple[list[int], list[int]] | None:
    """Require exactly one complete turn and the family's original reasoning mode."""
    if tokens[-1:] != [TURN_END] or tokens.count(TURN_END) != 1:
        return None
    if family == "gsm":
        if START_THINK in tokens or END_THINK in tokens:
            return None
        return [], tokens[:-1]
    if tokens[0] != START_THINK or tokens.count(START_THINK) != 1 or tokens.count(END_THINK) != 1:
        return None
    end = tokens.index(END_THINK)
    return tokens[1:end], tokens[end + 1 : -1]


def screen(item: dict, index: int, target: str, response: dict, tokenizer) -> tuple[str, dict | None]:
    """Grade only the final text, preserving original work and answer boundaries."""
    choice = response["choices"][0]
    if choice["finish_reason"] != "stop":
        return "cutoff", None
    tokens = choice["token_ids"]
    parts = spans(tokens, item["family"])
    if parts is None:
        return "boundary", None
    if release_distill.repeated_span(tokens):
        return "repeated", None
    work, final = (tokenizer.decode(ids, skip_special_tokens=False) for ids in parts)
    options = release_practice.native_options(item, index)
    kwargs = options["chat_template_kwargs"]
    if "<|" in work + final or kwargs["enable_thinking"] != bool(work.strip()):
        return "boundary", None
    if not practice_report.grade(dict(item, target=target), index, final.strip()):
        return "incorrect", None
    reply = {"role": "assistant", "content": final}
    if work:
        reply["reasoning_content"] = work
    messages = [*options["messages"], reply]
    rendered = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    if len(rendered) > release_worked.SEQUENCE_LENGTH:
        return "overlength", None
    return "usable", {"messages": messages, "chat_template_kwargs": kwargs}


def audit(directory: Path, math_only: Path, tokenizer, collection: Collection) -> dict[str, list[Sample]]:
    """Verify the collection and stratify by membership in the math-only fit."""
    release_direct.verify_receipt(directory, collection)
    raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
    questions = release_practice.training_questions(raw)
    refs = {r["messages"][0]["content"]: r["messages"][1]["content"] for r in map(json.loads, raw.splitlines())}
    previous = (math_only / compact_sft.TRAIN_FILE).read_bytes()
    if hashlib.sha256(previous).hexdigest() != MATH_ONLY_SHA:
        raise ValueError("Unexpected math-only training file")
    seen = {r["messages"][0]["content"] for r in map(json.loads, previous.splitlines())}
    groups: dict[str, list[Sample]] = {family: [] for family in PER_QUARTILE}
    for i, item in enumerate(questions):
        record = json.loads((directory / collection / f"{i}.json").read_bytes())
        options = {
            Collection.NATIVE: release_practice.native_options,
            Collection.EXAMPLES: release_practice.examples_options,
        }[collection](item, i)
        expected = release_practice.request_hash(options)
        if record["index"] != i or record["request"] != expected:
            raise ValueError(f"Wrong {collection} request at {i}")
        if collection == Collection.EXAMPLES:
            prompt = tokenizer.apply_chat_template(
                options["messages"],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                **options["chat_template_kwargs"],
            )
            if len(prompt) != record["response"]["usage"]["prompt_tokens"]:
                raise ValueError(f"Demonstration prompt length mismatch at {i}")
        family, question = item["family"], item["question"]
        target = release_direct.target_for(family, refs[question])
        usage = release_practice.usage(record["response"])
        outcome, row = screen(item, i, target, record["response"], tokenizer)
        length = len(tokenizer.encode(question, add_special_tokens=False))
        groups[family].append(Sample(length, question in seen, usage.generated, usage.reasoning, outcome, row))
    return groups


def select(samples: list[Sample], quota: int) -> tuple[list[Sample], list[int]]:
    """Freeze question quartiles before filtering. Leave deficits in their original bins."""
    ordered = sorted(samples, key=lambda sample: sample.question_length)
    width, remainder = divmod(len(ordered), release_direct.GROUPS)
    if not width or remainder:
        raise ValueError("Expected four equal question length groups")
    selected = []
    counts = []
    for offset in range(0, len(ordered), width):
        eligible = [r for r in ordered[offset : offset + width] if r.row is not None]
        counts.append(len(eligible))
        selected.extend(sorted(eligible, key=lambda sample: sample.generated)[:quota])
    return selected, counts


def selection(groups: dict[str, list[Sample]]) -> tuple[list[dict], dict]:
    """Return only aggregate diagnostics and withhold training rows if either gate fails."""
    rows = []
    stats = {}
    generated = 0
    for family, quota in PER_QUARTILE.items():
        samples = groups[family]
        selected, counts = select(samples, quota)
        stats[family] = {
            "seen": dict(Counter(r.outcome for r in samples if r.seen)),
            "unseen": dict(Counter(r.outcome for r in samples if not r.seen)),
            "eligible_per_quartile": counts,
            "selected": len(selected),
            "selected_seen": sum(r.seen for r in selected),
            "generated": sum(r.generated for r in selected),
            "reasoning": sum(r.reasoning for r in selected),
        }
        rows.extend(r.row for r in selected if r.row is not None)
        generated += sum(r.generated for r in selected)
    expected = sum(PER_QUARTILE.values()) * release_direct.GROUPS
    passed = len(rows) == expected and generated <= MAX_MEAN * expected
    return rows if passed else [], {"groups": stats, "selected": len(rows), "generated": generated, "passed": passed}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True))
@click.argument("math_only", type=click.Path(path_type=Path, exists=True))
@click.option("--tokenizer", default="scratch/tokenizer")
@click.option("--collection", type=click.Choice([c.value for c in Collection]), default=Collection.NATIVE.value)
def report(directory: Path, math_only: Path, tokenizer: str, collection: str):
    if hashlib.sha256((Path(tokenizer) / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    _, stats = selection(audit(directory, math_only, load_tokenizer(tokenizer), Collection(collection)))
    click.echo(json.dumps(stats))


if __name__ == "__main__":
    report()
