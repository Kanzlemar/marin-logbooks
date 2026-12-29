# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train on screened direct release solutions and the frozen general examples."""

import hashlib
import json
import random
import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner

from experiments.post_training.capabilities172 import (
    compact_sft,
    practice_report,
    release_direct,
    release_practice,
    release_worked,
)
from experiments.sft.launcher import SFTPreset, SFTSpec

VERSION = "2026.12.29.2"
SIZE = sum(release_direct.MINIMUM.values()) + 2 * release_worked.GENERAL
PEAK = 1e-6
NGRAM = 12
REPEATS = 5


def balanced(rows: list[release_direct.Assessment], count: int, seed: str) -> tuple[list[dict], list[int]]:
    """Round-robin among original question length quartiles, skipping exhausted bins."""
    ordered = sorted(rows, key=lambda item: item.question_length)
    size, remainder = divmod(len(ordered), release_direct.GROUPS)
    if remainder or not size:
        raise ValueError("Expected four equal question length groups")
    rng = random.Random(seed)
    bins = []
    for offset in range(0, len(ordered), size):
        usable = [item.row for item in ordered[offset : offset + size] if item.row is not None]
        rng.shuffle(usable)
        bins.append(usable)
    selected = []
    counts = [0] * len(bins)
    for group in zip_longest(*bins):
        for index, row in enumerate(group):
            if row is None:
                continue
            selected.append(row)
            counts[index] += 1
            if len(selected) == count:
                return selected, counts
    raise ValueError("Not enough screened solutions")


def repeated_span(ids: list[int]) -> bool:
    """Apply the same repeated-span diagnostic used on truncated generations."""
    counts = Counter(tuple(ids[i : i + NGRAM]) for i in range(len(ids) - NGRAM + 1))
    return max(counts.values(), default=0) >= REPEATS


def training_rows(directory: Path, tok) -> tuple[list[dict], dict[str, list[int]]]:
    """Replace only selected math replies and keep the initial shuffled ordering."""
    groups = release_direct.audit(directory, tok, release_direct.Source.GREEDY)
    raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
    math = {item["question"] for item in release_practice.training_questions(raw)}
    selected = {}
    counts = {}
    for family, count in release_direct.MINIMUM.items():
        candidates = []
        for item in groups[family]:
            if item.row is not None:
                reply = item.row["messages"][-1]
                spans = [reply.get("reasoning_content", ""), reply["content"]]
                if any(repeated_span(tok.encode(text, add_special_tokens=False)) for text in spans):
                    item = release_direct.Assessment(item.question_length, "repeated")
            candidates.append(item)
        subset, counts[family] = balanced(candidates, count, f"{VERSION}/{family}")
        selected.update({row["messages"][0]["content"]: row for row in subset})
    rows = []
    for old in map(json.loads, raw.splitlines()):
        question = old["messages"][0]["content"]
        if question not in math:
            rows.append(old)
        elif question in selected:
            rows.append(selected.pop(question))
    held = release_practice.prompts((directory / "practice.jsonl").read_bytes())
    patterns = {release_worked.pattern(row["messages"][0]["content"]) for row in rows}
    if selected or len(rows) != SIZE or len({r["messages"][0]["content"] for r in rows}) != SIZE:
        raise ValueError("Unexpected mixture or duplicate question")
    if any(release_worked.pattern(item["question"]) in patterns for item in held):
        raise ValueError("Held-out question template in training")
    return rows, counts


def preset(digest: str) -> SFTPreset[SFTSpec]:
    if not re.fullmatch("[a-f0-9]{64}", digest) or SIZE % compact_sft.BATCH:
        raise ValueError("Expected a SHA-256 digest and complete batches")
    name = f"ih172/release28-distill/{digest}"
    source = ArtifactStep.adopt(f"inputs/{name}", VERSION, source=f"distill/{digest}", read_only=True)
    data = apply(f"documents/{name}", release_worked.stage, version=VERSION, source=source, digest=digest, output=OUT)
    return compact_sft.training_preset(
        "distill",
        name,
        data,
        version=VERSION,
        seq_len=release_worked.SEQUENCE_LENGTH,
        updates=SIZE // compact_sft.BATCH,
        learning_rate=PEAK,
    )


@click.group()
def cli():
    """Build the verified private training file or preview and launch training."""


@cli.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path, exists=True))
@click.option("--tokenizer", default="scratch/tokenizer")
def prepare(directory: Path, output: Path, tokenizer: str):
    if hashlib.sha256((Path(tokenizer) / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    tok = load_tokenizer(tokenizer)
    rows, counts = training_rows(directory, tok)
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    digest = hashlib.sha256(raw).hexdigest()
    stats = compact_sft.render_stats(preset(digest).recipe, rows, ".", tokenizer, tok, digest, "distill")
    path = output / compact_sft.TRAIN_FILE
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Existing training file differs")
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    click.echo(json.dumps(dict(stats, quartiles=counts)))


@cli.command()
@click.argument("digest")
@click.option("--run", is_flag=True)
def train(digest: str, run: bool):
    StepRunner().run([preset(digest).model().step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
