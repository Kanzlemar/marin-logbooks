# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a disjoint practice panel and single-pass Snowball worked-solution run."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import click
import pyarrow.parquet as pq
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner
from rigging.filesystem.storage_path import StoragePath
from verifyit.modes.extract import extract_boxed

from experiments.post_training.capabilities172 import compact_sft, trace_code, trace_sft
from experiments.sft.launcher import SFTPreset, SFTSpec

VERSION = "2026.12.29.1"
HOLDOUT = 128
COUNTS = {"algebra": 512, "gsm": 256}
GENERAL = 128
SEQUENCE_LENGTH = 2048
TRAIN_SIZE = sum(COUNTS.values()) + 2 * GENERAL
PINS = {
    "algebra": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
    "gsm": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    "math_test": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    "gsm_test": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
}


@dataclass(frozen=True)
class Example:
    question: str
    derivation: str
    answer: str


def pattern(question: str) -> str:
    """Collapse number substitutions, whitespace and case for split exclusion."""
    normalized = unicodedata.normalize("NFKC", question).casefold()
    return re.sub(r"\d+", "#", re.sub(r"\s+", "", normalized))


def algebra_example(row: dict) -> Example | None:
    solution = row["solution"].strip()
    answer = extract_boxed(solution)
    if not answer or solution.count(r"\boxed{") != 1:
        return None
    # Keep the derivation intact, including any check after the final equality.
    derivation = solution.replace(r"\boxed{" + answer + "}", "{" + answer + "}")
    if r"\boxed" in derivation or len(derivation) < 50:
        return None
    return Example(row["problem"].strip(), derivation, answer)


def gsm_example(row: dict) -> Example | None:
    working, sep, answer = row["answer"].partition("####")
    answer = answer.strip().replace(",", "")
    if not sep or not re.fullmatch(r"-?\d+", answer):
        return None
    working = re.sub(r"<<[^<>]+>>", "", working).strip()
    if not working or "<<" in working or ">>" in working:
        return None
    return Example(row["question"].strip(), working, answer)


def split(examples: list[Example], excluded: set[str], family: str) -> tuple[list[Example], list[Example]]:
    """Reserve the panel before sampling training examples."""
    eligible = [ex for ex in examples if pattern(ex.question) not in excluded]
    random.Random(f"{VERSION}/{family}").shuffle(eligible)
    end = HOLDOUT + COUNTS[family]
    if len(eligible) < end:
        raise ValueError(f"Insufficient eligible {family} examples")
    return eligible[HOLDOUT:], eligible[:HOLDOUT]


def prepare_rows(directory: Path, math_test: Path, gsm_test: Path, practice: str, tok) -> tuple[list[dict], list[dict]]:
    """Use only questions from evaluation splits as exclusion keys."""
    algebra = directory / "algebra.parquet"
    gsm = directory / "gsm.parquet"
    for name, source in [("algebra", algebra), ("gsm", gsm), ("math_test", math_test), ("gsm_test", gsm_test)]:
        if hashlib.sha256(source.read_bytes()).hexdigest() != PINS[name]:
            raise ValueError(f"Wrong source digest for {name}")
    excluded = {pattern(json.loads(line)["problem"]) for line in math_test.read_bytes().splitlines()}
    excluded.update(pattern(q) for q in pq.read_table(gsm_test, columns=["question"])["question"].to_pylist())
    math_rows = pq.read_table(algebra).to_pylist()
    gsm_rows = pq.read_table(gsm).to_pylist()
    counts = Counter(pattern(r["problem"]) for r in math_rows)
    counts.update(pattern(r["question"]) for r in gsm_rows)
    excluded.update(key for key, count in counts.items() if count > 1)
    pools = {
        "algebra": [item for row in math_rows if (item := algebra_example(row)) is not None],
        "gsm": [item for row in gsm_rows if (item := gsm_example(row)) is not None],
    }
    rng = random.Random(VERSION)
    natural = [r for r in compact_sft.practice_rows(practice, trace_sft.PINS)["short"] if len(r["messages"]) == 2]
    rows = rng.sample(natural, GENERAL)
    rows.extend(json.loads(line) for line in trace_sft.encode_examples(trace_code.worked_programs(GENERAL)).splitlines())
    panel = []
    for family, pool in pools.items():
        train, held = split(pool, excluded, family)
        panel.extend({"family": family, "question": ex.question, "target": ex.answer} for ex in held)
        selected = 0
        for ex in train:
            if family == "algebra":
                reply = {
                    "role": "assistant",
                    "reasoning_content": ex.derivation,
                    "content": r"\boxed{" + ex.answer + "}",
                }
            else:
                reply = {"role": "assistant", "content": f"{ex.derivation}\nThe answer is {ex.answer}."}
            row = {
                "messages": [{"role": "user", "content": ex.question}, reply],
                "chat_template_kwargs": {"enable_thinking": family == "algebra"},
            }
            tokens = tok.apply_chat_template(
                row["messages"], tokenize=True, return_dict=False, **row["chat_template_kwargs"]
            )
            if len(tokens) > SEQUENCE_LENGTH:
                continue
            rows.append(row)
            selected += 1
            if selected == COUNTS[family]:
                break
        if selected != COUNTS[family]:
            raise ValueError(f"Too few full-length solutions in {family}")
    questions = [row["messages"][0]["content"] for row in rows]
    if len(set(questions)) != TRAIN_SIZE or len(rows) != TRAIN_SIZE:
        raise ValueError("Duplicate training prompt or wrong mixture size")
    if set(map(pattern, questions)) & (excluded | {pattern(row["question"]) for row in panel}):
        raise ValueError("Training includes an excluded question template")
    if any("<|" in json.dumps(row) for row in rows):
        raise ValueError("Control marker in plain source text")
    rng.shuffle(rows)
    return rows, panel


def stage(*, source: str, digest: str, output: str) -> None:
    """Check the training file again on the coordinator."""
    raw = (StoragePath(source) / compact_sft.TRAIN_FILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Training input differs from the preflight")
    path = StoragePath(output)
    path.mkdirs()
    (path / compact_sft.TRAIN_FILE).write_bytes(raw)


def preset(digest: str) -> SFTPreset[SFTSpec]:
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Expected a SHA-256 digest")
    name = f"ih172/release28-worked/{digest}"
    source = ArtifactStep.adopt(f"inputs/{name}", VERSION, source=f"worked/{digest}", read_only=True)
    data = apply(f"documents/{name}", stage, version=VERSION, source=source, digest=digest, output=OUT)
    return compact_sft.training_preset(
        "worked",
        name,
        data,
        version=VERSION,
        seq_len=SEQUENCE_LENGTH,
        updates=TRAIN_SIZE // compact_sft.BATCH,
        learning_rate=1.25e-6,
    )


@click.group()
def cli():
    """Prepare private files and launch from the validated training digest."""


@cli.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True))
@click.option("--math-test", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--gsm-test", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--practice", required=True)
@click.option("--tokenizer", default="scratch/tokenizer")
def prepare(directory: Path, math_test: Path, gsm_test: Path, practice: str, tokenizer: str):
    tok = load_tokenizer(tokenizer)
    rows, panel = prepare_rows(directory, math_test, gsm_test, practice, tok)
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    digest = hashlib.sha256(raw).hexdigest()
    stats = compact_sft.render_stats(preset(digest).recipe, rows, ".", tokenizer, tok, digest, "worked")
    held = "".join(json.dumps(row) + "\n" for row in panel).encode()
    for filename, content in [(compact_sft.TRAIN_FILE, raw), ("practice.jsonl", held)]:
        path = directory / filename
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"Refusing to overwrite changed {filename}")
        else:
            with path.open("xb") as stream:
                stream.write(content)
    click.echo(json.dumps(dict(stats, panel_rows=len(panel), panel_sha256=hashlib.sha256(held).hexdigest())))


@cli.command()
@click.argument("digest")
@click.option("--run", is_flag=True)
def train(digest: str, run: bool):
    StepRunner().run([preset(digest).model().step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
