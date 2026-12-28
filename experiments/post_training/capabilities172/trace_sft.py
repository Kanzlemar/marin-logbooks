# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teach concise calculations on new synthetic questions with verifiable solutions."""

import hashlib
import json
import random

import click
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import OUT, apply
from marin.execution.step_runner import StepRunner
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.capabilities172 import compact_sft, trace_code, trace_discrete, trace_math
from experiments.sft.launcher import SFTPreset, SFTSpec

VERSION = "2026.12.28.1"
PER_FAMILY = 512
GENERATORS = (trace_math.examples, trace_code.examples, trace_discrete.examples)
UPDATES = PER_FAMILY * len(GENERATORS) // compact_sft.BATCH


def documents() -> bytes:
    """Interleave equal numbers of arithmetic, program execution and discrete examples."""
    examples = [item for generate in GENERATORS for item in generate(PER_FAMILY)]
    if len({q for q, _, _ in examples}) != compact_sft.BATCH * UPDATES:
        raise ValueError("Expected one full pass over distinct questions")
    random.Random("trace28-v1").shuffle(examples)
    lines = []
    for question, working, answer in examples:
        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "reasoning_content": working, "content": answer},
        ]
        lines.append(json.dumps({"messages": messages, "chat_template_kwargs": {"enable_thinking": True}}))
    return ("\n".join(lines) + "\n").encode()


def _stage(*, digest: str, output: str) -> None:
    raw = documents()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Training examples differ from the verified local documents")
    path = StoragePath(output)
    path.mkdirs()
    (path / compact_sft.TRAIN_FILE).write_bytes(raw)


def preset(digest: str) -> SFTPreset[SFTSpec]:
    """Bind the generated dataset and training run to the preflight digest."""
    name = f"ih172/trace28-ledger/{digest}"
    data = apply(f"documents/{name}", _stage, version=VERSION, digest=digest, output=OUT)
    return compact_sft.training_preset(
        "ledger", name, data, version=VERSION, seq_len=1024, updates=UPDATES, learning_rate=2e-6
    )


@click.group()
def cli():
    """Check or train the synthetic compact reasoning policy."""


@cli.command()
@click.option("--tokenizer", type=click.Path(exists=True, file_okay=False), default="scratch/tokenizer")
def preflight(tokenizer: str):
    """Render all examples through the training template before launch."""
    raw = documents()
    digest = hashlib.sha256(raw).hexdigest()
    spec = preset(digest).recipe
    rows = [json.loads(line) for line in raw.splitlines()]
    stats = compact_sft.render_stats(spec, rows, ".", tokenizer, load_tokenizer(tokenizer), digest, "ledger")
    click.echo(json.dumps(stats))


@cli.command()
@click.argument("digest")
@click.option("--run", is_flag=True)
def train(digest: str, run: bool):
    """Preview locally or run on an Iris coordinator after checking the dataset."""
    if hashlib.sha256(documents()).hexdigest() != digest:
        raise click.ClickException("Expected the verified digest for this revision")
    model = preset(digest).model()
    StepRunner().run([model.step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
